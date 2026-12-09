import http.client
import ctypes
import json
import math
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import tempfile
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import psutil

from .common import CONTEXT, ConfigError, fingerprint
from .machine import driver_hint, pci_key
from .policy import Inventory, child_environment


class TrialError(ConfigError):
    def __init__(self, outcome, message):
        super().__init__(message)
        self.outcome = outcome


def classify(log, message):
    value = f"{message}\n{log}".lower()
    if re.search(r"out of memory|cuda.*allocat.*fail|cudamalloc.*fail|failed to allocate|bad_alloc|not enough memory", value):
        return "oom"
    if re.search(r"address already in use|failed to bind|devices? (?:are|is) busy|device unavailable|temporarily", value):
        return "busy"
    if re.search(r"not supported|unsupported|invalid argument|invalid value|requires flash attention|no kernel image", value):
        return "unsupported"
    return "failed"


@contextmanager
def native_dll_search():
    frozen_dir = getattr(sys, "_MEIPASS", None) if sys.platform == "win32" else None
    if frozen_dir:
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        yield
    finally:
        if frozen_dir:
            ctypes.windll.kernel32.SetDllDirectoryW(frozen_dir)


def runtime_probe(executable, machine):
    outputs = {}
    for flag in ("--version", "--help", "--list-devices"):
        try:
            with native_dll_search():
                result = subprocess.run([str(executable), flag], cwd=executable.parent, env=child_environment(executable),
                                        capture_output=True, encoding="utf-8", errors="replace", timeout=90)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ConfigError(f"CUDA runtime probe {flag} failed: {exc}") from exc
        combined = result.stdout + result.stderr
        if result.returncode:
            raise ConfigError(f"CUDA runtime probe {flag} returned {result.returncode:#x}. {combined[-1500:]}")
        outputs[flag] = combined
    identifier = f"CUDA{machine.ordinal}"
    lines = re.findall(r"^\s*(CUDA\d+):\s*(.+)$", outputs["--list-devices"], re.M)
    if not any(device == identifier and machine.name.casefold() in desc.casefold() for device, desc in lines):
        details = outputs["--list-devices"].strip()[-1500:]
        raise ConfigError(f"The runtime did not expose {machine.name} at CUDA ordinal {machine.ordinal}. "
                          f"{driver_hint()}\n{details}")
    inventory = Inventory(outputs["--help"])
    return identifier, outputs["--version"].strip(), inventory, outputs


class Server:
    def __init__(self, command, profile, machine, logfile, context=CONTEXT, monitor=None, audit=False, benchmark=False):
        self.command = command
        self.profile = profile
        self.machine = machine
        self.logfile = logfile
        self.context = context
        self.monitor = monitor
        self.audit = audit
        self.benchmark = benchmark
        self.slot_directory = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.args = command.args(profile, self.port, context, audit)
        self.process = None
        self.log_thread = None
        self.lines = deque(maxlen=150)
        self.startup = []
        self.logging_startup = True
        self.lines_seen = 0
        self.ready_seconds = None
        self.starts = 0

    def __enter__(self):
        started = time.monotonic()
        self.logfile.parent.mkdir(exist_ok=True, parents=True)
        try:
            if self.benchmark and self.command.inventory.supports("slot_path") and self.slot_directory is None:
                self.slot_directory = tempfile.TemporaryDirectory(prefix="slot-", dir=self.logfile.parent)
                self.args = self.command.args(self.profile, self.port, self.context, self.audit, self.slot_directory.name)
            executable = self.command.executable
            with native_dll_search():
                self.process = subprocess.Popen(self.args, cwd=executable.parent, env=child_environment(executable),
                                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                                                start_new_session=sys.platform == "linux")
            if self.monitor is not None:
                self.monitor.process = psutil.Process(self.process.pid)
                self.monitor.phase = "load"
            self.logging_startup = True
            self.startup.clear()
            self.starts += 1
            self.log_thread = threading.Thread(target=self._read_logs, daemon=True)
            self.log_thread.start()
            self._wait_ready(started + 900)
            self.ready_seconds = time.monotonic() - started
            self.logging_startup = False
            if self.monitor:
                self.monitor.phase = "ready"
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self._stop()
        if self.slot_directory:
            self.slot_directory.cleanup()
            self.slot_directory = None

    def _stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                if sys.platform == "win32":
                    try:
                        self.process.send_signal(signal.CTRL_BREAK_EVENT)
                        self.process.wait(timeout=4)
                    except (OSError, subprocess.TimeoutExpired):
                        self.process.terminate()
                else:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            if self.log_thread:
                self.log_thread.join(timeout=5)
            if self.process.stdout:
                self.process.stdout.close()

    def _read_logs(self):
        with self.logfile.open("a" if self.starts > 1 else "w", encoding="utf-8", buffering=1) as stream:
            for line in self.process.stdout:
                stream.write(line)
                self.lines_seen += 1
                self.lines.append((self.lines_seen, line))
                if self.logging_startup:
                    self.startup.append(line)
                if self.monitor and self.monitor.phase == "prefill" and re.search(
                    r"progress = 1\.00|prompt processing (?:done|complete)", line, re.I
                ):
                    self.monitor.phase = "decode"

    def _wait_ready(self, deadline):
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.log_thread.join(timeout=2)
                self.fail(f"Server exited during startup ({self.process.returncode}).")
            try:
                try:
                    connections = psutil.Process(self.process.pid).net_connections(kind="tcp4")
                    owns_port = any(row.status == psutil.CONN_LISTEN and row.laddr.port == self.port
                                    and row.laddr.ip == "127.0.0.1" for row in connections)
                except (RuntimeError, psutil.AccessDenied):
                    # The child emits this message only after its successful bind.
                    owns_port = any(re.search(rf"listening on (?:http://)?127\.0\.0\.1:{self.port}\b", line)
                                    for line in self.startup)
                if owns_port and self._request("/health", timeout=2).get("status") == "ok":
                    return
            except (OSError, http.client.HTTPException, TrialError, psutil.NoSuchProcess):
                pass
            time.sleep(0.25)
        self.fail("Server did not become ready in 15 minutes.")

    def tail(self, since=0):
        return "".join(line for index, line in self.lines.copy() if index > since)

    def fail(self, message):
        log = self.tail()
        category = classify(log, message)
        detail = " ".join(line.strip() for line in log.splitlines()[-6:])[:1300]
        raise TrialError(category, f"{message} {detail}".strip())

    def _request(self, path, body=None, timeout=3600, streaming=False):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            data = None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
            connection.request("GET" if body is None else "POST", path, data,
                               {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status >= 400:
                    message = response.read(2048).decode("utf-8", "replace")
                    raise TrialError("busy" if response.status == 503 else classify("", message),
                                     f"{path} returned {response.status}: {message}")
                if streaming:
                    for line in response:
                        if line.startswith(b"data:") and line.strip() != b"data: [DONE]":
                            event = json.loads(line[5:])
                            if event.get("error"):
                                self.fail(str(event["error"]))
                            if event.get("stop"):
                                return event
                            if self.monitor:
                                self.monitor.phase = "decode"
                    self.fail(f"{path} ended without final timing data.")
                return json.load(response)
        finally:
            connection.close()

    def request(self, path, body=None, streaming=False):
        before = self.lines_seen
        try:
            result = self._request(path, body, streaming=streaming)
            if self.process.poll() is not None:
                self.fail(f"Server exited while processing {path}.")
            return result
        except TrialError as exc:
            category = classify(self.tail(before), str(exc))
            if exc.outcome == "failed" and category != "failed":
                raise TrialError(category, str(exc)) from exc
            raise
        except (OSError, http.client.HTTPException, ValueError) as exc:
            self.fail(f"Request {path} failed: {exc}")

    def template(self, messages):
        return self.request("/apply-template", {"messages": messages,
                            "reasoning_effort": self.command.sampling["effort"]})["prompt"]

    def tokens(self, text, special=False):
        return self.request("/tokenize", {"content": text, "add_special": special, "parse_special": True})["tokens"]

    def erase(self):
        try:
            result = self.request("/slots/0?action=erase", {})
            if result.get("id_slot") == 0:
                return
        except TrialError as exc:
            if exc.outcome not in {"unsupported", "failed"} or self.process.poll() is not None:
                raise
        if not self.benchmark:
            raise TrialError("cache-reuse", "The server could not confirm the single slot was cleared.")
        self._stop()
        self.__enter__()

    def complete(self, prompt, output, seed, timing=False, normal=False):
        if self.monitor:
            self.monitor.phase = "prefill"
        request = {"prompt": prompt, "n_predict": output, "seed": seed}
        if not normal:
            request["cache_prompt"] = False
        if timing:
            request.update(ignore_eos=True, stream=True)
        before = self.lines_seen
        start = time.monotonic()
        result = self.request("/completion", request, streaming=timing)
        wall = time.monotonic() - start
        if self.monitor:
            self.monitor.phase = "ready"
        result["wall_seconds"] = wall
        log = self.tail(before)
        if re.search(r"slot context shift|discarded history|truncating (?:the )?prompt", log, re.I):
            raise TrialError("context-loss", "The server reported prompt truncation or discarded context.")
        return result

    def chat(self, messages, output, seed, normal=False):
        if self.monitor:
            self.monitor.phase = "prefill"
        start = time.monotonic()
        request = {"messages": messages, "max_tokens": output, "seed": seed,
                   "reasoning_effort": self.command.sampling["effort"]}
        if not normal:
            request["cache_prompt"] = False
        result = self.request("/v1/chat/completions", request)
        result["wall_seconds"] = time.monotonic() - start
        if self.monitor:
            self.monitor.phase = "ready"
        return result


def _require(condition, message):
    if not condition:
        raise TrialError("parameter-ignored", message)


def resolved_settings(server, model, audit=None):
    log = "".join(server.startup)
    profile, command = server.profile, server.command
    props = server.request("/props")
    settings = props.get("default_generation_settings", {})
    params = settings.get("params", {})
    _require(settings.get("n_ctx") == server.context and props.get("total_slots") == 1,
             f"Runtime did not report one {server.context:,}-token slot.")
    _require(Path(props.get("model_path", "")).resolve() == command.model.resolve(),
             "The runtime did not report the pinned first shard.")
    _require(props.get("modalities", {}).get("vision") is bool(command.projector),
             "The runtime reported the wrong projector capability.")
    _require(bool(props.get("chat_template")), "The runtime did not expose the selected model's chat template.")
    _require(re.search(r"additional\s+1\s+GGUFs? metadata loaded", log, re.I)
             and re.search(r"general\.architecture[^\n]*\b" + model.architecture + r"\b", log, re.I),
             "Runtime did not confirm both GGUF shards and the pinned architecture.")
    for key in ("temperature", "top_p", "top_k"):
        _require(isinstance(params.get(key), (int, float))
                 and math.isclose(params[key], command.sampling[key], abs_tol=0.00001),
                 f"Runtime did not apply the pinned {key}.")
    if command.projector:
        _require(re.search(r"(?:clip|mtmd)[^\n]*\bCUDA\d+\b", log, re.I) is not None,
                 "Runtime did not confirm the vision projector on CUDA.")
        _require("cap image_max_tokens" not in log, "The runtime reduced the model's vision token budget.")
    choices = re.findall(r"using device\s+(CUDA\d+)\s+\([^\n]*?\)\s*\(([\da-fA-F:.]+)\)", log)
    _require(bool(choices) and all(dev == command.device and pci_key(bus) == pci_key(server.machine.bus)
                                  for dev, bus in choices), "Startup device could not be matched by PCI to NVML.")
    placement = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log, re.I)
    _require(bool(placement) and all(int(off) == int(total) >= model.blocks + 1 for off, total in placement),
             "Runtime did not confirm that all transformer layers and the output are assigned to CUDA.")
    allocations = [{"device": dev, "buffer": label.strip(), "mib": float(size)}
                   for dev, label, size in re.findall(
                       r"\b(CUDA\d+_Host|CUDA\d+|CPU\S*|CUDA_Host)\s+([^\n=]+?)\s+buffer size\s*=\s*([\d.]+) MiB",
                       log)]
    _require(any(row["device"] == command.device and "KV" in row["buffer"] for row in allocations),
             "Runtime did not confirm GPU KV storage.")
    caches = re.findall(r"K\s*\(([^)]+)\):[^\n]*V\s*\(([^)]+)\):", log)
    _require(bool(caches) and caches[0] == (profile.key, profile.value),
             f"Runtime KV types differ from {profile.key}/{profile.value}.")
    for key, option in (("batch", "n_batch"), ("ubatch", "n_ubatch")):
        value = re.search(rf"\b{option}\s*=\s*(\d+)", log)
        _require(value is not None and int(value[1]) == getattr(profile, key), f"Runtime did not apply {option}.")
    threads = re.search(r"n_threads\s*=\s*(\d+)\s*[,|/]\s*n_threads_batch\s*=\s*(\d+)", log)
    if threads is None:
        threads = re.search(r"system_info:.*?n_threads\s*=\s*(\d+).*?n_threads_batch\s*=\s*(\d+)", log)
    _require(threads is not None and tuple(map(int, threads.groups())) == (profile.threads, profile.batch_threads),
             "Runtime did not confirm both CPU thread pools.")
    flash = re.search(r"\bflash_attn\s*=\s*(auto|enabled|disabled|on|off)", log, re.I)
    _require(flash is not None, "Runtime did not report its Flash Attention mode.")
    mode = {"enabled": "on", "disabled": "off"}.get(flash[1], flash[1])
    if mode == "auto":
        chosen = re.search(r"\bFlash Attention (enabled|not supported, set to disabled|was auto, set to (?:enabled|disabled))", log, re.I)
        _require(chosen is not None, "Runtime did not resolve automatic Flash Attention.")
        mode = "off" if "disabled" in chosen[1].lower() else "on"
    _require(profile.flash in ("auto", mode), f"Flash Attention resolved to {mode}.")
    _require(not (profile.value != "f16" and mode != "on"), "Quantized V lost Flash Attention.")
    values = asdict(profile)
    values["flash"] = mode
    lazy = bool(re.search(r"per_layer_token_embd\.weight[^\n]*lazy read enabled", log))
    load = re.search(r"\bload_mode\s*=\s*(\w+)", log, re.I)
    mapped = bool(load and load[1].lower() == "mmap") or bool(re.search(r"CPU_Mapped model buffer", log))
    if profile.load == "mmap":
        _require(mapped and (profile.lazy == "on") == lazy, "Mapped/lazy table policy was ignored.")
    values["load"] = "mmap" if mapped else "runtime"
    values["lazy"] = "on" if lazy else "off"
    values["repack"] = bool(re.search(r"CPU[^\n]*repack[^\n]*buffer|CPU_REPACK", log, re.I))
    if profile.repack is not None:
        _require(values["repack"] == profile.repack, "No evidence of the requested CPU repack layout.")
    if profile.expert_cache:
        cache = re.search(rf"\b{re.escape(command.device)}\s+MoE cache size\s*=\s*([\d.]+)"
                          r"\s*MiB[^\n]*?,\s*(\d+)% of the misses on the CPU", log, re.I)
        _require(cache is not None and float(cache[1]) > 0,
                 "No evidence of an active CUDA expert cache.")
        values["cpu_share"] = profile.cpu_share if profile.cpu_share is not None else 0
        _require(int(cache[2]) == round(100 * values["cpu_share"]), "Runtime ignored the CPU miss-share setting.")
    if profile.draft:
        _require(bool(re.search(r"(?:draft-mtp|draft context|MTP context)", log, re.I)),
                 "No evidence of an initialized embedded draft head.")
    if command.projector and profile.image_batch is None:
        entry = command.inventory.flags.get(command.inventory.flag("image_batch", required=False), {})
        value = re.search(r"default:\s*(\d+)", entry.get("signature", "") + " ".join(entry.get("description", [])))
        if value:
            values["image_batch"] = int(value[1])
    if audit is not None:
        _require(audit["experts"] == profile.experts, "The placement audit did not confirm the requested expert count.")
        if profile.cpu_mask or profile.batch_mask:
            _require(audit.get("affinity"), "No evidence that the threadpool applied strict affinity.")
    evidence = {"allocations": allocations, "cache_types": caches, "offloaded": placement, "cuda_pci": choices,
                "template": fingerprint(props["chat_template"]), "sampling": {key: params[key] for key in
                    ("temperature", "top_p", "top_k")}, "cache_details": [
                        line.strip() for line in log.splitlines() if re.search(
                            r"K\s*\(|V\s*\(|indexer.*(?:size|MiB)|recurrent.*buffer|compute.*buffer", line, re.I)]}
    return values, evidence


def audit_placement(server, model):
    log = "".join(server.startup)
    device = server.command.device
    assigned = {int(layer): target for layer, target in re.findall(r"layer\s+(\d+) assigned to device\s+(\w+)", log)}
    _require(all(assigned.get(layer) == device for layer in range(model.blocks)) and
             assigned.get(max(assigned, default=-1)) == device, "Layer placement audit found non-CUDA transformer placement.")
    overrides = dict(re.findall(r"tensor (\S+) \([^\n]*\) buffer type overridden to (\S+)", log))
    expected_names = {name for name in model.expert_tensors if int(name.split(".")[1]) < server.profile.experts}
    # CUDA's pinned host buffers also store CPU expert weights in system RAM.
    _require(set(overrides) == expected_names and all(
        name.upper().startswith("CPU") or re.fullmatch(r"CUDA\d*_Host", name, re.I) for name in overrides.values()),
             "Expert placement audit found missing or unexpected CPU tensor overrides.")
    _require(not re.search(r"(?:tensor\s+)(?:blk\.\d+\.(?!ffn_(?:up|down|gate|gate_up)_(?:ch)?exps)|output\.)"
                           r"[^\n]*(?:preferred|fallback)[^\n]*\bCPU\b", log, re.I),
             "A dense weight fell back to the CPU.")
    return {"experts": server.profile.experts, "affinity": bool(re.search(r"(?:threadpool|thread).*affin", log, re.I))}


def timing_metrics(result, expected_input, expected_output, context, sampling, seed=None):
    timings = result.get("timings", {})
    if timings.get("cache_n") != 0:
        raise TrialError("cache-reuse", "Scored request did not report cache_n=0.")
    if (timings.get("prompt_n") != expected_input or timings.get("predicted_n") != expected_output
            or result.get("tokens_evaluated") != expected_input or result.get("tokens_predicted") != expected_output):
        raise TrialError("token-count", f"Expected {expected_input}/{expected_output} evaluated/emitted tokens. "
                         f"Runtime reported {timings.get('prompt_n')}/{timings.get('predicted_n')}.")
    boundary_stop = (expected_input + expected_output == context and result.get("stop_type") == "limit"
                     and result.get("tokens_cached") == context - 1)
    if result.get("truncated") and not boundary_stop:
        raise TrialError("context-loss", "The timing response reported truncation.")
    effective = result.get("generation_settings", {})
    for key in ("temperature", "top_p", "top_k"):
        _require(isinstance(effective.get(key), (int, float)) and math.isclose(effective[key], sampling[key], abs_tol=0.00001),
                 f"Request did not use the pinned {key}.")
    if seed is not None:
        _require(effective.get("seed") == seed, "Request did not use the selected repeat seed.")
    for key in ("prompt_ms", "predicted_ms"):
        if not isinstance(timings.get(key), (int, float)) or not math.isfinite(timings[key]) or timings[key] <= 0:
            raise TrialError("token-count", "Runtime returned invalid server timings.")
    return {"prefill": 1000 * expected_input / timings["prompt_ms"], "decode": 1000 * expected_output / timings["predicted_ms"],
            "input": expected_input, "output": expected_output, "wall": result["wall_seconds"],
            "boundary_stop": bool(result.get("truncated") and boundary_stop), "timings": timings}
