import argparse
from http.client import HTTPException
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import os
import shutil
import sys
from tarfile import TarError
import tempfile
import time
from urllib.error import URLError
from zipfile import BadZipFile

import pynvml

from . import policy, workload
from .assets import (
    QUANTS, Asset, Manifest, Release, download, install_runtime, place_companion, remaining, require_space,
    resolve_manifest, resolve_release, runtime_budget, runtime_paths, verified, verify_runtime,
)
from .common import ConfigError, GIB, MIB, atomic_json, fingerprint, read_json
from .gguf import model_info
from .machine import Machine, Monitor, gpu_session
from .policy import Command, Settings
from .report import create_report
from .server import Server, TrialError, resolved_settings, runtime_probe
from .store import Store
from .tune import Tuner, quality_summary, rank


def choose(quant, vision):
    if quant is None:
        for i, option in enumerate(QUANTS, 1):
            print(f"  {i}. {option}")
        while quant is None:
            answer = input("Which quantization should be used? [1-4, default 1] ").strip().upper()
            if not answer:
                quant = QUANTS[0]
            elif answer in QUANTS:
                quant = answer
            elif answer in ("1", "2", "3", "4"):
                quant = QUANTS[int(answer) - 1]
            else:
                print("Choose a number from 1 to 4.")
    if vision is None:
        while vision is None:
            answer = input("Enable vision? [y/N] ").strip().lower()
            if answer in {"y", "yes", "n", "no", ""}:
                vision = answer in {"y", "yes"}
            else:
                print("Enter y for vision or n for text only.")
    return quant, vision


def selection_parser():
    parser = argparse.ArgumentParser(description="Configure and launch Qwen4 on one NVIDIA GPU (Windows or Ubuntu Server x64).")
    parser.add_argument("--quant", choices=QUANTS, help="Choose the model quantization without prompting.")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None,
                        help="Set whether to load the vision projector without prompting.")
    if sys.platform == "linux":
        xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
        cache_root = xdg_cache if xdg_cache.is_absolute() else Path.home() / ".cache"
    else:
        cache_root = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    parser.add_argument("--cache", type=Path, default=cache_root / "Qwen4Llama",
                        help="Directory for runtime, model assets, reports and saved profiles.")
    parser.add_argument("--rank", type=int, choices=range(1, 11), default=1, metavar="1-10",
                        help="Replay a ranked profile. The default is rank 1.")
    parser.add_argument("--retune", action="store_true", help="Resolve current releases and run the tuner.")
    parser.add_argument("--check", action="store_true", help="Show the preflight and runtime compatibility without fetching model weights.")
    return parser


def _show_machine(machine, cache):
    memory = machine.current()
    cuda = machine.cuda_driver
    print(f"{machine.name} | driver {machine.driver} (CUDA {cuda // 1000}.{cuda % 1000 // 10}) | "
          f"compute capability {machine.compute[0]}.{machine.compute[1]} | {memory['free_vram']/GIB:.2f} GiB free dedicated VRAM")
    headroom = "allocation headroom" if machine.linux else "commit headroom"
    print(f"{machine.cpu.physical} physical / {machine.cpu.logical} logical cores | "
          f"{memory['free_ram']/GIB:.2f} GiB available RAM | {memory['free_commit']/GIB:.2f} GiB {headroom}")
    print(f"Cache {cache} | {shutil.disk_usage(cache).free:,} free bytes", flush=True)


def _manifest_from_json(value):
    return Manifest(value["revision"], Asset(**value["weights"]), Asset(**value["table"]),
                    Asset(**value["projector"]) if value["projector"] else None, Asset(**value["card"]))


def _release_from_json(value):
    return Release(value["tag"], value["published"], value["cuda"], Asset(**value["runtime"]), Asset(**value["libraries"]))


def _link_available(weights, table):
    weights.parent.mkdir(parents=True, exist_ok=True)
    table.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=weights.parent) as temp, tempfile.NamedTemporaryFile(dir=table.parent, delete=False) as src:
        source = Path(src.name)
        src.close()
        try:
            os.link(source, Path(temp) / "probe")
            return True
        except OSError:
            return False
        finally:
            source.unlink(missing_ok=True)


def _paths(cache, manifest, inventory):
    weights = manifest.path(cache, manifest.weights)
    table = manifest.path(cache, manifest.table)
    projector = manifest.path(cache, manifest.projector) if manifest.projector else None
    active_table = table if inventory.supports("shard") else weights.with_name(weights.name.replace("-00001-of-", "-00002-of-"))
    return weights, table, projector, active_table


def _command(executable, device, machine, inventory, paths, sampling):
    weights, table, projector, active_table = paths
    model = model_info(weights, active_table, projector)
    command = Command(executable, inventory, weights, active_table, projector, device, model.blocks, model.gpu_layers,
                      machine.cpu, sampling)
    command.args(Settings(0, machine.cpu.physical, machine.cpu.physical), 8080)
    return command, model


def _report_data(tuner, machine, manifest, selection, runtime, ranked, final):
    return {
        "quant": selection[0], "vision": selection[1], "runtime": runtime.replace("\n", " "),
        "revision": manifest.revision, "hardware": machine.hardware(), "policy": policy.VERSION,
        "fixture": workload.VERSION, "experiment": tuner.store.experiment, "idle": tuner.idle,
        "reserve": {"vram": machine.vram_reserve, "ram": machine.ram_reserve},
        "attempts": tuner.store.attempts(), "effects": tuner.effects, "notes": tuner.notes, "closest": tuner.closest,
        "reference_context": tuner.reference_context, "reference": quality_summary(tuner.reference) if tuner.reference else None,
        "ranked": ranked, "final": final, "boundaries": tuner.boundaries,
    }


def _launch(server):
    print(f"Local Qwen4 server is ready at http://127.0.0.1:{server.port}/", flush=True)
    print("Press Ctrl+C to stop the server.", flush=True)
    while server.process.poll() is None:
        time.sleep(0.5)
    raise ConfigError(f"llama-server stopped with exit code {server.process.returncode}. Log: {server.logfile}")


def _try_cached(cache, path, selection, machine, args, data):
    if (data.get("policy") != policy.VERSION or data.get("fixture") != workload.identity() or
            data.get("hardware") != machine.hardware() or data.get("selection") != list(selection)):
        return False
    manifest = _manifest_from_json(data["manifest"])
    release = _release_from_json(data["release"])
    runtime_dir, _ = runtime_paths(cache, release)
    print("Checking the saved profile and cached files.", flush=True)
    if (not verify_runtime(runtime_dir, release.executable) or
            any(not verified(asset, manifest.path(cache, asset)) for asset in manifest.files())):
        return False
    executable = runtime_dir / release.executable
    device, version, inventory, _ = runtime_probe(executable, machine)
    if version != data.get("version"):
        return False
    paths = _paths(cache, manifest, inventory)
    if paths[-1] != paths[1] and not verified(manifest.table, paths[-1]):
        return False
    command, model = _command(executable, device, machine, inventory, paths, data["sampling"])
    rows = data["ranked"]
    if args.rank > len(rows):
        raise ConfigError(f"This run has {len(rows)} saved ranks. Rank {args.rank} is unavailable.")
    for i, row in enumerate(rows, 1):
        if i == args.rank:
            print(f"Starting saved rank {i} (score {row['score']:.2f}). Report: {data['report']}", flush=True)
    row = rows[args.rank - 1]
    profile = Settings(**row["profile"])
    logfile = path.parent / "launch.log"
    try:
        with Server(command, profile, machine, logfile) as server:
            effective, _ = resolved_settings(server, model)
            if effective != row["effective"]:
                return False
            row["args"] = server.args
            atomic_json(path, data)
            _launch(server)
    except TrialError as exc:
        print(f"Saved profile failed its startup check. {exc}", flush=True)
        return False
    return True


def _tune(cache, args, selection, machine, profile_path):
    quant, vision = selection
    system = "Ubuntu" if machine.linux else "Windows"
    print(f"Checking official llama.cpp releases for {system} x64 CUDA builds.", flush=True)
    release = resolve_release(linux=machine.linux)
    print(f"Selected llama.cpp {release.tag} with CUDA {release.cuda}.", flush=True)
    print(f"Fetching the Qwen4 {quant} file manifest ({'vision enabled' if vision else 'text only'}).", flush=True)
    manifest, card = resolve_manifest(quant, vision)
    sampling = policy.sampling_from_card(card)
    print("Checking the download cache and available disk space.", flush=True)
    models_left = sum(remaining(asset, manifest.path(cache, asset)) for asset in manifest.files())
    runtime_left, extraction = runtime_budget(cache, release, estimate_remote=True)
    projected = models_left + runtime_left + extraction
    print(f"{models_left + runtime_left:,} download bytes remaining, including {runtime_left:,} runtime bytes.")
    print(f"Cache space required {projected:,} bytes, including {extraction:,} bytes reserved for runtime extraction.")
    require_space(cache, runtime_left + extraction if args.check else projected)
    executable = install_runtime(cache, release, downstream_bytes=0 if args.check else models_left)
    print("Checking that llama.cpp can use the NVIDIA GPU.", flush=True)
    device, version, inventory, probes = runtime_probe(executable, machine)
    print(f"Runtime {release.tag} / CUDA {release.cuda} reports {device} for {machine.name}.", flush=True)
    # Validate required argument spelling and the runtime ABI before fetching model assets.
    paths = _paths(cache, manifest, inventory)
    weights, table, projector, active_table = paths
    placeholder = Command(executable, inventory, weights, active_table, projector, device, 40, 42, machine.cpu, sampling)
    placeholder.args(Settings(0, machine.cpu.physical, machine.cpu.physical), 8080)
    if active_table != table and not verified(manifest.table, active_table) and not _link_available(weights, table):
        print(f"The second-shard filename needs {manifest.table.size:,} additional copy bytes on this cache volume.")
        models_left += manifest.table.size
    if args.check:
        print(f"Model revision {manifest.revision} requires {models_left:,} more cache bytes.")
        return 0
    require_space(cache, models_left + 64 * MIB)
    print("Preparing Qwen4 model assets.", flush=True)
    download(manifest.weights, weights, label=f"Qwen4 {quant} weights")
    download(manifest.table, table, label="shared Q8_0 n-gram shard")
    if manifest.projector:
        download(manifest.projector, projector, label="Qwen4 vision projector")
    if active_table != table:
        place_companion(weights, table, manifest.table, cache)
    print("Checking the model shards and preparing the benchmark.", flush=True)
    command, model = _command(executable, device, machine, inventory, paths, sampling)
    identity = {"hardware": machine.hardware(), "release": asdict(release), "version": version,
                "model": asdict(manifest), "policy": policy.VERSION, "options": fingerprint(inventory.describe()),
                "fixture": workload.identity(), "sampling": sampling, "selection": list(selection)}
    workdir = cache / "runs" / fingerprint(identity)[:20]
    workdir.mkdir(parents=True, exist_ok=True)
    for name, result in probes.items():
        (workdir / f"runtime-{name[2:]}.txt").write_text(result, encoding="utf-8")
    atomic_json(workdir / "options.json", inventory.describe())
    atomic_json(workdir / "experiment.json", identity)
    print("Sampling idle memory for ten seconds.", flush=True)
    idle = machine.idle()
    with Store(cache / "trials.sqlite3", identity) as store:
        tuner = Tuner(machine, command, model, store, workdir, idle)
        ranked, final = tuner.run()
        report = workdir / "report.pdf"
        with ExitStack() as active:
            server = None
            while ranked:
                selected = ranked[0]
                settings = Settings(**selected["profile"])
                print("Starting the highest-ranked candidate for a launch check.", flush=True)
                with ExitStack() as candidate:
                    monitor = candidate.enter_context(Monitor(machine))
                    try:
                        server = candidate.enter_context(Server(command, settings, machine, workdir / "winner-replay.log",
                                                                monitor=monitor))
                        effective = tuner.normal_replay(server)
                        if effective != selected["effective"]:
                            raise TrialError("parameter-ignored", "Normal replay resolved a different configuration.")
                    except (TrialError, OSError) as exc:
                        selected.update(eligible=False, replay_error=str(exc))
                        tuner.note("A ranked candidate failed normal-mode replay and was excluded.")
                        ranked = rank(final)
                        server = None
                        continue
                    active.enter_context(candidate.pop_all())
                    break
            for row in ranked:
                row["args"] = command.args(Settings(**row["profile"]), 8080)
            if server:
                ranked[0]["args"] = server.args
            report_data = _report_data(tuner, machine, manifest, selection, version, ranked, final)
            print("Writing the benchmark report.", flush=True)
            atomic_json(workdir / "results.json", report_data)
            create_report(report, report_data)
            print(f"Report: {report}", flush=True)
            if not ranked:
                return 2
            saved = {"ranked": [{"profile": row["profile"], "effective": row["effective"], "score": row["score"],
                                 "args": row["args"]} for row in ranked], "selection": list(selection),
                     "hardware": identity["hardware"], "release": asdict(release), "manifest": asdict(manifest),
                     "fixture": identity["fixture"], "policy": policy.VERSION, "sampling": sampling, "version": version,
                     "report": str(report), "experiment": store.experiment}
            atomic_json(profile_path, saved)
            if args.rank > len(ranked):
                raise ConfigError(f"Only {len(ranked)} profiles qualified. Rank {args.rank} is unavailable.")
            if args.rank == 1:
                _launch(server)
            active.close()
            if not _try_cached(cache, profile_path, selection, machine, args, saved):
                raise ConfigError(f"Rank {args.rank} failed startup validation. The winning profile remains available.")
    return 0


def main(argv=None):
    args = selection_parser().parse_args(argv)
    try:
        selection = choose(args.quant, args.vision)
        cache = args.cache.expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        profile_path = cache / "profiles" / f"{selection[0]}-{'vision' if selection[1] else 'text'}.json"
        saved = None
        if profile_path.is_file() and not (args.retune or args.check):
            saved = read_json(profile_path)
        with ExitStack() as stack:
            preferred = saved.get("hardware", {}).get("gpu_uuid") if saved else None
            print("Checking the NVIDIA GPU and system resources.", flush=True)
            try:
                machine = Machine(preferred)
            except ConfigError:
                if preferred is None:
                    raise
                machine = Machine()
            stack.callback(machine.close)
            machine.check_cuda()
            stack.enter_context(gpu_session(machine.uuid))
            _show_machine(machine, cache)
            if saved is not None:
                if _try_cached(cache, profile_path, selection, machine, args, saved):
                    return 0
                print("Cached profile needs revalidation.", flush=True)
            return _tune(cache, args, selection, machine, profile_path)
    except KeyboardInterrupt:
        print("\nStopped. Completed trials and resumable downloads were saved.", flush=True)
        return 130
    except (ConfigError, URLError, OSError, ValueError, EOFError, BadZipFile, TarError, HTTPException, pynvml.NVMLError) as exc:
        print(f"Qwen4 launcher: {exc}", file=sys.stderr, flush=True)
        return 1
