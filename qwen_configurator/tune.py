import math
import re
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace

from . import workload as fixtures
from .common import CONTEXT, GIB, MIB, ConfigError, fingerprint
from .machine import Monitor
from .policy import KV_PAIRS, Settings
from .server import Server, TrialError, audit_placement, resolved_settings, timing_metrics


SCREEN = (2048, 128)
REFINE = (16384, 256)
NEAR_FULL = (fixtures.FINAL_INPUT, fixtures.FINAL_OUTPUT)
RETRY = {"busy", "interrupted", "unstable"}


@dataclass(frozen=True)
class Candidate:
    profile: Settings
    result: dict

    @property
    def key(self):
        return fingerprint(self.result["effective"])

    @property
    def metrics(self):
        return self.result["metrics"]

    @property
    def memory(self):
        return self.result["memory"]


def distinct(candidates):
    unique = {}
    for item in candidates:
        if item is not None:
            unique.setdefault(item.key, item)
    return list(unique.values())


def leaders(candidates):
    candidates = distinct(candidates)
    if not candidates:
        return []
    return distinct([
        max(candidates, key=lambda row: row.metrics["prefill"]),
        max(candidates, key=lambda row: row.metrics["decode"]),
        max(candidates, key=lambda row: balanced(row.metrics)),
        min(candidates, key=lambda row: (row.memory["vram"], row.memory["ram"])),
    ])


def balanced(metrics):
    return math.sqrt(metrics["prefill"] * metrics["decode"])


def summarize(performance):
    items = [result["metrics"] for result in performance]
    return {
        "prefill": statistics.median(item["prefill"] for item in items),
        "decode": statistics.median(item["decode"] for item in items),
        "prefill_range": [min(item["prefill"] for item in items), max(item["prefill"] for item in items)],
        "decode_range": [min(item["decode"] for item in items), max(item["decode"] for item in items)],
        "ram": max(row["memory"]["ram"] for row in performance),
        "vram": max(row["memory"]["vram"] for row in performance),
        "repeats": len(items),
    }


def rank(rows):
    by_effective = {}
    for row in rows:
        if row.get("eligible") and row["summary"]["repeats"] >= 3:
            by_effective.setdefault(fingerprint(row["effective"]), row)
    eligible = list(by_effective.values())
    if not eligible:
        return []
    pmax = max(row["summary"]["prefill"] for row in eligible)
    dmax = max(row["summary"]["decode"] for row in eligible)
    for row in eligible:
        metric = row["summary"]
        row["score"] = 100 * math.sqrt(metric["prefill"] / pmax * metric["decode"] / dmax)
        row["prefill_leader"] = metric["prefill"] == pmax
        row["decode_leader"] = metric["decode"] == dmax
    return sorted(eligible, key=lambda row: (-row["score"], row["summary"]["vram"], row["summary"]["ram"],
                                             fingerprint(row["effective"])))[:10]


def quality_summary(results, reference=None, common=None):
    def case(result, name):
        return (result.get("outcome", "ok") in {"ok", "quality-failure"}
                and result.get("quality", {}).get(name, {}).get("pass", False))

    totals = defaultdict(list)
    for i, result in enumerate(results):
        for name in result.get("quality", {}):
            totals[name].append((i, case(result, name)))
    passed = {name: sum(passed for _, passed in checks) for name, checks in totals.items()}
    must = {"boundary", "cross-file", "lookup-early", "lookup-alternate"}
    must.update(name for name in totals if name in {"vision", "mtp-continuation"})
    eligible = len(results) >= 3 and all(len(totals[name]) == len(results) and passed.get(name, 0) >= 2 for name in must)
    regressions = []
    inconclusive = []
    if reference and len(reference) == len(results):
        for name in sorted(must - {"mtp-continuation"}):
            checks = [case(result, name) for result in reference]
            if sum(checks) < 2:
                inconclusive.append(name)
            sample = common if common and name.startswith("lookup") else results
            if sum(ref and not case(result, name) for ref, result in zip(checks, sample)) >= 2:
                regressions.append(name)
    return {"eligible": eligible and not regressions, "passed": passed, "tests": sum(passed.values()),
            "total": sum(len(checks) for checks in totals.values()), "regressions": regressions,
            "inconclusive": inconclusive}


class Tuner:
    def __init__(self, machine, command, model, store, workdir, idle):
        self.machine = machine
        self.command = command
        self.model = model
        self.store = store
        self.workdir = workdir
        self.idle = idle
        self.notes = []
        self.effects = []
        self.reference = []
        self.reference_context = None
        self.boundaries = []
        self.time_by_stage = defaultdict(list)
        self.progress = (0, 0)
        self.closest = None
        self.exhausted = set()

    def note(self, message):
        if message not in self.notes:
            self.notes.append(message)

    def baseline(self, context=CONTEXT):
        cpu = self.machine.cpu
        estimated = self.model.estimate(self.idle["free_vram"], self.machine.vram_reserve, context)
        return Settings(estimated, cpu.physical, cpu.physical)

    def _audit(self, profile, context, path):
        settings = {key: getattr(profile, key) for key in
                    ("experts", "key", "value", "flash", "load", "lazy", "repack", "cpu_mask", "batch_mask",
                     "draft", "expert_cache", "cpu_share", "image_batch")}
        identity = ["placement", context, settings]
        evidence = self.store.audit(identity)
        if evidence is not None:
            return evidence
        with Server(self.command, profile, self.machine, path, context=context, audit=True) as server:
            evidence = audit_placement(server, self.model)
        return self.store.audit(identity, evidence)

    def measure(self, profile, stage, context=CONTEXT, seed=fixtures.SEEDS[0], repeat=0, variant=0):
        recipe = {"profile": asdict(profile), "stage": stage, "context": context,
                  "seed": seed, "repeat": repeat, "variant": variant}
        prior = self.store.lookup(recipe)
        if prior and prior["outcome"] not in RETRY:
            self._update_closest(profile, prior["outcome"], prior)
            return prior
        if prior and self.store.key(recipe) in self.exhausted:
            return prior
        first = 2 if prior and (prior["outcome"] == "interrupted" or prior.get("attempt") == 1) else 1
        for attempt in range(first, 3):
            self.store.record(recipe, "running", {"attempt": attempt})
            run = time.monotonic()
            path = self.workdir / "logs" / f"{self.store.key(recipe)[:22]}-{attempt}.log"
            print(f"{stage}  N={profile.experts} KV={profile.key}/{profile.value}  "
                  f"B/U={profile.batch}/{profile.ubatch}  D/H={profile.threads}/{profile.batch_threads}"
                  f"{self._eta(stage)}", flush=True)
            result = {}
            trial = effective = None
            monitor = Monitor(self.machine)
            server = None
            try:
                with monitor:
                    server = Server(self.command, profile, self.machine, path, context=context, monitor=monitor,
                                    benchmark=True, audit=stage == "quality-image-batch")
                    with server:
                        effective, evidence = resolved_settings(server, self.model)
                        trial, existing = self.store.effective(recipe, effective)
                        if existing is not None:
                            outcome = self._quality_outcome(existing)
                            self.store.record(recipe, outcome, existing)
                            return {"outcome": outcome, **existing}
                        result.update(effective=effective, evidence=evidence, startup_seconds=server.ready_seconds)
                        if stage.startswith("quality"):
                            result["quality"], result["aux"] = self._quality(server, context, seed, variant, stage)
                        else:
                            result.update(self._timed(server, stage, seed, variant))
                    if profile.expert_cache:
                        result["cache_counters"] = self._cache_counters(server.tail())
                        result["cache_misses"] = sum(row["misses"] for row in result["cache_counters"])
                memory = monitor.summary()
                self._accept_memory(memory)
                audit = self._audit(profile, context, path.with_suffix(".placement.log"))
                if profile.cpu_mask or profile.batch_mask:
                    if not audit.get("affinity"):
                        raise TrialError("parameter-ignored", "Runtime did not confirm strict performance-core affinity.")
                result.update(memory=memory, log=str(path), attempt=attempt, audit=audit)
                outcome = self._quality_outcome(result)
                self.store.record(recipe, outcome, result, trial, effective)
                self.time_by_stage[stage].append(time.monotonic() - run)
                return {"outcome": outcome, **result}
            except KeyboardInterrupt:
                self.store.record(recipe, "interrupted", {"log": str(path), "attempt": attempt})
                raise
            except (ConfigError, OSError) as exc:
                outcome = getattr(exc, "outcome", "failed")
                memory = monitor.summary()
                if outcome == "oom" and (memory["free_ram"] < self.machine.ram_reserve or
                                         memory["free_commit"] < self.machine.ram_reserve):
                    outcome = "host-memory"
                if memory["samples"] > 1:
                    self.machine.wait_for_memory(memory["vram_idle"])
                result.update(memory=memory, error=str(exc), log=str(path), attempt=attempt,
                              phase=next(reversed(monitor.samples), {}).get("phase", "load"))
                if outcome == "oom" and server is not None:
                    result["allocation"] = self._allocation_stage(server.tail())
                self.store.record(recipe, outcome, result)
                print(f"  {outcome}: {str(exc)[:280]}", flush=True)
                self._update_closest(profile, outcome, result)
                if outcome not in RETRY or attempt == 2:
                    if outcome in RETRY:
                        self.exhausted.add(self.store.key(recipe))
                    return {"outcome": outcome, **result}
        raise AssertionError("unreachable trial retry")

    @staticmethod
    def _quality_outcome(result):
        return "quality-failure" if any(not item["pass"] for item in result.get("quality", {}).values()) else "ok"

    def _update_closest(self, profile, outcome, result):
        if (outcome not in {"ok", "quality-failure"} and "memory" in result
                and (self.closest is None or self._distance(result) > self._distance(self.closest))):
            self.closest = {"profile": asdict(profile), **result, "outcome": outcome}

    @staticmethod
    def _distance(result):
        phase = {"load": 0, "ready": 1, "prefill": 2, "decode": 3}
        return "metrics" in result, phase.get(result.get("phase"), 0), result.get("memory", {}).get("vram", 0)

    @staticmethod
    def _allocation_stage(log):
        clues = (
            (r"compute buffer|allocat.*graph|graph.*(?:fail|allocat)|failed to reserve", "workspace"),
            (r"\bkv\b|\brecurrent\b|indexer|\bcache\b", "cache"),
            (r"model buffer|load_tensors|model load|weights", "weights"),
        )
        for line in reversed(log.splitlines()[-35:]):
            if re.search(r"fail|allocat|error|out of memory", line, re.I):
                for pattern, stage in clues:
                    if re.search(pattern, line, re.I):
                        return stage
        return "unknown"

    @staticmethod
    def _cache_counters(log):
        return [{"hits": int(hits), "misses": int(misses), "cpu": int(cpu)}
                for hits, misses, cpu in re.findall(
                    r"llama_moe_cache:[^\n]*hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*\((\d+) on the CPU\)", log)]

    def _accept_memory(self, memory):
        if memory["error"] or memory["samples"] < 2:
            raise TrialError("unstable", f"Memory telemetry was incomplete. {memory['error'] or ''}")
        if memory["free_ram"] < self.machine.ram_reserve or memory["free_commit"] < self.machine.ram_reserve:
            raise TrialError("host-memory", "Observed RAM or system commit crossed the configured reserve.")
        if memory["free_vram"] < self.machine.vram_reserve:
            raise TrialError("oom", "Observed dedicated VRAM crossed the configured reserve.")
        if memory["paging_samples"] >= max(30, int(memory["samples"] * .3)):
            raise TrialError("unstable", "Sustained system hard-fault reads affected this trial.")
        if memory["process_vram"] is not None and memory["vram_delta"] - memory["process_vram"] > 768 * MIB:
            raise TrialError("unstable", "Device-wide memory rose substantially beyond this child's GPU allocation.")

    def _eta(self, stage):
        done, total = self.progress
        history = self.time_by_stage[stage]
        if not total or not history:
            return ""
        remaining = max(total - done, 1)
        return f"  ({done + 1}/{total}, timing ETA {remaining * statistics.median(history) / 60:.0f} min)"

    def _timed(self, server, stage, seed, variant):
        length, count = {"screen": SCREEN, "refine": REFINE, "final": NEAR_FULL}[stage]
        warm_tokens = server.tokens(server.template(fixtures.conversation("Write a Python function that adds two numbers.")),
                                    special=True)
        # A first-use observation is distinct from the scored warm request.
        warmup = server.complete(warm_tokens, 16, seed, timing=True)
        first = timing_metrics(warmup, len(warm_tokens), 16, server.context, self.command.sampling, seed)
        start_memory = server.monitor.summary()
        server.erase()
        tokens = fixtures.timing_tokens(server, length, variant)
        result = server.complete(tokens, count, seed, timing=True)
        metrics = timing_metrics(result, length, count, server.context, self.command.sampling, seed)
        if server.profile.draft and not self._draft_count(metrics["timings"]):
            raise TrialError("parameter-ignored", "Draft MTP did not propose any tokens for this workload.")
        return {"metrics": metrics, "prompt_hash": fingerprint(tokens), "first_use": first,
                "first_use_memory": start_memory}

    @staticmethod
    def _draft_count(timing):
        return max((value for key, value in timing.items()
                    if isinstance(value, int) and "draft" in key.lower() and "accept" not in key.lower()), default=0)

    def _quality(self, server, context, seed, variant, stage):
        scores = {}
        aux = {}

        def score(name, result, check, exact_input=None):
            content = fixtures.answer_content(result)
            timing = result.get("timings", {})
            valid = isinstance(timing.get("prompt_n"), int) and timing.get("cache_n") == 0
            if exact_input is not None:
                valid = valid and timing.get("prompt_n") == exact_input
            valid = valid and not result.get("truncated")
            scores[name] = {"answer": content, "pass": bool(valid and fixtures.checked(check, content))}

        def chat(name, prompt, check):
            server.erase()
            res = server.chat(fixtures.conversation(prompt), fixtures.QUALITY_BUDGET, seed)
            score(name, res, check)
            return fixtures.answer_content(res)

        def image(name, batched=False):
            server.erase()
            before = server.lines_seen
            image_start = time.monotonic()
            response = server.chat(fixtures.image_messages(batched), fixtures.QUALITY_BUDGET, seed)
            score(name, response, lambda text: fixtures.json_matches(text, {"status": "READY", "code": 8472}))
            aux["image"] = self._image_metrics(response, server.tail(before))
            samples = [row["used_vram"] for row in server.monitor.samples if row["at"] >= image_start]
            aux["image"]["peak_vram"] = max(samples, default=None)

        if stage == "quality-image-batch":
            image("vision", batched=True)
            return scores, aux
        if stage != "quality-mtp-target":
            chat("boundary", fixtures.BOUNDARY, fixtures.check_boundary)
        cross = chat("cross-file", fixtures.CROSS_FILE, fixtures.check_cross_file)
        if stage == "quality":
            for name, version in (("lookup-early", variant), ("lookup-alternate", (variant + 1) % 3)):
                server.erase()
                tokens, expected = fixtures.lookup_fixture(server, context - fixtures.QUALITY_BUDGET - 256, version)
                result = server.complete(tokens, fixtures.QUALITY_BUDGET, seed)
                score(name, result, lambda text: fixtures.json_matches(text, expected), len(tokens))
        if self.command.projector and stage != "quality-mtp-target":
            image("vision")
        if server.profile.draft or stage == "quality-mtp-target":
            server.erase()
            messages = fixtures.conversation(fixtures.CROSS_FILE) + [{"role": "assistant", "content": cross},
                                                                     {"role": "user", "content": fixtures.CONTINUE}]
            result = server.chat(messages, fixtures.QUALITY_BUDGET, seed)
            score("mtp-continuation", result, lambda text: fixtures.json_matches(text, {"retail": 104, "wholesale": 92}))
        return scores, aux

    @staticmethod
    def _image_metrics(response, log):
        durations = re.findall(r"(?:image|mtmd)[^\n]*?encod[^\n]*?(?:in|=|took)\s*([\d.]+)\s*ms", log, re.I)
        batches = [(int(entries), int(tokens)) for entries, tokens in re.findall(
            r"encoding batch with\s+(\d+)\s+entries and total\s+(\d+)\s+tokens", log)]
        return {"encoding_ms": sum(map(float, durations)) if durations else None,
                "vision_tokens": sum(tokens for _, tokens in batches) if batches else None, "batches": batches,
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "wall": response["wall_seconds"]}

    def candidate(self, profile, stage="screen", **kwargs):
        result = self.measure(profile, stage, **kwargs)
        return Candidate(profile, result) if result["outcome"] == "ok" else None

    def fit(self, baseline, context=CONTEXT):
        """Find the smallest fitting expert count using matched probes."""
        lo, hi, host_limit = -1, self.model.blocks + 1, self.model.blocks + 1
        n = baseline.experts
        step = 4
        best = None
        while True:
            profile = replace(baseline, experts=n)
            result = self.measure(profile, "screen", context=context)
            if result["outcome"] == "ok":
                hi = n
                best = Candidate(profile, result)
                if lo < 0 and n > 0:
                    n = max(0, n - step)
                    step *= 2
                    continue
            elif result["outcome"] == "oom":
                if result.get("allocation") in {"workspace", "cache"}:
                    return best
                lo = n
                if hi > self.model.blocks and n + 1 < host_limit:
                    n = min(host_limit - 1, n + step)
                    step *= 2
                    continue
            elif result["outcome"] == "host-memory":
                # Increasing N would add CPU-resident experts to a constrained host.
                self.note(f"Host RAM or commit limited the {baseline.key}/{baseline.value} placement search.")
                host_limit = min(host_limit, n)
                if best or host_limit - lo <= 1:
                    return best
                n = (host_limit + lo) // 2 if lo >= 0 else max(0, n - step)
                step *= 2
                continue
            else:
                return best
            if hi - lo <= 1 or hi > self.model.blocks:
                if best:
                    self.boundaries.append({"context": context, "key": baseline.key, "value": baseline.value,
                                            "batch": baseline.batch, "ubatch": baseline.ubatch,
                                            "first_fit": best.profile.experts, "lower_failure": lo if lo >= 0 else None})
                return best
            n = (hi + lo) // 2

    def fit_family(self, baseline, key, value, context=CONTEXT):
        batch_sizes = [(512, 128), (512, 64), (512, 32), (256, 32), (128, 32), (64, 32)]
        if self.command.projector:
            batch_sizes += [(512, 256), (512, 512), (1024, 1024)]
        for batch, micro in batch_sizes:
            profile = replace(baseline, key=key, value=value, batch=batch, ubatch=micro)
            found = self.fit(profile, context)
            if found:
                return found
            original = self.store.lookup({"profile": asdict(profile), "stage": "screen", "context": context,
                                          "seed": fixtures.SEEDS[0], "repeat": 0, "variant": 0})
            if original and (original.get("allocation") == "cache" or
                             original["outcome"] in ("unsupported", "parameter-ignored") and not self.command.projector):
                break
        return None

    def ordinary(self, root):
        profile = root.profile
        cpu = self.machine.cpu
        threads = {math.ceil(cpu.physical / 2), math.ceil(cpu.physical * .75), cpu.physical}
        if cpu.performance:
            threads.add(cpu.performance)
        candidates = [root]
        placements = {min(self.model.blocks, profile.experts + step) for step in (1, 2, 4, 8)}
        if profile.experts > 0:
            placements.add(0)
        for n in sorted(placements - {profile.experts}):
            candidates.append(self.candidate(replace(profile, experts=n)))
        for placement in leaders(candidates)[:3]:
            parent = placement.profile
            decode_threads = threads | ({cpu.logical} if parent.experts and cpu.logical > cpu.physical else set())
            batch_threads = {math.ceil(cpu.physical / 2), cpu.physical, cpu.logical}
            if cpu.performance:
                batch_threads.add(cpu.performance)
            for setting, options in (("threads", decode_threads), ("batch_threads", batch_threads),
                                     ("batch", {256, 512, 1024, 2048}), ("ubatch", {64, 128, 256, 512})):
                for value in sorted(options - {getattr(parent, setting)}):
                    child = replace(parent, **{setting: value})
                    if child.ubatch <= child.batch:
                        candidates.append(self.candidate(child))
        return distinct(candidates)

    def conditional(self, parent):
        tests = []
        profile = parent.profile
        inventory = self.command.inventory
        free = parent.memory
        if profile.key == "f16":
            tests.extend(replace(profile, flash=mode) for mode in ("on", "off"))
        if profile.experts and inventory.supports("expert_cache"):
            spare = free["free_vram"] - self.machine.vram_reserve
            for size in (256, 512, 1024, 2048):
                if size * MIB <= spare:
                    tests.append(replace(profile, expert_cache=size))
        if inventory.supports("load", "lazy"):
            tests.append(replace(profile, load="mmap", lazy="on"))
            if self.model.table_bytes + self.machine.ram_reserve <= min(free["free_ram"], free["free_commit"]):
                tests.append(replace(profile, load="mmap", lazy="off"))
            else:
                self.note("Eager table residency exceeded the measured RAM or commit headroom.")
        if profile.experts and inventory.supports("repack_on", "repack_off"):
            if sum(self.model.experts[:profile.experts]) + self.machine.ram_reserve < min(free["free_ram"], free["free_commit"]):
                tests.extend(replace(profile, repack=value) for value in (False, True))
            else:
                self.note("Repacking was skipped where projected CPU expert buffers exceeded RAM headroom.")
        if profile.experts and self.machine.cpu.performance_mask:
            mask = self.machine.cpu.performance_mask
            count = int(mask, 16).bit_count()
            for key, thread, strict in (("cpu_mask", "threads", "cpu_strict"), ("batch_mask", "batch_threads", "batch_strict")):
                if inventory.supports(key, strict) and getattr(profile, thread) <= count:
                    tests.append(replace(profile, **{key: mask}))
        if self.model.mtp and inventory.supports("spec", "draft") and free["free_vram"] > self.machine.vram_reserve + 512 * MIB:
            tests.extend(replace(profile, draft=value) for value in (1, 3))
        children = []
        for profile in tests:
            child = self.candidate(profile)
            if child is None:
                continue
            if child.key == parent.key:
                continue
            if profile.lazy != "auto":
                for variant in (1, 2):
                    self.candidate(profile, variant=variant)
            if profile.draft:
                check = self.measure(profile, "quality-screen")
                required = "mtp-continuation"
                if not check.get("quality", {}).get(required, {}).get("pass"):
                    self.note(f"{required} did not pass screening for a conditional setting.")
                    continue
            children.append(child)
        with_cache = [item for item in children if item.profile.expert_cache]
        if with_cache and inventory.supports("cpu_share"):
            leader = max(with_cache, key=lambda item: balanced(item.metrics))
            extra = [self.candidate(leader.profile, variant=variant) for variant in (1, 2)]
            if any(item and item.result["cache_misses"] > 0 for item in [leader, *extra]):
                shares = distinct([self.candidate(replace(leader.profile, cpu_share=value), variant=1) for value in (.5, 1.0)])
                best = max([leader, *shares], key=lambda item: balanced(item.metrics))
                middle = .25 if best.profile.cpu_share in (None, 0, .5) else .75
                children.extend([*shares, self.candidate(replace(leader.profile, cpu_share=middle), variant=1)])
            else:
                self.note("CPU miss-share tuning requires observable cache misses under the varied coding workload.")
        with_mtp = [item for item in children if item.profile.draft]
        if with_mtp:
            varied = [self.candidate(item.profile, variant=1) for item in with_mtp]
            parent_varied = self.candidate(parent.profile, variant=1)
            if parent_varied and any(item and item.metrics["decode"] > parent_varied.metrics["decode"] for item in varied):
                middle = self.candidate(replace(parent.profile, draft=2), variant=1)
                if middle and self.measure(middle.profile, "quality-screen").get("quality", {}).get(
                    "mtp-continuation", {}
                ).get("pass"):
                    children.append(middle)
        if self.command.projector and inventory.supports("image_batch"):
            choices = self._image_batches(parent)
            if choices:
                children.append(choices)
        return distinct(children)

    def _image_batches(self, parent):
        baseline = self.measure(parent.profile, "quality-image-batch")
        original = baseline.get("aux", {}).get("image", {})
        if not original.get("vision_tokens") or not any(entries > 1 for entries, _ in original["batches"]):
            self.note("The runtime did not demonstrate compatible multi-image projector batching.")
            return None
        metric = "encoding_ms" if original.get("encoding_ms") is not None else "wall"
        if metric == "wall":
            self.note("The projector did not expose encoder timing. Image batching was compared using image-request wall time.")
        best, winner = original[metric], None
        for size in (256, 512, 1024):
            if size == parent.result["effective"].get("image_batch"):
                continue
            profile = replace(parent.profile, image_batch=size)
            trial = self.measure(profile, "quality-image-batch")
            image = trial.get("aux", {}).get("image", {})
            if (trial["outcome"] == "ok" and image.get("vision_tokens") == original["vision_tokens"]
                    and image.get("batches") != original["batches"] and image.get(metric) is not None
                    and image[metric] < best):
                best, winner = image[metric], profile
        return self.candidate(winner) if winner else None

    def refine(self, candidates):
        families = defaultdict(list)
        for candidate in candidates:
            families[candidate.profile.key, candidate.profile.value].append(candidate)
        selected = []
        for family in families.values():
            options = leaders(family)
            options.extend(sorted(family, key=lambda item: balanced(item.metrics), reverse=True)[:6])
            # Retain conditional and high-N representatives for the longer prompt.
            options.append(max(family, key=lambda item: item.profile.experts))
            for key in ("flash", "key", "value", "expert_cache", "cpu_share", "load", "lazy", "repack",
                        "cpu_mask", "batch_mask", "draft", "image_batch"):
                differences = [item for item in family if getattr(item.profile, key) != getattr(family[0].profile, key)]
                if differences:
                    options.append(max(differences, key=lambda item: balanced(item.metrics)))
            selected.extend(options)
        short = distinct(selected)
        refined = distinct(self.candidate(item.profile, "refine") for item in short)
        for root in leaders(refined)[:3]:
            profile = root.profile
            batches = list(dict.fromkeys(item.profile.batch for item in sorted(
                refined, key=lambda item: item.metrics["prefill"], reverse=True)))[:2]
            microbatches = list(dict.fromkeys(item.profile.ubatch for item in sorted(
                refined, key=lambda item: item.metrics["prefill"], reverse=True)))[:2]
            for batch in batches:
                for micro in microbatches:
                    if micro <= batch:
                        refined = distinct([*refined, self.candidate(replace(profile, batch=batch, ubatch=micro), "refine")])
            repeated = self.candidate(profile, "refine", repeat=1)
            variance = abs(repeated.metrics["prefill"] / root.metrics["prefill"] - 1) if repeated else float("inf")
            for key, gate, extra in (("batch", 2048, 4096), ("ubatch", 512, 1024)):
                nearby = self.candidate(replace(profile, **{key: gate // 2}), "refine")
                child = replace(profile, **{key: extra})
                if (getattr(profile, key) == gate and child.ubatch <= child.batch and nearby
                        and root.metrics["prefill"] > nearby.metrics["prefill"] * (1 + variance)
                        and root.memory["free_vram"] > self.machine.vram_reserve + 256 * MIB):
                    refined = distinct([*refined, self.candidate(child, "refine")])
        return refined

    def matched_effects(self, candidates):
        if not candidates:
            return
        names = [entry.name for entry in fields(Settings)]
        measured = set()
        ranked = sorted(candidates, key=lambda item: balanced(item.metrics), reverse=True)

        def record(parent, profile, label):
            parent_results = [self.measure(parent.profile, "refine", repeat=repeat) for repeat in (0, 1)]
            child_results = [self.measure(profile, "refine", repeat=repeat) for repeat in (0, 1)]
            left = [row for row in parent_results if row["outcome"] == "ok"]
            right = [row for row in child_results if row["outcome"] == "ok"]
            if left and right and left[0]["effective"] == right[0]["effective"]:
                return False
            self.effects.append({"parameter": label, "before": asdict(parent.profile), "after": asdict(profile),
                                 "input": REFINE[0], "baseline": summarize(left) if left else None,
                                 "changed": summarize(right) if right else None,
                                 "status": child_results[-1]["outcome"]})
            return bool(left and right)

        for i, base in enumerate(ranked):
            for other in ranked[i + 1:]:
                changes = [name for name in names if getattr(base.profile, name) != getattr(other.profile, name)]
                if not changes:
                    continue
                coupled = tuple(changes) in (("load", "lazy"), ("expert_cache", "cpu_share"),
                                             ("flash", "key", "value"), ("key", "value"))
                if len(changes) != 1 and not coupled:
                    continue
                if set(changes) <= measured:
                    continue
                label = " + ".join(changes)
                if record(base, other.profile, label):
                    measured.update(changes)
        baseline = ranked[0]
        for name in names:
            if name in measured:
                continue
            compared = False
            for item in ranked[1:]:
                other = getattr(item.profile, name)
                if other == getattr(baseline.profile, name):
                    continue
                profile = replace(baseline.profile, **{name: other})
                try:
                    profile.validate(self.model.blocks, self.machine.cpu, self.command.projector is not None)
                except ConfigError:
                    continue
                compared = record(baseline, profile, name)
                if compared:
                    break
            if not compared:
                self.effects.append({"parameter": name, "status": "unmeasurable"})
        for a, b in zip(KV_PAIRS, KV_PAIRS[1:]):
            parent = next((item for item in ranked if (item.profile.key, item.profile.value) == a), None)
            child = next((item for item in ranked if (item.profile.key, item.profile.value) == b), None)
            if parent and child:
                flash = parent.result["effective"]["flash"]
                matching = replace(parent.profile, flash=flash)
                if b[1] != "f16" and flash == "off":
                    continue
                match_parent = self.candidate(matching, "refine")
                if match_parent:
                    name = "K precision at fixed N" if a[0] != b[0] else "V precision at fixed N"
                    switched = replace(matching, key=b[0], value=b[1])
                    record(match_parent, switched, name)
                    if child.profile.experts < matching.experts:
                        match_child = self.candidate(switched, "refine")
                        if match_child:
                            record(match_child, replace(switched, experts=child.profile.experts), "Experts returned to CUDA")
        for item in ranked:
            if not item.profile.expert_cache:
                continue
            possible = [other for other in ranked if not other.profile.expert_cache
                        and other.profile.experts < item.profile.experts
                        and abs(other.memory["vram"] - item.memory["vram"]) <= 256 * MIB
                        and all(getattr(item.profile, key) == getattr(other.profile, key)
                                for key in names if key not in {"experts", "expert_cache", "cpu_share"})]
            if possible:
                record(item, possible[0].profile, "Expert cache versus permanently resident experts")
                break

    def run(self):
        print("Calibrating 131,072-token context.", flush=True)
        baseline = self.baseline()
        roots = [self.fit_family(baseline, key, value) for key, value in KV_PAIRS]
        if not any(roots):
            self.note("No expert-only placement produced a measured 128K prefill/decode while respecting memory headroom.")
            return [], []
        print("Screening feasible worker, cache, batch, and thread settings.", flush=True)
        screened = []
        for root in roots:
            if not root:
                continue
            self.measure(root.profile, "quality-screen")
            ordinary = self.ordinary(root)
            screened.extend(ordinary)
            for parent in leaders(ordinary)[:2]:
                screened.extend(self.conditional(parent))
        print("Refining candidates at 16,384 input tokens.", flush=True)
        refined = self.refine(screened)
        if not refined:
            self.note("No screened configuration completed the 16K mixed workload.")
            return [], []
        f16 = [item for item in refined if (item.profile.key, item.profile.value) == ("f16", "f16")
               and item.profile.draft == 0]
        self._reference(max(f16, key=lambda item: balanced(item.metrics), default=roots[0]))
        rows = self.validate(refined)
        self.matched_effects(refined)
        return rank(rows), rows

    def _reference(self, full):
        for context in (CONTEXT, 32768, 8192):
            parent = full if context == CONTEXT else self.fit_family(self.baseline(context), "f16", "f16", context)
            if not parent:
                continue
            reference = [self.measure(parent.profile, "quality", context=context, seed=seed, variant=variant)
                         for variant, seed in enumerate(fixtures.SEEDS)]
            if all(row["outcome"] in {"ok", "quality-failure"} for row in reference):
                self.reference, self.reference_context = reference, context
                return
        self.note("No high-precision reference could complete locally. The report retains absolute fixture scores.")

    def validate(self, refined):
        ordered = distinct([*leaders(refined), *sorted(refined, key=lambda item: balanced(item.metrics), reverse=True)])
        if len(ordered) < 12:
            for parent in ordered[:3]:
                for step in (-1, 1, 2, 4):
                    n = parent.profile.experts + step
                    if 0 <= n <= self.model.blocks:
                        ordered = distinct([*ordered, self.candidate(replace(parent.profile, experts=n), "refine")])
        rows = []
        expected_prompt = None
        offset = 0
        width = 12
        while offset < len(ordered):
            group = ordered[offset:offset + width]
            results = defaultdict(list)
            failed = set()
            self.progress = (0, 3 * len(group))
            for i, seed in enumerate(fixtures.SEEDS):
                round_order = group[i:] + group[:i]
                for item in round_order:
                    if item.key not in failed:
                        result = self.measure(item.profile, "final", seed=seed, variant=0, repeat=i)
                        if result["outcome"] == "ok":
                            results[item.key].append(result)
                        else:
                            failed.add(item.key)
                    self.progress = (self.progress[0] + 1, self.progress[1])
            self.progress = (0, 0)
            for item in group:
                performance = results[item.key]
                if len(performance) < 3:
                    continue
                if not self._same_trial(performance):
                    self.note("A finalist's tokenized prompt or effective settings changed across repeats.")
                    continue
                expected_prompt = expected_prompt or performance[0]["prompt_hash"]
                if performance[0]["prompt_hash"] != expected_prompt:
                    self.note("A finalist produced a different rendered timing prompt and was excluded.")
                    continue
                quality = [self.measure(item.profile, "quality", seed=seed, variant=i)
                           for i, seed in enumerate(fixtures.SEEDS)]
                common = None
                if self.reference_context and self.reference_context < CONTEXT:
                    common = [self.measure(item.profile, "quality", context=self.reference_context, seed=seed, variant=i)
                              for i, seed in enumerate(fixtures.SEEDS)]
                scores = quality_summary(quality, self.reference, common)
                if self.command.projector and not all(entry.get("quality", {}).get("vision") for entry in quality):
                    scores["eligible"] = False
                if item.profile.draft and not all(entry.get("quality", {}).get("mtp-continuation") for entry in quality):
                    scores["eligible"] = False
                if item.profile.draft:
                    self._mtp_comparison(item.profile, quality, scores)
                rows.append({"profile": asdict(item.profile), "effective": performance[0]["effective"],
                             "summary": summarize(performance), "quality": scores, "eligible": scores["eligible"],
                             "performance": performance, "vision": [row.get("aux", {}).get("image") for row in quality]})
            if len(rank(rows)) >= 10:
                break
            offset += width
            width = max(2, 10 - len(rank(rows)))
        self._repeat_close(rows)
        return rows

    def _mtp_comparison(self, profile, results, summary):
        target = replace(profile, draft=0)
        name = "mtp-continuation"
        checks = [self.measure(target, "quality-mtp-target", seed=seed, variant=i)
                  for i, seed in enumerate(fixtures.SEEDS)]
        baseline = [entry.get("quality", {}).get(name, {}).get("pass", False)
                    for entry in checks if entry["outcome"] in {"ok", "quality-failure"}]
        if len(baseline) < 3 or sum(baseline) < 2:
            summary["inconclusive"].append("MTP target-only continuation")
            summary["eligible"] = False
        elif sum(expected and not result.get("quality", {}).get(name, {}).get("pass", False)
                 for expected, result in zip(baseline, results)) >= 2:
            summary["regressions"].append(name)
            summary["eligible"] = False

    @staticmethod
    def _same_trial(results):
        return len({fingerprint([item["prompt_hash"], item["effective"]]) for item in results}) == 1

    def _repeat_close(self, rows):
        eligible = sorted((row for row in rows if row["eligible"]), key=lambda row: balanced(row["summary"]), reverse=True)
        repeat = set()
        for a, b in zip(eligible[:10], eligible[1:11]):
            x, y = a["summary"], b["summary"]
            if (x["prefill_range"][0] * x["decode_range"][0] <= y["prefill_range"][1] * y["decode_range"][1]
                    and y["prefill_range"][0] * y["decode_range"][0] <= x["prefill_range"][1] * x["decode_range"][1]):
                repeat.update((fingerprint(a["effective"]), fingerprint(b["effective"])))
        for row in eligible:
            if fingerprint(row["effective"]) in repeat:
                extra = self.measure(Settings(**row["profile"]), "final", repeat=3)
                if extra["outcome"] == "ok" and self._same_trial([*row["performance"], extra]):
                    row["performance"].append(extra)
                    row["summary"] = summarize(row["performance"])

    def normal_replay(self, server):
        effective, _ = resolved_settings(server, self.model)
        tokens, expected = fixtures.lookup_fixture(server, CONTEXT - fixtures.QUALITY_BUDGET - 1024, 0)
        # Reuse the same early definitions in a native follow-up by appending to the
        # actual token history, then tokenizing only the added turn suffix.
        initial = server.complete(tokens, fixtures.QUALITY_BUDGET, fixtures.SEEDS[0], normal=True)
        first = fixtures.answer_content(initial)
        if initial.get("truncated") or not fixtures.json_matches(first, expected):
            raise TrialError("quality-failure", "Normal launch did not resolve the near-full coding fixture.")
        key, value = "HARBOR_5201", 617
        follow_messages = fixtures.conversation(fixtures.MARKER) + [
            {"role": "assistant", "content": first}, {"role": "user", "content":
             f"Use the original definition of {key} again. Return JSON with only that key and its original value."}]
        early_prompt = server.request("/detokenize", {"tokens": tokens})["content"]
        draft = server.template(follow_messages)
        original = server.template(follow_messages[:2])
        prefix, suffix = original.split(fixtures.MARKER)
        start = early_prompt.find(prefix)
        if start < 0 or not early_prompt.endswith(suffix):
            raise TrialError("context-loss", "The model template did not preserve the repository at normal replay.")
        body = early_prompt[start + len(prefix):len(early_prompt) - len(suffix)]
        follow_tokens = server.tokens(draft.replace(fixtures.MARKER, body, 1), special=True)
        if len(follow_tokens) + 768 >= CONTEXT:
            raise TrialError("context-loss", "The normal-launch follow-up does not fit its reserved answer space.")
        following = server.complete(follow_tokens, 768, fixtures.SEEDS[1], normal=True)
        if following.get("truncated") or not fixtures.json_matches(fixtures.answer_content(following), {key: value}):
            raise TrialError("quality-failure", "Normal launch failed the follow-up referring to an early definition.")
        if self.command.projector:
            image = server.chat(fixtures.image_messages(), fixtures.QUALITY_BUDGET, fixtures.SEEDS[0], normal=True)
            if not fixtures.json_matches(fixtures.answer_content(image), {"status": "READY", "code": 8472}):
                raise TrialError("quality-failure", "Normal launch did not answer the vision fixture.")
        self._accept_memory(server.monitor.summary())
        return effective
