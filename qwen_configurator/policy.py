from dataclasses import asdict, dataclass
from pathlib import Path
import os
import re
import sys

from .common import CONTEXT, ConfigError


VERSION = 2
KV_PAIRS = (("f16", "f16"), ("q8_0", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))
BATCHES = (64, 128, 256, 512, 1024, 2048, 4096)
UBATCHES = (32, 64, 128, 256, 512, 1024)


@dataclass(frozen=True)
class Rule:
    aliases: tuple[str, ...]
    owner: str
    baseline: object
    values: str
    condition: str
    evidence: str


def rule(flags, owner, baseline, values, evidence, condition="Always"):
    return Rule(tuple(flags.split()), owner, baseline, values, condition, evidence)


RULES = {
    "model": rule("--model -m", "user", "chosen quant", "pinned first shard", "Manifest, architecture and split"),
    "shard": rule("--shard --ple", "launcher", "Q8_0", "pinned second shard", "Shard metadata and successful decode"),
    "projector": rule("--mmproj -mm", "user", None, "pinned BF16 file", "Vision capability and known-answer image", "Vision"),
    "no_projector": rule("--no-mmproj --no-mmproj-auto", "launcher", True, "switch", "No image capability", "Text only"),
    "projector_offload": rule("--mmproj-offload", "launcher", True, "switch", "Projector on CUDA", "Vision"),
    "projector_device": rule("--mmproj-device -mmdev", "launcher", "selected GPU", "runtime CUDA identifier", "CUDA placement", "Vision"),
    "device": rule("--device -dev", "launcher", "selected GPU", "PCI-matched CUDA identifier", "NVML and startup PCI"),
    "split": rule("--split-mode -sm", "launcher", "none", "none", "Single CUDA adapter"),
    "gpu_layers": rule("--gpu-layers --n-gpu-layers -ngl", "launcher", "all", "all, or verified full layer count", "All layers and output offloaded"),
    "kv_offload": rule("--kv-offload", "launcher", True, "switch", "CUDA KV allocation"),
    "op_offload": rule("--op-offload", "launcher", True, "switch", "Build default or explicit enable"),
    "context": rule("--ctx-size -c", "launcher", CONTEXT, "131072", "Effective slot size"),
    "slots": rule("--parallel -np", "launcher", 1, "1", "One slot"),
    "no_shift": rule("--no-context-shift", "launcher", True, "switch", "Full prompt with no context shift"),
    "fit": rule("--fit -fit", "launcher", "off", "off", "All resolved settings"),
    "jinja": rule("--jinja", "launcher", True, "switch", "Embedded template"),
    "effort": rule("--reasoning-effort", "launcher", "high", "published sampling profile", "Pinned model card and template"),
    "temperature": rule("--temp --temperature", "launcher", 1.0, "published sampling profile", "Effective sampler"),
    "top_p": rule("--top-p", "launcher", 0.95, "published sampling profile", "Effective sampler"),
    "top_k": rule("--top-k", "launcher", 20, "published sampling profile", "Effective sampler"),
    "host": rule("--host", "launcher", "127.0.0.1", "loopback only", "Listener owned by child"),
    "port": rule("--port", "launcher", "available port", "loopback TCP port", "Listener owned by child"),
    "offline": rule("--offline", "launcher", True, "switch", "Local model and loopback"),
    "experts": rule("--n-cpu-moe -ncmoe", "launcher", 0, "0 through expert-bearing target blocks", "Expert override log and GPU allocations"),
    "batch": rule("--batch-size -b", "launcher", 512, str(BATCHES), "Effective n_batch and prefill measurement"),
    "ubatch": rule("--ubatch-size -ub", "launcher", 128, str(UBATCHES), "Effective n_ubatch and workspace"),
    "threads": rule("--threads -t", "launcher", "physical cores", "1 through accessible logical cores", "Effective decode pool"),
    "batch_threads": rule("--threads-batch -tb", "launcher", "physical cores", "1 through accessible logical cores", "Effective prefill pool"),
    "flash": rule("--flash-attn -fa", "launcher", "auto", "auto/on/off", "Resolved Flash Attention mode"),
    "key": rule("--cache-type-k -ctk", "launcher", "f16", "f16/q8_0/q4_0", "Resolved K and quality"),
    "value": rule("--cache-type-v -ctv", "launcher", "f16", "f16/q8_0/q4_0", "Resolved V and quality"),
    "expert_cache": rule("--moe-cache-mib", "launcher", 0, "0/256/512/1024/2048 MiB", "CUDA expert cache allocation", "CPU experts and spare VRAM"),
    "cpu_share": rule("--moe-cache-cpu-share", "launcher", None, "0/.25/.5/.75/1", "Misses after cache fill", "Active expert cache"),
    "load": rule("--load-mode -lm", "launcher", "auto", "auto/mmap", "Mapped model and table behavior", "Supported mmap"),
    "lazy": rule("--lazy-mode -lzm", "launcher", "auto", "auto/on/off", "Actual lazy table behavior", "Supported mapped GGUF and RAM/commit"),
    "repack_on": rule("--repack", "launcher", "runtime", "switch", "Buffer or kernel change", "CPU experts and RAM"),
    "repack_off": rule("--no-repack", "launcher", "runtime", "switch", "Buffer or kernel change", "CPU experts and RAM"),
    "cpu_mask": rule("--cpu-mask -C", "launcher", None, "performance-core mask", "Verified topology and pool", "Hybrid CPU with CPU experts"),
    "batch_mask": rule("--cpu-mask-batch -Cb", "launcher", None, "performance-core mask", "Verified topology and pool", "Hybrid CPU with CPU experts"),
    "cpu_strict": rule("--cpu-strict", "launcher", None, "1", "Strict decode pool", "CPU mask"),
    "batch_strict": rule("--cpu-strict-batch", "launcher", None, "1", "Strict batch pool", "Batch mask"),
    "spec": rule("--spec-type", "launcher", "none", "none/draft-mtp", "Target verification and draft activity", "Embedded MTP head"),
    "draft": rule("--spec-draft-n-max", "launcher", None, "1/2/3", "Proposed and accepted drafts", "Active MTP"),
    "image_batch": rule("--mtmd-batch-max-tokens", "launcher", "runtime", "256/512/1024", "Visual token count and encoding time", "Vision projector batching"),
    "log": rule("--verbosity --log-verbosity -lv", "launcher", 4, "4 for startup, 5 for placement audits",
                "Model metadata and resolved runtime settings"),
    "audit_logs": rule("--log-file", "runtime", "runtime", "unchanged", "Child output captured by launcher"),
    "prompt_cache": rule("--cache-prompt --no-cache-prompt", "benchmark", "runtime", "request cache_prompt=false", "Zero cached prompt tokens"),
    "slot_path": rule("--slot-save-path", "benchmark", "runtime", "private temporary directory", "Confirmed slot erase"),
    "seed": rule("--seed -s", "benchmark", "runtime", "fixture seed at request scope", "Recorded fixture seed"),
    "eos": rule("--ignore-eos", "benchmark", "runtime", "request timing only", "Fixed emitted output length"),
    "predict": rule("--n-predict --predict -n", "benchmark", "runtime", "request timing and quality budgets", "Emitted output count"),
}
FLAG = r"--?[A-Za-z0-9][A-Za-z0-9_-]*"


def child_environment(executable=None):
    prefixes = ("LLAMA_", "GGML_", "MTMD_", "CUDA_", "CUBLAS_", "NCCL_", "HF_")
    preserved = {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"}
    environment = {key: value for key, value in os.environ.items()
                   if not key.upper().startswith(prefixes) or key.upper() in preserved}
    if executable is not None:
        if sys.platform == "linux":
            # PyInstaller redirects the loader to its own bundled libraries for the launcher.
            library_key = "LD_LIBRARY_PATH_ORIG" if hasattr(sys, "_MEIPASS") else "LD_LIBRARY_PATH"
            libraries = environment.get(library_key)
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(executable.parent), libraries)))
        else:
            for key in ("APPDATA", "PROGRAMDATA"):
                directory = environment.get(key)
                if directory and (Path(directory) / "llama.cpp" / "config.ini").is_file():
                    environment[key] = str(executable.parent / "isolated-config")
    return environment


class Inventory:
    def __init__(self, help_text):
        self.options = []
        self.flags = {}
        self.matched = {}
        for line in help_text.splitlines():
            spec = re.match(rf"^\s*({FLAG}(?:,\s*{FLAG})*)(?=\s|$)", line)
            if not spec:
                continue
            flags = tuple(re.findall(FLAG, spec.group(1)))
            entry = {"flags": flags, "signature": line.strip(), "description": []}
            self.options.append(entry)
            for flag in flags:
                self.flags[flag] = entry
        # Retain wrapped descriptions without mistaking indented example switches for their text.
        index = -1
        for line in help_text.splitlines():
            spec = re.match(rf"^\s*({FLAG}(?:,\s*{FLAG})*)(?=\s|$)", line)
            if spec:
                index += 1
            elif index >= 0 and line.startswith(" "):
                self.options[index]["description"].append(line.strip())
        for key, entry in RULES.items():
            self.matched[key] = next((alias for alias in entry.aliases if alias in self.flags), None)

    def flag(self, key, required=True):
        flag = self.matched[key]
        if flag is None and required:
            raise ConfigError(f"This runtime lacks {RULES[key].aliases[0]}.")
        return flag

    def supports(self, *keys):
        return all(self.flag(key, required=False) for key in keys)

    def describe(self):
        return [{**option, "disposition": [
            {"canonical": key, "accepted": self.matched[key], **asdict(entry)}
            for key, entry in RULES.items() if set(option["flags"]) & set(entry.aliases)
        ] or [{"owner": "runtime", "baseline": "build default", "condition": "excluded from search"}]}
                for option in self.options]


@dataclass(frozen=True)
class Settings:
    experts: int
    threads: int
    batch_threads: int
    batch: int = 512
    ubatch: int = 128
    flash: str = "auto"
    key: str = "f16"
    value: str = "f16"
    expert_cache: int = 0
    cpu_share: float | None = None
    load: str = "auto"
    lazy: str = "auto"
    repack: bool | None = None
    cpu_mask: str | None = None
    batch_mask: str | None = None
    draft: int = 0
    image_batch: int | None = None

    def validate(self, blocks, cpu, vision):
        if type(self.experts) is not int or not 0 <= self.experts <= blocks:
            raise ConfigError(f"CPU expert layers must be in 0 through {blocks}.")
        if any(type(n) is not int or not 1 <= n <= cpu.logical for n in (self.threads, self.batch_threads)):
            raise ConfigError("The thread counts exceed the available CPU affinity.")
        if self.batch not in BATCHES or self.ubatch not in UBATCHES or self.ubatch > self.batch:
            raise ConfigError("Unsupported batch or microbatch token count.")
        if (self.key, self.value) not in KV_PAIRS or self.flash not in ("auto", "on", "off"):
            raise ConfigError("Unsupported cache type or Flash Attention mode.")
        if self.value != "f16" and self.flash == "off":
            raise ConfigError("Quantized V requires Flash Attention.")
        if self.expert_cache not in (0, 256, 512, 1024, 2048) or self.expert_cache and not self.experts:
            raise ConfigError("A GPU expert cache requires CPU experts and a supported cache size.")
        if self.cpu_share is not None and (not self.expert_cache or self.cpu_share not in (0, .25, .5, .75, 1)):
            raise ConfigError("CPU miss share requires a nonzero expert cache.")
        if (self.load, self.lazy) not in (("auto", "auto"), ("mmap", "on"), ("mmap", "off")):
            raise ConfigError("Unsupported mapped/lazy mode combination.")
        if self.repack is not None and (type(self.repack) is not bool or not self.experts):
            raise ConfigError("Repack experiments require CPU experts.")
        for mask, threads in ((self.cpu_mask, self.threads), (self.batch_mask, self.batch_threads)):
            if mask is not None and (mask != cpu.performance_mask or not self.experts
                                     or int(mask, 16).bit_count() < threads):
                raise ConfigError("CPU mask is incompatible with topology or thread count.")
        if self.draft not in (0, 1, 2, 3):
            raise ConfigError("Unsupported MTP draft length.")
        if self.image_batch is not None and (not vision or self.image_batch not in (256, 512, 1024)):
            raise ConfigError("Image batching requires vision and a supported token count.")


def sampling_from_card(card):
    profile = next((line for line in card.splitlines()
                    if "temperature" in line and "top-p" in line and "top-k" in line and "reasoning effort" in line.lower()), "")
    matches = [re.search(pattern, profile, re.I) for pattern in (
        r"temperature\s+(\d+(?:\.\d+)?)", r"top-p\s+(\d+(?:\.\d+)?)", r"top-k\s+(\d+)",
        r"default\s+is\s+`?(high|xhigh|low|off)\b",
    )]
    if not all(matches):
        raise ConfigError("Cannot pin the documented sampler and reasoning effort for this model revision.")
    temperature, top_p, top_k, effort = [match.group(1) for match in matches]
    return {"temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k), "effort": effort}


@dataclass(frozen=True)
class Command:
    executable: Path
    inventory: Inventory
    model: Path
    shard: Path
    projector: Path | None
    device: str
    blocks: int
    gpu_layers: int
    cpu: object
    sampling: dict

    def args(self, profile, port, context=CONTEXT, audit=False, slot_path=None):
        profile.validate(self.blocks, self.cpu, self.projector is not None)
        args = [str(self.executable)]
        inventory = self.inventory

        def append(key, value=True, required=True):
            flag = inventory.flag(key, required)
            if flag:
                args.append(flag)
                if value is not True:
                    args.append(str(value))

        for key, value in (
            ("model", self.model), ("device", self.device), ("split", "none"), ("context", context), ("slots", 1),
            ("host", "127.0.0.1"), ("port", port), ("fit", "off"), ("no_shift", True), ("jinja", True),
            ("offline", True), ("experts", profile.experts), ("batch", profile.batch), ("ubatch", profile.ubatch),
            ("threads", profile.threads), ("batch_threads", profile.batch_threads),
            ("key", profile.key), ("value", profile.value), ("flash", profile.flash),
        ):
            append(key, value)
        for key, value in self.sampling.items():
            append(key, value)
        layers = inventory.flags[inventory.flag("gpu_layers")]
        supports_all = "'all'" in " ".join([layers["signature"], *layers["description"]])
        append("gpu_layers", "all" if supports_all else self.gpu_layers)
        for key in ("kv_offload", "op_offload"):
            append(key, required=False)
        if inventory.supports("shard"):
            if "," in str(self.shard):
                raise ConfigError("The CUDA runtime's shard option cannot read cache paths containing a comma.")
            append("shard", self.shard)
        if self.projector:
            append("projector", self.projector)
            append("projector_offload", required=False)
            append("projector_device", self.device, required=False)
        else:
            append("no_projector", required=False)
        if profile.expert_cache:
            append("expert_cache", profile.expert_cache)
        if profile.cpu_share is not None:
            append("cpu_share", profile.cpu_share)
        if profile.load != "auto":
            append("load", profile.load)
            append("lazy", profile.lazy)
        if profile.repack is not None:
            append("repack_on" if profile.repack else "repack_off")
        for key, strict, mask in (("cpu_mask", "cpu_strict", profile.cpu_mask),
                                  ("batch_mask", "batch_strict", profile.batch_mask)):
            if mask:
                append(key, mask)
                append(strict, 1)
        if profile.cpu_mask and not profile.batch_mask:
            append("batch_mask", hex(sum(1 << cpu for cpu in self.cpu.affinity)))
            append("batch_strict", 0)
        if profile.draft:
            append("spec", "draft-mtp")
            append("draft", profile.draft)
        else:
            append("spec", "none", required=False)
        if profile.image_batch is not None:
            append("image_batch", profile.image_batch)
        append("log", 5 if audit else 4)
        if slot_path is not None:
            append("slot_path", slot_path, required=False)
        return args
