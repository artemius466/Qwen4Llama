import re
import struct
from dataclasses import dataclass

from .common import ConfigError, GIB


SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps\.")


class Reader:
    def __init__(self, stream):
        self.stream = stream

    def take(self, count):
        value = self.stream.read(count)
        if len(value) != count:
            raise ConfigError("Truncated GGUF header.")
        return value

    def value(self, fmt):
        item = struct.Struct("<" + fmt)
        return item.unpack(self.take(item.size))[0]

    def string(self, keep=True):
        size = self.value("Q")
        if size > 64 * 1024**2:
            raise ConfigError("Invalid GGUF string length.")
        if keep:
            return self.take(size).decode("utf-8", "replace")
        self.stream.seek(size, 1)

    def metadata(self, kind, keep):
        if kind in SCALARS:
            return self.value(SCALARS[kind])
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            element = self.value("I")
            length = self.value("Q")
            if length > 16_000_000 or element == 9:
                raise ConfigError("Unsupported GGUF metadata array.")
            if element in SCALARS:
                self.stream.seek(length * struct.calcsize("<" + SCALARS[element]), 1)
            elif element == 8:
                for _ in range(length):
                    self.string(False)
            else:
                raise ConfigError("Unsupported GGUF array element.")
            return None
        raise ConfigError(f"Unknown GGUF metadata type {kind}.")


def inspect(path, full_size=None):
    with path.open("rb") as stream:
        reader = Reader(stream)
        if reader.take(4) != b"GGUF" or reader.value("I") not in (2, 3):
            raise ConfigError(f"Unsupported GGUF header in {path.name}.")
        count, fields = reader.value("Q"), reader.value("Q")
        if max(count, fields) > 1_000_000:
            raise ConfigError(f"Implausible GGUF header counts in {path.name}.")
        metadata = {}
        for _ in range(fields):
            key = reader.string()
            keep = not key.startswith("tokenizer.")
            value = reader.metadata(reader.value("I"), keep)
            if keep and value is not None:
                metadata[key] = value
        offsets = []
        for _ in range(count):
            name, dimensions = reader.string(), reader.value("I")
            if not 1 <= dimensions <= 4:
                raise ConfigError(f"Invalid GGUF shape for {name}.")
            reader.take(dimensions * 8)
            kind, offset = reader.value("I"), reader.value("Q")
            offsets.append((offset, name, kind))
        alignment = metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or alignment <= 0 or alignment > 4096:
            raise ConfigError("Invalid GGUF tensor alignment.")
        start = (stream.tell() + alignment - 1) // alignment * alignment
    boundary = (full_size if full_size is not None else path.stat().st_size) - start
    tensors = {}
    for (offset, name, kind), (end, _, _) in zip(sorted(offsets), sorted(offsets)[1:] + [(boundary, "", 0)]):
        if not 0 <= offset < end <= boundary or name in tensors:
            raise ConfigError(f"Invalid GGUF tensor offset for {name}.")
        tensors[name] = (end - offset, kind)
    return metadata, tensors


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    blocks: int
    gpu_layers: int
    expert_tensors: tuple[str, ...]
    experts: tuple[int, ...]
    dense_bytes: int
    embedding_bytes: int
    table_bytes: int
    projector_bytes: int
    mtp: bool

    def estimate(self, free, reserve, context):
        # A starting estimate only. Sparse attention, the indexer and recurrent
        # allocations are independent and are measured by the first real probes.
        allowance = free - reserve - self.projector_bytes - int((0.5 + 2.5 * context / 131072) * GIB)
        resident = self.dense_bytes + sum(self.experts)
        for n in range(self.blocks + 1):
            if resident <= allowance:
                return n
            if n < self.blocks:
                resident -= self.experts[n]
        return self.blocks


def model_info(weights, table, projector=None):
    metadata, tensors = inspect(weights)
    table_metadata, embeddings = inspect(table)
    architecture = metadata.get("general.architecture")
    if architecture != "qwen4exp" or metadata.get("split.count") != 2 or metadata.get("split.no") != 0:
        raise ConfigError("The first GGUF does not identify a split Qwen4 expert model.")
    if table_metadata.get("general.architecture", architecture) != architecture or table_metadata.get("split.no") != 1:
        raise ConfigError("The companion GGUF does not identify as the second Qwen4 shard.")
    if (table_metadata.get("split.count") != 2
            or table_metadata.get("split.tensors.count") != len(tensors) + len(embeddings)
            or metadata.get("split.tensors.count") != len(tensors) + len(embeddings)):
        raise ConfigError("The companion GGUF has the wrong split count.")
    ngram = [(name, size, kind) for name, (size, kind) in embeddings.items()
             if "ngram" in name.lower() or "per_layer" in name.lower()]
    if not ngram or not any(kind == 8 for _, _, kind in ngram):
        raise ConfigError("The companion shard does not contain a Q8_0 n-gram embedding tensor.")
    layers = metadata.get(f"{architecture}.block_count", 0)
    draft = metadata.get(f"{architecture}.nextn_predict_layers", 0)
    experts = {}
    expert_names = []
    dense = 0
    token_embedding = 0
    for name, (size, _) in tensors.items():
        if name.startswith("token_embd."):
            token_embedding += size
            continue
        layer = re.match(r"blk\.(\d+)\.", name)
        if layer and draft and int(layer.group(1)) >= layers - draft:
            continue
        expert = EXPERT.match(name)
        if expert:
            block = int(expert.group(1))
            experts[block] = experts.get(block, 0) + size
            expert_names.append(name)
        else:
            dense += size
    if sorted(experts) != list(range(layers - draft)) or not experts:
        raise ConfigError("GGUF expert-bearing blocks do not match the target architecture.")
    if projector:
        projection, _ = inspect(projector)
        if projection.get("general.architecture") != "clip":
            raise ConfigError("The pinned projector is missing compatible vision metadata.")
    return ModelInfo(architecture, len(experts), layers + 1, tuple(expert_names),
                     tuple(experts[i] for i in sorted(experts)), dense, token_embedding,
                     sum(size for _, size, _ in ngram), projector.stat().st_size if projector else 0, bool(draft))
