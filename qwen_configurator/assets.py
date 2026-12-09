from dataclasses import dataclass
import hashlib
import io
from http.client import HTTPException
from pathlib import Path, PurePosixPath
import os
import re
import shutil
import stat
import tarfile
import tempfile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import json
import zipfile

from .common import ConfigError, MIB, atomic_json, locked, read_json, sha256
from .progress import DownloadProgress


QUANTS = ("IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S")
REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
GITHUB = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
HF = "https://huggingface.co"
MODEL = "Qwen4-35B-A3B-GSQ-RCO-{quant}-00001-of-00002.gguf"
TABLE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
PROJECTOR = "mmproj-Qwen4-35B-A3B-BF16.gguf"


def request(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": "Qwen4Llama/1", **(headers or {})}), timeout=90)


def get_json(url):
    with request(url, {"Accept": "application/vnd.github+json"} if url.startswith(GITHUB) else None) as response:
        return json.load(response)


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    size: int
    digest: str
    identity: str

    def __post_init__(self):
        if self.size <= 0 or not re.fullmatch(r"[a-f0-9]{64}", self.digest):
            raise ConfigError(f"Missing published SHA-256 or length for {self.name}.")


@dataclass(frozen=True)
class Release:
    tag: str
    published: str
    cuda: str
    runtime: Asset
    libraries: Asset

    @property
    def executable(self):
        return "llama-server" if self.runtime.name.lower().endswith(".tar.gz") else "llama-server.exe"


@dataclass(frozen=True)
class Manifest:
    revision: str
    weights: Asset
    table: Asset
    projector: Asset | None
    card: Asset

    def files(self):
        return tuple(asset for asset in (self.weights, self.table, self.projector) if asset is not None)

    def path(self, cache, asset):
        return cache / "models" / asset.digest / PurePosixPath(asset.name).name


def github_asset(raw):
    return Asset(raw["name"], raw["browser_download_url"], raw["size"],
                 (raw.get("digest") or "").removeprefix("sha256:"), str(raw["id"]))


def binary_pair(release, *, linux=False):
    by_kind = {"runtime": {}, "libraries": {}}
    tag = release["tag_name"].lower()
    for raw in release.get("assets", []):
        name = raw["name"].lower()
        if linux:
            cuda = re.fullmatch(rf"(cudart-)?llama-{re.escape(tag)}-bin-ubuntu-cuda-(13\.\d+)-x64\.tar\.gz", name)
            if not cuda:
                continue
            kind = "libraries" if cuda.group(1) else "runtime"
            version = cuda.group(2)
        else:
            cuda = re.search(r"(?:cudart|cuda)[-_]?(13\.\d+)(?:\.\d+)?(?=[-_\.])", name)
            if not (cuda and name.endswith(".zip") and re.search(r"(?:win|windows)[-_]", name)
                    and re.search(r"(?:x64|x86_64|amd64)(?:[-_\.]|$)", name)):
                continue
            kind = "libraries" if "cudart" in name else "runtime"
            if kind == "runtime" and not name.startswith("llama-"):
                continue
            if name.startswith("llama-") and not name.startswith(f"llama-{tag}-"):
                continue
            version = cuda.group(1)
        if version in by_kind[kind]:
            raise ConfigError(f"Ambiguous {kind} archives for CUDA {version} in {release['tag_name']}.")
        by_kind[kind][version] = raw
    shared = by_kind["runtime"].keys() & by_kind["libraries"].keys()
    if not shared:
        return None
    version = max(shared, key=lambda value: tuple(map(int, value.split("."))))
    return Release(release["tag_name"], release["published_at"], version,
                   github_asset(by_kind["runtime"][version]), github_asset(by_kind["libraries"][version]))


def resolve_release(fetch=get_json, read=request, *, linux=False):
    seen = set()
    for page in range(1, 11):
        releases = fetch(f"{GITHUB}?per_page=30&page={page}")
        if not releases:
            break
        builds = []
        for release in releases:
            if release.get("draft") or not release.get("published_at"):
                continue
            tag = release["tag_name"]
            if tag in seen:
                continue
            seen.add(tag)
            pair = binary_pair(release, linux=linux)
            if pair:
                builds.append(pair)
                continue
            pointer = next((raw for raw in release.get("assets", []) if raw["name"] == "nightly-tag.txt"), None)
            if pointer:
                asset = github_asset(pointer)
                with read(asset.url) as response:
                    data = response.read(asset.size + 1)
                if len(data) != asset.size or hashlib.sha256(data).hexdigest() != asset.digest:
                    raise ConfigError(f"Release pointer {tag} failed verification.")
                target = data.decode("ascii").strip()
                if not re.fullmatch(r"[\w.-]+", target):
                    raise ConfigError(f"Invalid linked binary tag in {tag}.")
                if target not in seen:
                    binary = fetch(f"{GITHUB}/tags/{quote(target)}")
                    if binary.get("published_at") and not binary.get("draft"):
                        seen.add(target)
                        pair = binary_pair(binary, linux=linux)
                        if pair:
                            builds.append(pair)
        if builds:
            return max(builds, key=lambda build: (build.published, build.tag))
    system = "Ubuntu" if linux else "Windows"
    raise ConfigError(f"Official llama.cpp releases contain no matched {system} x64 CUDA 13 build.")


def resolve_manifest(quant, vision, fetch=get_json, read=request):
    if quant not in QUANTS:
        raise ConfigError(f"Unsupported quantization {quant}.")
    base = f"{HF}/api/models/{REPO}"
    revision = fetch(f"{base}/revision/main")["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ConfigError("Hugging Face did not return a commit SHA.")
    listing = fetch(f"{base}/revision/{revision}?blobs=true")
    if listing.get("sha") != revision:
        raise ConfigError("Hugging Face returned metadata for a different revision.")
    siblings = {item["rfilename"]: item for item in listing["siblings"]}

    def asset(name):
        raw = siblings.get(name)
        if raw is None:
            raise ConfigError(f"Missing {name} at model revision {revision}.")
        return Asset(name, f"{HF}/{REPO}/resolve/{revision}/{quote(name)}", raw.get("size") or 0,
                     raw.get("lfs", {}).get("sha256", ""), f"{revision}:{name}")

    weights, table = asset(MODEL.format(quant=quant)), asset(TABLE)
    projector = asset(PROJECTOR) if vision else None
    card_url = f"{HF}/{REPO}/resolve/{revision}/README.md"
    card_meta = siblings.get("README.md", {})
    with read(card_url) as response:
        card_data = response.read(MIB)
    blob = hashlib.sha1(f"blob {len(card_data)}\0".encode("ascii") + card_data).hexdigest()
    if len(card_data) >= MIB or card_meta.get("blobId") != blob:
        raise ConfigError("Pinned model card failed Git blob verification.")
    card = Asset("README.md", card_url, len(card_data), hashlib.sha256(card_data).hexdigest(), revision)
    return Manifest(revision, weights, table, projector, card), card_data.decode("utf-8")


def _file_identity(path):
    meta = path.stat()
    return [meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns, meta.st_ino]


def verified(asset, path):
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    marker = path.with_suffix(path.suffix + ".verified.json")
    identity = _file_identity(path)
    expected = {"sha256": asset.digest, "stat": identity}
    try:
        # A rewrite can share the asset's timestamp when the verification and write happen in the same clock tick.
        if marker.stat().st_mtime_ns > identity[1] and read_json(marker) == expected:
            return True
    except (OSError, ValueError):
        pass
    if sha256(path) != asset.digest or _file_identity(path) != identity:
        return False
    try:
        atomic_json(marker, expected)
    except OSError:
        pass  # The hash still validates a file on a read-only cache.
    return True


def _partial_size(asset, path):
    part = path.with_suffix(path.suffix + ".part")
    try:
        if read_json(part.with_suffix(".identity.json")) == [asset.identity, asset.size, asset.digest]:
            size = part.stat().st_size
            if size <= asset.size:
                return size
    except (OSError, ValueError):
        pass
    return 0


def remaining(asset, path):
    return 0 if verified(asset, path) else asset.size - _partial_size(asset, path)


def download(asset, path, read=request, *, label=None):
    label = label or asset.name
    with locked(path.with_suffix(path.suffix + ".lock"), announce=True):
        marker = path.with_suffix(path.suffix + ".verified.json")
        if not verified(asset, path):
            part = path.with_suffix(path.suffix + ".part")
            identity = part.with_suffix(".identity.json")
            offset = _partial_size(asset, path)
            if not offset:
                part.unlink(missing_ok=True)
            atomic_json(identity, [asset.identity, asset.size, asset.digest])
            if offset < asset.size:
                action = "Resuming download of" if offset else "Downloading"
                print(f"{action} {label} ({asset.size:,} bytes).", flush=True)
                _transfer(asset, part, offset, read)
            if part.stat().st_size != asset.size:
                raise ConfigError(f"Incomplete transfer for {asset.name}. Relaunch to resume.")
            print(f"Verifying SHA-256 for {label}.", flush=True)
            if sha256(part) != asset.digest:
                part.unlink()
                identity.unlink(missing_ok=True)
                raise ConfigError(f"Published SHA-256 mismatch for {asset.name}.")
            os.replace(part, path)
            identity.unlink(missing_ok=True)
        else:
            print(f"Using cached {label}.", flush=True)
        atomic_json(marker, {"sha256": asset.digest, "stat": _file_identity(path)})
    return path


def _transfer(asset, part, offset, read):
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with read(asset.url, headers) as response:
        status = getattr(response, "status", 200)
        if status == 206:
            expected = f"bytes {offset}-{asset.size - 1}/{asset.size}"
            if response.headers.get("Content-Range") != expected:
                raise ConfigError(f"Invalid resume range for {asset.name}.")
        elif status == 200:
            if offset:
                print("The download host returned the whole file. Restarting from the beginning.", flush=True)
            offset = 0
        else:
            raise ConfigError(f"HTTP {status} downloading {asset.name}.")
        size = offset
        receive = getattr(response, "read1", response.read)
        with DownloadProgress(asset.size, offset) as progress, part.open("ab" if offset else "wb") as stream:
            while chunk := receive(MIB):
                size += len(chunk)
                if size > asset.size:
                    raise ConfigError(f"The transfer exceeded the pinned size of {asset.name}.")
                stream.write(chunk)
                progress.advance(size)


def runtime_paths(cache, release):
    archives = tuple(cache / "downloads" / asset.digest / asset.name
                     for asset in (release.runtime, release.libraries))
    version = f"{release.tag}-cuda-{release.cuda}-{release.runtime.digest[:12]}-{release.libraries.digest[:12]}"
    return cache / "runtime" / version, archives


def runtime_inventory(directory, executable="llama-server.exe"):
    paths = sorted(directory.iterdir())
    if executable == "llama-server":
        needed = (executable, "libggml-cuda.so", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13")
        paths = [path for path in paths if path.name != "installed.json"]
        root = directory.resolve()
        for path in paths:
            if path.is_symlink() and (path.resolve().parent != root or not path.is_file()):
                raise ConfigError(f"Invalid CUDA runtime symlink {path.name}.")
        files = {path.name for path in paths if path.is_file()}
    else:
        needed = (executable, "ggml-cuda.dll", "cudart64_13.dll", "cublas64_13.dll", "cublaslt64_13.dll")
        files = {path.name.lower() for path in paths if path.is_file()}
        paths = [path for path in paths if path.suffix.lower() in {".dll", ".exe"}]
    missing = [name for name in needed if name not in files]
    if missing:
        raise ConfigError(f"CUDA runtime is missing {', '.join(missing)}.")
    if executable == "llama-server" and not os.access(directory / executable, os.X_OK):
        raise ConfigError("llama-server cannot execute. Check its permissions and whether the cache volume is mounted noexec.")
    return {path.name: sha256(path) for path in paths if path.is_file()}


def verify_runtime(directory, executable="llama-server.exe"):
    try:
        return read_json(directory / "installed.json") == runtime_inventory(directory, executable)
    except (OSError, ConfigError, RuntimeError, ValueError):
        return False


class RemoteZip:
    """Fetch only the archive index to size runtime extraction before downloads."""

    def __init__(self, asset):
        self.asset = asset
        self.offset = 0
        self.base = -1
        self.buffer = b""

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        starts = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.asset.size}
        self.offset = starts[whence] + offset
        if self.offset < 0:
            raise OSError("Negative ZIP index position")
        return self.offset

    def read(self, size=-1):
        remaining = max(self.asset.size - self.offset, 0)
        size = min(size, remaining) if size >= 0 else remaining
        if not size:
            return b""
        if size > 16 * MIB:
            raise OSError("ZIP index exceeds the metadata read limit")
        if self.offset < self.base or self.offset + size > self.base + len(self.buffer):
            start = max(0, self.offset - MIB // 2)
            end = min(self.asset.size, max(start + MIB, self.offset + size)) - 1
            with request(self.asset.url, {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}) as response:
                if (response.status != 206 or response.headers.get("Content-Range") !=
                        f"bytes {start}-{end}/{self.asset.size}"):
                    raise OSError("The archive host did not honor the metadata range")
                self.buffer = response.read(end - start + 1)
                self.base = start
                if len(self.buffer) != end - start + 1:
                    raise OSError("The archive host returned an incomplete ZIP index range")
        position = self.offset - self.base
        self.offset += size
        return self.buffer[position:position + size]


def runtime_budget(cache, release, estimate_remote=False):
    directory, archives = runtime_paths(cache, release)
    if verify_runtime(directory, release.executable):
        return 0, 0
    missing = sum(remaining(asset, path) for asset, path in zip((release.runtime, release.libraries), archives))
    if release.executable == "llama-server":
        if not missing:
            size = 0
            for path in archives:
                with tarfile.open(path, "r|gz") as archive:
                    size += sum(item.size for item in archive if item.isfile())
            return 0, size
        # A gzip tarball has no remotely seekable index. Read the actual sizes before extracting.
        return missing, 5 * (release.runtime.size + release.libraries.size)
    if all(path.is_file() for path in archives) and not missing:
        with zipfile.ZipFile(archives[0]) as runtime, zipfile.ZipFile(archives[1]) as libraries:
            return missing, sum(item.file_size for archive in (runtime, libraries) for item in archive.infolist())
    if estimate_remote:
        try:
            with zipfile.ZipFile(RemoteZip(release.runtime)) as runtime, zipfile.ZipFile(RemoteZip(release.libraries)) as libraries:
                return missing, sum(item.file_size for archive in (runtime, libraries) for item in archive.infolist())
        except (OSError, URLError, HTTPException, zipfile.BadZipFile):
            pass
    return missing, 5 * (release.runtime.size + release.libraries.size)


def install_runtime(cache, release, downstream_bytes=0):
    directory, archives = runtime_paths(cache, release)
    with locked(directory.with_suffix(".lock"), announce=True):
        if verify_runtime(directory, release.executable):
            print(f"Using installed llama.cpp {release.tag} with CUDA {release.cuda}.", flush=True)
            return directory / release.executable
        download(release.runtime, archives[0], label=f"llama.cpp {release.tag}")
        download(release.libraries, archives[1], label=f"CUDA {release.cuda} libraries")
        _, staging = runtime_budget(cache, release)
        require_space(cache, staging + downstream_bytes)
        print("Extracting llama.cpp and the CUDA libraries.", flush=True)
        with tempfile.TemporaryDirectory(prefix="extract-", dir=directory.parent) as temp:
            staging_dir = Path(temp) / "runtime"
            staging_dir.mkdir()
            for archive in archives:
                _extract(archive, staging_dir)
            print("Checking the extracted executable and CUDA libraries.", flush=True)
            atomic_json(staging_dir / "installed.json", runtime_inventory(staging_dir, release.executable))
            if directory.exists():
                with tempfile.TemporaryDirectory(prefix="invalid-", dir=directory.parent) as old:
                    retired = Path(old) / "runtime"
                    directory.rename(retired)
                    try:
                        staging_dir.rename(directory)
                    except BaseException:
                        retired.rename(directory)
                        raise
            else:
                staging_dir.rename(directory)
        return directory / release.executable


def _extract(archive, directory):
    if archive.name.lower().endswith(".tar.gz"):
        return _extract_tar(archive, directory)
    with zipfile.ZipFile(archive) as source:
        for item in source.infolist():
            path = PurePosixPath(item.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in item.filename or stat.S_ISLNK(item.external_attr >> 16):
                raise ConfigError(f"Invalid runtime ZIP member {item.filename}.")
            if item.is_dir():
                continue
            target = directory / path.name
            with source.open(item) as candidate:
                _install_member(candidate, target, f"ZIP member {item.filename}")


def _extract_tar(archive, directory):
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            path = PurePosixPath(item.name)
            if path.is_absolute() or ".." in path.parts or (not path.name and not item.isdir()):
                raise ConfigError(f"Invalid runtime TAR member {item.name}.")
            if item.isdir():
                continue
            target = directory / path.name
            if item.issym():
                link = PurePosixPath(item.linkname)
                if link.is_absolute() or len(link.parts) != 1 or link.name == ".." or target.exists() or target.is_symlink():
                    raise ConfigError(f"Invalid runtime TAR symlink {item.name}.")
                target.symlink_to(link)
            elif item.isfile():
                with source.extractfile(item) as candidate:
                    _install_member(candidate, target, f"TAR member {item.name}")
                if item.mode & 0o111:
                    target.chmod(0o755)
            else:
                raise ConfigError(f"Invalid runtime TAR member {item.name}.")


def _install_member(candidate, target, description):
    if target.is_symlink():
        raise ConfigError(f"Conflicting runtime {description}.")
    if not target.exists():
        with target.open("xb") as installed:
            shutil.copyfileobj(candidate, installed, MIB)
        return
    with target.open("rb") as installed:
        while block := candidate.read(MIB):
            if block != installed.read(len(block)):
                raise ConfigError(f"Conflicting runtime {description}.")
        if installed.read(1):
            raise ConfigError(f"Conflicting runtime {description}.")


def require_space(cache, required):
    free = shutil.disk_usage(cache).free
    if free < required:
        raise ConfigError(f"Cache volume has {free:,} free bytes. This stage requires {required:,} bytes.")


def place_companion(weights, table, asset, cache):
    target = weights.with_name(weights.name.replace("-00001-of-", "-00002-of-"))
    with locked(target.with_suffix(".lock"), announce=True):
        if target.is_file() and (target.samefile(table) or verified(asset, target)):
            return target
        staging = target.with_suffix(".link-part")
        staging.unlink(missing_ok=True)
        try:
            try:
                os.link(table, staging)
            except OSError:
                print(f"Hard links unavailable. The companion copy needs {asset.size:,} additional bytes.", flush=True)
                require_space(cache, asset.size)
                shutil.copyfile(table, staging)
                if sha256(staging) != asset.digest:
                    raise ConfigError("The materialized GGUF companion failed SHA-256 verification.")
            os.replace(staging, target)
            atomic_json(target.with_suffix(target.suffix + ".verified.json"),
                        {"sha256": asset.digest, "stat": _file_identity(target)})
        finally:
            staging.unlink(missing_ok=True)
    return target
