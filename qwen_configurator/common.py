import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile
import time


MIB = 1024**2
GIB = 1024**3
CONTEXT = 131_072


class ConfigError(Exception):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("ascii")).hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as out:
        staging = Path(out.name)
        try:
            json.dump(value, out, indent=2, ensure_ascii=True)
        except BaseException:
            out.close()
            staging.unlink(missing_ok=True)
            raise
    try:
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def locked(path, announce=False, wait=True):
    """Kernel lock with automatic release on process exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(stream, fcntl.LOCK_UN)

        reported = False
        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if not wait:
                    raise ConfigError(f"Another launcher is using {path.stem}.") from exc
                if announce and not reported:
                    print(f"Waiting for another launcher to finish {path.stem}.", flush=True)
                    reported = True
                time.sleep(0.5)
        try:
            yield
        finally:
            release()
