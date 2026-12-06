"""Content identities and durable writes; this module never loads a model."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def seal_record(row: dict) -> dict:
    payload = {key: value for key, value in row.items() if key != "record_hash"}
    return {**payload, "record_hash": canonical_hash(payload)}


def verify_record(row: dict) -> None:
    if row.get("record_hash") != seal_record(row)["record_hash"]:
        raise ValueError("committed record content hash mismatch")


def stable_seed(*parts: Any) -> int:
    """Independent of process hash randomization, mtime, and output paths."""
    digest = hashlib.sha256(canonical_json(list(parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_directory(path: str | Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + destination.name + ".",
                                             suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_jsonl(path: str | Path, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + destination.name + ".",
                                             suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path: str | Path, row: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    rows = []
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"uncommitted or malformed JSONL at {source}:{number}; reconcile before resume") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row must be an object at {source}:{number}")
            rows.append(row)
    return rows


def verify_protocol(path: str | Path, payload: dict, *, prior_output: bool = False) -> str:
    """Freeze an identity once and reject changed inputs/configuration on resume."""
    source = Path(path)
    identity = canonical_hash(payload)
    document = {"fingerprint": identity, "protocol": payload}
    if source.exists():
        existing = json.loads(source.read_text(encoding="utf-8"))
        if existing != document:
            raise ValueError(f"resume protocol/input/config mismatch: {source}")
    else:
        if prior_output:
            raise ValueError(f"existing outputs have no verified protocol: {source}; use a new run directory")
        atomic_write_json(source, document)
    return identity


@contextmanager
def output_lock(path: str | Path) -> Iterator[None]:
    """Nonblocking POSIX file lock; only the owner writes the corresponding output."""
    import fcntl
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another worker owns {destination}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def model_failure_reason(error: Exception) -> str | None:
    """Only known sampling failures are terminal scientific outcomes.

    OOM, file/network errors and unknown exceptions propagate to the caller's
    bounded infrastructure-retry controller.
    """
    message = str(error).lower()
    if isinstance(error, RuntimeError) and (
        "probability tensor contains" in message or "invalid multinomial distribution" in message
    ):
        return "invalid_sampling_probabilities"
    return None


def verify_backend_configuration(backend, model: dict, *, default_max_new_tokens: int = 256) -> None:
    """A reused resident model must implement the exact recorded generation config."""
    expected = {
        "model_name": model["name"], "quantization": model.get("quantization", "int4"),
        "device": model.get("device", "cuda:0"),
        "max_new_tokens": int(model.get("max_new_tokens", default_max_new_tokens)),
        "temperature": float(model.get("temperature", 0.8)), "top_p": float(model.get("top_p", 0.8)),
        "audio_vocab_size": int(model.get("audio_vocab_size", 16384)),
    }
    for name, value in expected.items():
        if getattr(backend, name, None) != value:
            raise ValueError(f"resident backend {name} does not match the frozen configuration")
