"""Small control records and integrity checks around the PyTorch DCP backend.

PyTorch owns tensor files, metadata and distributed I/O. One training job owns
the output directory. Files are immutable once manifest.json is published.
Failures before latest replacement
leave the old pointer intact; incomplete generations can be retried by the same
job. A directory-fsync error after replacement leaves durability unconfirmed,
but the visible pointer still refers to a complete published checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Callable


def atomic_write(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(encoded))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Checkpoint metadata must be an object: {path.name}")
    return result


def file_record(path: Path) -> dict:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
            size += len(block)
    return {"file": path.name, "size": size, "sha256": digest.hexdigest()}


def step_name(step: int) -> str:
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")
    return f"step_{step:08d}"


def validate_save_directory(step_dir: Path) -> None:
    """Admit retries only on private output files in the job's shared directory."""
    def present_directory(path: Path) -> bool:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(mode):
            raise ValueError(f"Checkpoint output requires a directory without links: {path}")
        return True

    if not present_directory(step_dir):
        return
    manifest = step_dir / "manifest.json"
    if manifest.is_symlink() or manifest.exists():
        raise FileExistsError(f"Checkpoint step already published or linked: {step_dir}")
    data_dir = step_dir / "data"
    if present_directory(data_dir):
        # DCP may overwrite any of these files before manifest publication.
        for path in data_dir.iterdir():
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Checkpoint retry requires regular files without links: {path}")


def data_files(directory: Path) -> list[Path]:
    """Inventory the completed FileSystemWriter output, without decoding DCP."""
    paths = sorted(directory.iterdir())
    if not paths or any(not path.is_file() for path in paths) or not (directory / ".metadata").is_file():
        raise ValueError("Checkpoint DCP directory must contain complete files and .metadata")
    return paths


__all__ = ("atomic_write", "write_json", "read_json", "file_record", "step_name",
           "validate_save_directory", "data_files")
