"""Filesystem boundaries shared by the training and weight export commands."""
from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import Iterable

from tierweave.training.checkpointing.filesystem import step_name
from tierweave.training.checkpointing.manager import read_latest_step


_RUN_METADATA = ("config.json", "latest.json", "manifest.json")


def _step_path(path: Path) -> bool:
    # Path.resolve() can preserve mixed case on case-insensitive volumes.
    name = path.name.casefold()
    suffix = name.removeprefix("step_")
    return suffix.isdecimal() and name == step_name(int(suffix))


def has_checkpoint_steps(directory: Path) -> bool:
    return directory.is_dir() and any(_step_path(item) and (item.is_dir() or item.is_symlink())
                                      for item in directory.iterdir())


def inside_checkpoint(path: Path) -> bool:
    """Reserve committed steps and future step names within existing runs."""
    return any(_step_path(item) and ((item / "manifest.json").exists() or (item.parent / "latest.json").exists())
               for item in (path, *path.parents))


def _reserved_export(path: Path) -> bool:
    if inside_checkpoint(path):
        return True
    # Creating a parent directory named manifest.json can also break resume.
    # A committed step can predate publication of the latest pointer.
    for item in (path, *path.parents):
        if item.name.casefold() in _RUN_METADATA and (
                (item.parent / "latest.json").exists() or has_checkpoint_steps(item.parent)):
            return True
    return False


def _checkpoint_storage(directory: Path) -> bool:
    # A linked step or DCP data directory may have an arbitrary physical
    # name. Inspect the first directory a new file or mkdir would modify.
    while not directory.exists() and directory.parent != directory:
        directory = directory.parent
    if (directory / "manifest.json").is_file() and (directory / "data" / ".metadata").is_file():
        return True
    return (directory / ".metadata").is_file() and any(item.suffix == ".distcp" for item in directory.iterdir())


def _protected_files(inputs: Iterable[Path | None], *, replacing: bool) -> Iterable[Path]:
    for source in inputs:
        if source is None:
            continue
        if not source.is_dir():
            yield source
            continue
        # OPD reads the config next to a selected step even when the
        # step itself is a link. DCP resolves the step independently.
        explicit = (source / "manifest.json").is_file()
        run = source.parent if explicit else source
        for name in _RUN_METADATA:
            yield run / name
        step = source if explicit else run / step_name(read_latest_step(run))
        yield step
        yield step / "manifest.json"
        data = step / "data"
        yield data
        # Only links can point outside the protected tree. Inspect the
        # selected generation without opening or hashing its tensor files.
        if replacing and data.is_dir():
            with os.scandir(data) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        yield Path(entry.path)


def weight_export_path(path: Path, inputs: Iterable[Path | None] = ()) -> Path:
    """Check without creating anything. Only the trainer leader writes this path."""
    if not path.name or path.name == "..":
        raise ValueError("--save-weights must name a file")
    # Resolve directory aliases but inspect the actual entry os.replace will
    # replace. Never follow an output link, including a dangling link.
    target = path.parent.resolve() / path.name
    try:
        info = target.lstat()
    except FileNotFoundError:
        info = None
    if info is not None and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise ValueError("--save-weights requires a new file or a regular file without links")
    # A directory link can lead either into a checkpoint or out of its tree.
    if (_reserved_export(target) or (target != path and _reserved_export(path))
            or _checkpoint_storage(target.parent)):
        raise ValueError("--save-weights cannot replace checkpoint metadata or write inside a checkpoint")
    for source in _protected_files(inputs, replacing=info is not None):
        resolved = source.resolve()
        if (target == resolved or resolved in target.parents
                or (info is not None and source.exists() and target.samefile(source))
                or (source.is_dir() and any(p.exists() and p.samefile(source) for p in target.parents))):
            raise ValueError(f"--save-weights conflicts with an input: {source}")
    return target


def check_export_args(parser, path, inputs):
    """Defer filesystem checks to coordinated startup under torchrun."""
    if path is None:
        return
    if not isinstance(path, Path) or any(item is not None and not isinstance(item, Path) for item in inputs):
        parser.error("--save-weights and its input paths must be strings")
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        try:
            weight_export_path(path, inputs)
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
