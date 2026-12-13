"""Token sources for nanoGPT training without a tokenizer dependency.

Navigation: TokenDataset maps prepared uint16 train/validation files;
SyntheticTokens supplies a small repeatable corpus for smoke runs. Both expose
batch(split, batch_size, generator), returning CPU next-token input/target pairs.
The caller owns RNG state, including checkpoint and evaluation streams.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import mmap
from pathlib import Path
import sys
from typing import Any


def _positive_integer(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _vocabulary_size(value: Any) -> int:
    if type(value) is not int or not 1 <= value <= 65536:
        raise ValueError("vocab_size must be an integer in [1, 65536] for uint16 tokens")
    return value


def _decode_tokens(value: bytes) -> array:
    tokens = array("H")
    if tokens.itemsize != 2:
        raise RuntimeError("This token format requires two-byte unsigned shorts")
    tokens.frombytes(value)
    if sys.byteorder != "little":
        tokens.byteswap()
    return tokens


def _check_batch(split: str, batch_size: int) -> None:
    if split not in {"train", "val"}:
        raise ValueError("split must be train or val")
    _positive_integer(batch_size, "batch_size")


class TokenDataset:
    """Read little-endian uint16 token files and validate their IDs once.

    ``meta.json`` supplies vocabulary size for the character preparation tool.
    Existing nanoGPT ``train.bin``/``val.bin`` files may instead use an explicit
    vocabulary size, such as 50257 for GPT-2 tokens. No pickle metadata is read.
    Every token must be below ``vocab_size`` and each split must contain at least
    ``block_size + 1`` tokens. Files are mapped read-only, never copied wholesale.
    """

    def __init__(self, data_dir: str | Path, block_size: int, vocab_size: int | None = None):
        self.block_size = _positive_integer(block_size, "block_size")
        self.data_dir = Path(data_dir)
        self._files: dict[str, Any] = {}
        self._maps: dict[str, mmap.mmap] = {}
        self.token_counts: dict[str, int] = {}
        self._closed = False
        metadata_path = self.data_dir / "meta.json"
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        if not isinstance(self.metadata, dict):
            raise ValueError("meta.json must contain an object")
        if self.metadata.get("dtype", "uint16") != "uint16" or self.metadata.get("byte_order", "little") != "little":
            raise ValueError("TokenDataset requires little-endian uint16 data")
        declared_size = self.metadata.get("vocab_size")
        if declared_size is not None:
            _vocabulary_size(declared_size)
        if vocab_size is None:
            if declared_size is None:
                raise ValueError("Provide vocab_size when meta.json does not declare it")
            vocab_size = declared_size
        self.vocab_size = _vocabulary_size(vocab_size)
        if declared_size is not None and self.vocab_size != declared_size:
            raise ValueError("Explicit vocab_size differs from meta.json")
        fingerprints = []
        try:
            for split in ("train", "val"):
                path = self.data_dir / f"{split}.bin"
                handle = path.open("rb")
                self._files[split] = handle
                size = path.stat().st_size
                if size % 2:
                    raise ValueError(f"{split}.bin has an incomplete uint16 token")
                count = size // 2
                if count <= self.block_size:
                    raise ValueError(f"{split}.bin needs at least block_size + 1 tokens ({self.block_size + 1})")
                mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                self._maps[split] = mapped
                self.token_counts[split] = count
                # Bounded setup scan; batch sampling does not rescan the corpus.
                digest = hashlib.sha256()
                for offset in range(0, size, 1 << 20):
                    payload = mapped[offset:offset + (1 << 20)]
                    digest.update(payload)
                    if max(_decode_tokens(payload)) >= self.vocab_size:
                        raise ValueError(f"{split}.bin contains a token outside vocab_size={self.vocab_size}")
                fingerprints.append((split, count, digest.hexdigest()))
        except BaseException:
            self.close()
            raise
        characters = json.dumps(self.metadata.get("chars"), ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.signature = ("uint16-le-v1", self.vocab_size, self.block_size,
                          hashlib.sha256(characters).hexdigest(), tuple(fingerprints))

    def batch(self, split: str, batch_size: int, generator: Any) -> tuple[Any, Any]:
        """Sample windows with replacement; shift targets exactly once."""
        import torch

        _check_batch(split, batch_size)
        if self._closed:
            raise RuntimeError("TokenDataset is closed")
        starts = torch.randint(self.token_counts[split] - self.block_size, (batch_size,), generator=generator)
        mapped = self._maps[split]
        windows = []
        for start in starts.tolist():
            values = _decode_tokens(mapped[2 * start:2 * (start + self.block_size + 1)])
            windows.append(torch.frombuffer(values, dtype=torch.uint16).to(dtype=torch.int64))
        tokens = torch.stack(windows)
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    def close(self) -> None:
        for mapped in self._maps.values():
            mapped.close()
        for handle in self._files.values():
            handle.close()
        self._maps.clear()
        self._files.clear()
        self._closed = True

    def __enter__(self) -> TokenDataset:
        if self._closed:
            raise RuntimeError("TokenDataset is closed")
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class SyntheticTokens:
    """Random starting points in a cyclic token sequence; no files or downloads."""

    def __init__(self, vocab_size: int, block_size: int):
        self.vocab_size = _vocabulary_size(vocab_size)
        self.block_size = _positive_integer(block_size, "block_size")
        self.signature = ("synthetic", self.vocab_size, self.block_size)
        self._closed = False

    def batch(self, split: str, batch_size: int, generator: Any) -> tuple[Any, Any]:
        import torch

        _check_batch(split, batch_size)
        if self._closed:
            raise RuntimeError("SyntheticTokens is closed")
        starts = torch.randint(self.vocab_size, (batch_size, 1), generator=generator)
        tokens = (starts + torch.arange(self.block_size + 1)) % self.vocab_size
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    def close(self) -> None:
        self._closed = True


__all__ = ["TokenDataset", "SyntheticTokens"]
