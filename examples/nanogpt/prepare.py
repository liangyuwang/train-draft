"""Prepare local UTF-8 text for the nanoGPT character-level example.

Navigation: prepare_text writes uint16 splits and JSON vocabulary metadata;
main provides the CLI. No download, tokenizer library, or executable pickle
metadata is required. The entire text vocabulary is shared by both splits.
"""
from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any


def prepare_text(input_path: str | Path, output_dir: str | Path, *,
                 val_fraction: float = 0.1, overwrite: bool = False) -> dict[str, Any]:
    """Split text in source order and encode characters as IDs below 65536."""
    if isinstance(val_fraction, bool) or not isinstance(val_fraction, (int, float)) or not math.isfinite(val_fraction) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be finite and strictly between zero and one")
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a bool")
    source, destination = Path(input_path), Path(output_dir)
    names = ("train.bin", "val.bin", "meta.json")
    if any((destination / name).exists() for name in names) and not overwrite:
        raise FileExistsError("Prepared data already exists; use --overwrite to replace it")
    text = source.read_text(encoding="utf-8")
    boundary = int(len(text) * (1 - val_fraction))
    if min(boundary, len(text) - boundary) < 2:
        raise ValueError("Each split needs at least two characters; use more text or adjust val_fraction")
    chars = sorted(set(text))
    if len(chars) > 65536:
        raise ValueError("Character vocabulary exceeds uint16 capacity (65536 entries)")
    vocabulary = {char: index for index, char in enumerate(chars)}
    metadata = {
        "format_version": 1,
        "tokenizer": "character",
        "dtype": "uint16",
        "byte_order": "little",
        "vocab_size": len(chars),
        "chars": chars,
        "train_tokens": boundary,
        "val_tokens": len(text) - boundary,
    }
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=destination) as temporary:
        staging = Path(temporary)
        for split, content in (("train", text[:boundary]), ("val", text[boundary:])):
            values = array("H", (vocabulary[char] for char in content))
            if values.itemsize != 2:
                raise RuntimeError("This token format requires two-byte unsigned shorts")
            if sys.byteorder != "little":
                values.byteswap()
            with (staging / f"{split}.bin").open("wb") as handle:
                values.tofile(handle)
        (staging / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in names:
            (staging / name).replace(destination / name)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local UTF-8 text file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for train.bin, val.bin and meta.json")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        metadata = prepare_text(args.input, args.output_dir, val_fraction=args.val_fraction, overwrite=args.overwrite)
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    print(f"vocab_size={metadata['vocab_size']} train_tokens={metadata['train_tokens']} "
          f"val_tokens={metadata['val_tokens']} output={args.output_dir}")


if __name__ == "__main__":
    main()
