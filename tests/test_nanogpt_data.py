"""nanoGPT data preparation, exact target shift, reproducible sampling and launch."""
from __future__ import annotations

from array import array
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from examples.nanogpt.training.data import SyntheticTokens, TokenDataset
from examples.nanogpt.training.prepare import prepare_text


def write_tokens(path, values):
    data = array("H", values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


class NanoGPTPreparationTests(unittest.TestCase):
    def test_character_preparation_roundtrips_both_ordered_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text = "aβ你🙂\n" * 20
            source = root / "source.txt"
            source.write_text(text, encoding="utf-8")
            metadata = prepare_text(source, root / "data", val_fraction=.2)
            self.assertEqual(metadata["chars"], sorted(set(text)))
            self.assertEqual(metadata["vocab_size"], 5)
            self.assertEqual(json.loads((root / "data/meta.json").read_text()), metadata)
            decoded = []
            for split, expected_count in (("train", 80), ("val", 20)):
                tokens = array("H")
                tokens.frombytes((root / f"data/{split}.bin").read_bytes())
                if sys.byteorder != "little":
                    tokens.byteswap()
                self.assertEqual(len(tokens), expected_count)
                decoded.append("".join(metadata["chars"][token] for token in tokens))
            self.assertEqual("".join(decoded), text)
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                prepare_text(source, root / "data")
            self.assertEqual(prepare_text(source, root / "data", val_fraction=.2, overwrite=True), metadata)

    def test_preparation_rejects_invalid_fraction_short_text_and_oversized_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.txt"
            source.write_text("abcdef")
            for fraction in (0, 1, -.1, float("nan"), float("inf"), True):
                with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "val_fraction"):
                    prepare_text(source, root / "data", val_fraction=fraction)
            with self.assertRaisesRegex(ValueError, "at least two"):
                prepare_text(source, root / "data")
            source.write_text("".join(chr(index) for index in range(0x10000, 0x20001)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "uint16 capacity"):
                prepare_text(source, root / "data", val_fraction=.2)
            self.assertFalse((root / "data").exists())

    def test_raw_bins_validate_vocabulary_sizes_partial_tokens_and_all_ids_at_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                write_tokens(root / f"{split}.bin", range(20))
            with self.assertRaisesRegex(ValueError, "Provide vocab_size"):
                TokenDataset(root, 4)
            for size in (0, 65537, True):
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, "vocab_size"):
                    TokenDataset(root, 4, size)
            with TokenDataset(root, 4, 20) as dataset:
                self.assertEqual(dataset.vocab_size, 20)
                self.assertEqual(dataset.token_counts, {"train": 20, "val": 20})
            # A bad token at the far end must fail before any random sampling.
            write_tokens(root / "val.bin", [*range(19), 65535])
            with self.assertRaisesRegex(ValueError, "outside vocab_size"):
                TokenDataset(root, 4, 20)
            (root / "train.bin").write_bytes(b"\x00")
            with self.assertRaisesRegex(ValueError, "incomplete uint16"):
                TokenDataset(root, 4, 20)
            (root / "train.bin").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "block_size"):
                TokenDataset(root, 4, 20)

    def test_metadata_mismatch_and_data_identity_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                write_tokens(root / f"{split}.bin", range(16))
            metadata = root / "meta.json"
            metadata.write_text(json.dumps({"vocab_size": 16, "dtype": "uint16"}))
            with self.assertRaisesRegex(ValueError, "differs"):
                TokenDataset(root, 4, 17)
            with TokenDataset(root, 4) as first:
                signature = first.signature
            with TokenDataset(root, 4) as same:
                self.assertEqual(signature, same.signature)
            write_tokens(root / "val.bin", [1, *range(1, 16)])
            with TokenDataset(root, 4) as changed:
                self.assertNotEqual(signature, changed.signature)
            metadata.write_text(json.dumps({"vocab_size": 16, "dtype": "uint32"}))
            with self.assertRaisesRegex(ValueError, "uint16"):
                TokenDataset(root, 4)
            metadata.write_text("[]")
            with self.assertRaisesRegex(ValueError, "object"):
                TokenDataset(root, 4)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for token batching")
class NanoGPTBatchTests(unittest.TestCase):
    def test_samples_shift_once_and_generator_state_replays(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                write_tokens(root / f"{split}.bin", range(64))
            with TokenDataset(root, 8, 64) as dataset:
                generator = torch.Generator().manual_seed(23)
                before = generator.get_state()
                first = dataset.batch("train", 4, generator)
                generator.set_state(before)
                repeated = dataset.batch("train", 4, generator)
                for actual, expected in zip(first, repeated):
                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(actual.dtype, torch.int64)
                    self.assertEqual(actual.device.type, "cpu")
                    self.assertEqual(actual.shape, (4, 8))
                    self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(first[1], first[0] + 1)
                with self.assertRaisesRegex(ValueError, "split"):
                    dataset.batch("test", 4, generator)
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    dataset.batch("train", 0, generator)
            dataset.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                dataset.batch("train", 4, generator)

    def test_synthetic_tokens_follow_next_token_rule_without_files(self):
        import torch

        dataset = SyntheticTokens(17, 8)
        generator = torch.Generator().manual_seed(23)
        inputs, targets = dataset.batch("train", 4, generator)
        torch.testing.assert_close(targets, (inputs + 1) % 17)
        self.assertEqual(dataset.signature, ("synthetic", 17, 8))
        self.assertEqual(inputs.shape, (4, 8))
        dataset.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            dataset.batch("train", 4, generator)


@unittest.skipUnless(shutil.which("bash"), "Bash is required for the launch script")
class NanoGPTLaunchTests(unittest.TestCase):
    def test_single_and_multi_node_launcher_preserve_args_from_other_directory(self):
        repository = Path(__file__).resolve().parents[1]
        script = repository / "examples/nanogpt/training/launch.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            interpreter = root / "fake python"
            interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LAUNCH_CAPTURE"\npwd > "$LAUNCH_CWD"\n')
            interpreter.chmod(0o755)
            environment = dict(os.environ, PYTHON=str(interpreter), LAUNCH_CAPTURE=str(root / "args"),
                               LAUNCH_CWD=str(root / "cwd"), NNODES="1", NPROC_PER_NODE="2", NODE_RANK="0")
            options = ["--config", "some path/config.json", "--device", "cpu", "--steps", "2"]
            subprocess.run(["bash", str(script), *options], cwd=root, env=environment, check=True)
            args = (root / "args").read_text().splitlines()
            self.assertEqual(args, ["-m", "torch.distributed.run", "--nnodes", "1", "--nproc-per-node", "2",
                                    "--standalone", "-m", "examples.nanogpt.training.train", *options])
            self.assertEqual(Path((root / "cwd").read_text().strip()), repository)
            environment.update(NNODES="2", NODE_RANK="1", MASTER_ADDR="example-host", MASTER_PORT="29601")
            subprocess.run(["bash", str(script), *options], cwd=root, env=environment, check=True)
            args = (root / "args").read_text().splitlines()
            self.assertNotIn("--standalone", args)
            self.assertEqual(args[args.index("--node-rank") + 1], "1")
            self.assertEqual(args[args.index("--master-addr") + 1], "example-host")
            self.assertEqual(args[args.index("--master-port") + 1], "29601")

    def test_invalid_launcher_geometry_fails_before_python(self):
        script = Path(__file__).resolve().parents[1] / "examples/nanogpt/training/launch.sh"
        for values in ({"NNODES": "0"}, {"NPROC_PER_NODE": "0"}, {"NODE_RANK": "2"}, {"NODE_RANK": "08"}):
            environment = dict(os.environ, PYTHON="/does/not/exist", NNODES="1", NPROC_PER_NODE="1", NODE_RANK="0")
            environment.update(values)
            with self.subTest(values=values):
                result = subprocess.run(["bash", str(script)], env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)


if __name__ == "__main__":
    unittest.main()
