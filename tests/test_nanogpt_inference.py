"""Character tokenization for the nanoGPT inference example."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.nanogpt.inference.generate import load_tokenizer


class TokenizerTests(unittest.TestCase):
    def test_character_metadata_round_trip_and_invalid_tokens(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "meta.json"
            path.write_text(json.dumps({"tokenizer": "character", "vocab_size": 3, "chars": ["a", "b", "你"]}))
            tokenizer = load_tokenizer("character", path)
            self.assertEqual(tokenizer.encode("你aba"), [2, 0, 1, 0])
            self.assertEqual(tokenizer.decode([2, 0, 1, 0]), "你aba")
            self.assertIsNone(tokenizer.eot_token)
            with self.assertRaisesRegex(ValueError, "outside"):
                tokenizer.encode("unknown")
            with self.assertRaisesRegex(ValueError, "outside"):
                tokenizer.decode([-1])
            path.write_text(json.dumps({"tokenizer": "character", "vocab_size": 2, "chars": ["a", "a"]}))
            with self.assertRaisesRegex(ValueError, "unique"):
                load_tokenizer("character", path)


if __name__ == "__main__":
    unittest.main()
