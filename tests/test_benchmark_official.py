"""Checks for the fixed evaluator and the source boundary with the target."""
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks.official import ROOT, stage_sources
from scripts.benchmark import arguments


class OfficialBenchmarkTests(unittest.TestCase):
    def test_only_target_implementation_affects_its_fingerprint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "candidate"
            with self.assertRaisesRegex(ValueError, "TierWeave checkout"):
                stage_sources(target, root / "invalid")
            code = target / "tierweave/__init__.py"
            code.parent.mkdir(parents=True)
            code.write_text("version = 1")
            first = stage_sources(target, root / "first")
            runner = "tierweave/benchmarking/runner.py"
            declaration = "tierweave/training/engine/benchmark.json"
            paths = (runner, declaration, "benchmarks/catalog.py", "tierweave/inference/benchmark.py",
                     "tierweave/training/engine/_benchmark_config.py")
            for relative in paths:
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("not part of the evaluator")
            second = root / "second"
            self.assertEqual(stage_sources(target, second), first)
            for relative in paths[:3]:
                self.assertEqual((second / relative).read_bytes(), (ROOT / relative).read_bytes())
            for relative in paths[3:]:
                self.assertFalse((second / relative).exists())
            code.write_text("version = 2")
            third = stage_sources(target, root / "third")
            self.assertNotEqual(third["target_sha256"], first["target_sha256"])
            self.assertEqual(third["evaluator_sha256"], first["evaluator_sha256"])

    def test_policy_cannot_be_overridden_by_cli(self):
        for flag in ("--rtol", "--atol", "--seed", "--warmup", "--repeats", "--name", "--manifest"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                arguments(["official", "--target", ".", flag, "1"])
            self.assertEqual(error.exception.code, 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_real_cpu_policy_ignores_target_manifests_and_runner(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            package = target / "tierweave"
            shutil.copytree(ROOT / "tierweave", package, ignore=shutil.ignore_patterns("__pycache__"))
            (package / "benchmarking/runner.py").write_text("raise AssertionError('target runner imported')")
            (package / "training/engine/benchmark.json").write_text("invalid target manifest")
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/benchmark.py"), "official", "--target", str(target)],
                cwd=target, text=True, capture_output=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout[:500])
            body = json.loads(result.stdout)
        self.assertEqual(body["policy"], "official-v1")
        self.assertTrue(body["passed"])
        self.assertEqual(len(body["reports"]), 18)
        self.assertEqual({row["conditions"]["seed"] for row in body["reports"]}, {1729, 2026})
        for row in body["reports"]:
            self.assertTrue(row["conditions"]["verify_timed"])
            self.assertEqual((row["warmup"], row["repeats"]), (2, 5))
            self.assertEqual([entry["status"] for entry in row["results"]], ["reference", "passed"])


if __name__ == "__main__":
    unittest.main()
