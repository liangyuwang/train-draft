"""The overhead probe selects the requested checkout and keeps setup out of runs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "benchmark.py"


class PythonOverheadProfileTests(unittest.TestCase):
    def test_help_does_not_import_tensor_runtime(self):
        source = """
import importlib.abc
import runpy
import sys
class RejectTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('help must not import torch')
sys.meta_path.insert(0, RejectTorch())
sys.argv = [sys.argv[1], sys.argv[2], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        for command, option in (("training-optimizer", "--source-root"), ("tp-optimizer", "--layout"),
                                ("decode-graph", "--histories"), ("python-overhead", "--cprofile")):
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, "-B", "-c", source, str(SCRIPT), command],
                                        cwd=ROOT, text=True, capture_output=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(option, result.stdout)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_noop_training_reports_logical_and_submitted_tasks(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "measurement.json"
            result = subprocess.run([
                sys.executable, "-B", str(SCRIPT), "python-overhead", "--case", "training-noop", "--device", "cpu", "--trace",
                "--training-layers", "2", "--training-microbatches", "3", "--warmup", "1",
                "--samples", "1", "--iterations", "1", "--output", str(output),
            ], cwd=ROOT, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads(output.read_text())
        case, = record["cases"]
        self.assertTrue(record["measurement"]["trace"])
        self.assertEqual((case["name"], case["layers"], case["microbatches"]), ("training_noop", 2, 3))
        self.assertEqual(case["first_transformer_block_parameter_tensors"], 7)
        self.assertEqual(case["last_timing_result"]["version"], 2)
        logical, = case["tasks_per_execution"]
        self.assertEqual(sum(case["logical_tasks_by_lane"].values()), logical)
        self.assertLess(sum(case["backend_submissions_by_lane"].values()), logical)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_exported_source_selection_and_measurement_record(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            checkout = base / "source"
            shutil.copytree(ROOT / "tierweave", checkout / "tierweave",
                            ignore=shutil.ignore_patterns("__pycache__"))
            revision = "a" * 40
            (checkout / ".baseline-revision").write_text(revision + "\n")
            output = base / "measurement.json"
            result = subprocess.run([
                sys.executable, "-B", str(SCRIPT), "python-overhead", "--source-root", str(checkout),
                "--case", "chain", "--tasks", "4", "--warmup", "1", "--samples", "2",
                "--chain-iterations", "1", "--output", str(output),
            ], cwd=ROOT, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads(output.read_text())
        self.assertEqual(record["schema"], "tierweave.python_overhead.v1")
        self.assertEqual(record["source"]["path"], str(checkout.resolve()))
        self.assertEqual(record["source"]["revision"], revision)
        self.assertIsNone(record["source"]["dirty"])
        self.assertEqual(len(record["source"]["framework_sha256"]), 64)
        self.assertFalse(record["measurement"]["trace"])
        self.assertFalse(record["measurement"]["runtime_profile"])
        self.assertEqual(len(record["cases"]), 1)
        case = record["cases"][0]
        self.assertEqual(case["name"], "dispatch_chain")
        self.assertEqual(case["tasks_per_execution"], 4)
        self.assertEqual(case["iterations_per_sample"], 1)
        self.assertEqual(case["last_timing_result"], {"checksum": 4})
        for key in ("wall_ms_per_execution", "calling_thread_cpu_ms_per_execution", "process_cpu_ms_per_execution"):
            self.assertEqual(len(case[key]["samples"]), 2)
            self.assertGreaterEqual(case[key]["min"], 0)
            self.assertGreaterEqual(case[key]["p95"], case[key]["median"])
        self.assertNotIn("diagnostic_cprofile", case)


if __name__ == "__main__":
    unittest.main()
