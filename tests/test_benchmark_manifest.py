"""Data-only workload declarations, registry bindings and pre-execution checks."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.catalog import load_comparisons
from tierweave.benchmarking import parse_manifest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tierweave"
DEPTH = "engine.prefetch_depth"
SWEEP = {
    "name": "prefetch",
    "workload": "training.gpt.adamw_step",
    "parameters": {"batch_size": 2, "microbatches": 3, "hidden_size": 16, "num_layers": 2},
    "fixed": {"offload.weight": True},
    "variable": {DEPTH: [4, 2, 1]},
    "baseline": {DEPTH: 2},
}
NAMED = {
    "name": "norm",
    "workload": "norm.rms",
    "parameters": {"batch_size": 2, "sequence_length": 8, "hidden_size": 16,
                   "dtype": "float32", "mode": "training"},
    "baseline": "rms_norm",
    "candidates": ["torch_rms_norm"],
}


def manifest(*entries):
    return json.dumps({"schema_version": 1, "benchmarks": entries})


class ManifestSchemaTests(unittest.TestCase):
    def test_declarations_keep_order_and_immutable_settings(self):
        sweep, named, registered = parse_manifest(manifest(
            SWEEP, NAMED, dict(NAMED, name="all_norms", candidates="registered")))
        self.assertEqual((sweep.variable, sweep.baseline, sweep.candidates), (DEPTH, 2, (4, 1)))
        self.assertEqual(sweep.parameters, SWEEP["parameters"])
        self.assertEqual(sweep.fixed, SWEEP["fixed"])
        for settings in (sweep.parameters, sweep.fixed):
            with self.assertRaises(TypeError):
                settings["changed"] = True
        self.assertEqual((named.variable, named.baseline, named.candidates),
                         (None, "rms_norm", ("torch_rms_norm",)))
        self.assertIsNone(registered.candidates)

    def test_version_envelope_and_experiments_are_closed(self):
        valid = {"schema_version": 1, "benchmarks": [NAMED]}
        for data in ([], {}, dict(valid, schema_version=True), dict(valid, schema_version=2),
                     dict(valid, benchmarks=[]), dict(valid, benchmarks=NAMED), dict(valid, extra=1)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_manifest(json.dumps(data))
        for item in (None, {}, dict(NAMED, name=""), dict(NAMED, workload="module:factory"),
                     dict(NAMED, factory="some.factory"), dict(NAMED, fixed={}),
                     dict(NAMED, parameters=[]), dict(NAMED, parameters={"bad setting": True}),
                     dict(NAMED, parameters={"nested": {}}), dict(SWEEP, candidates="registered"),
                     {key: value for key, value in SWEEP.items() if key != "baseline"}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_manifest(manifest(item))

    def test_duplicate_names_and_json_keys_at_any_level_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_manifest(manifest(SWEEP, dict(NAMED, name=SWEEP["name"])))
        for field in ('"schema_version": 1', '"name": "prefetch"', '"batch_size": 2',
                      '"offload.weight": true', '"engine.prefetch_depth": [4, 2, 1]',
                      '"engine.prefetch_depth": 2'):
            text = manifest(SWEEP).replace(field, f"{field}, {field}", 1)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Duplicate"):
                parse_manifest(text)

    def test_sweep_requires_one_typed_axis_and_its_own_baseline(self):
        invalid = [
            dict(SWEEP, variable={}), dict(SWEEP, variable=[1, 2]),
            dict(SWEEP, variable={DEPTH: [1, 2], "engine.optimizer_window": [1, 2]}),
            dict(SWEEP, fixed={DEPTH: 2}), dict(SWEEP, fixed={"offload.weight": None}),
            dict(SWEEP, baseline=2), dict(SWEEP, baseline={}), dict(SWEEP, baseline={"other": 2}),
            dict(SWEEP, baseline={DEPTH: 2, "offload.weight": True}),
        ]
        for values in (2, [], [2], [1, 4], [1, 2, 1], [2, True], [2, 4.0], [2, "4"], [2, []]):
            invalid.append(dict(SWEEP, variable={DEPTH: values}))
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_manifest(manifest(item))

    def test_named_implementations_are_distinct_from_the_baseline(self):
        for values in (None, [], "all", ["rms_norm"], ["torch_rms_norm"] * 2, [True], ["a:b"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                parse_manifest(manifest(dict(NAMED, candidates=values)))
        with self.assertRaises(ValueError):
            parse_manifest(manifest(dict(NAMED, baseline={"implementation": "rms_norm"})))


class BenchmarkCatalogTests(unittest.TestCase):
    def load(self, *items, name=None):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.json"
            path.write_text(manifest(*items), encoding="utf-8")
            return load_comparisons(path, name=name)

    def test_discover_and_list_every_shipped_manifest_without_site_packages(self):
        # Start with a clean interpreter so earlier tests cannot mask an eager
        # dependency on torch or external kernels.
        program = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from benchmarks.catalog import load_comparisons
root = Path("tierweave")
listing = {path.parent.relative_to(root).as_posix(): [c.label for c in load_comparisons(path)]
           for path in sorted(root.rglob("benchmark.json"))}
print(json.dumps([listing, "torch" in sys.modules]))
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", program],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        listing, torch_loaded = json.loads(result.stdout)
        self.assertFalse(torch_loaded)
        self.assertEqual(set(listing), {
            "training/engine", "training/state", "inference",
            "modeling/gpt/components/attention", "modeling/gpt/components/norm",
        })
        for labels in listing.values():
            self.assertTrue(labels)
            self.assertEqual(len(labels), len(set(labels)))

    def test_sweep_expands_from_a_fresh_baseline_in_declaration_order(self):
        points = self.load(NAMED, SWEEP, name="prefetch")
        self.assertEqual(len(points), 2)
        for point, value in zip(points, (4, 1)):
            options = point.arguments
            self.assertEqual((point.name, options["workload"], options["width"]), ("prefetch", "gpt", 16))
            fixed = {"offload.weight": True, "offload.grad": False, "precision.grad_storage_dtype": "float32",
                     "engine.optimizer_window": 2, "engine.grad_transfer_window": 2}
            self.assertEqual(options["reference"], {**fixed, DEPTH: 2})
            self.assertEqual(options["candidate"], {**fixed, DEPTH: value})
        self.assertIsNot(points[0].arguments["reference"], points[1].arguments["reference"])
        with self.assertRaisesRegex(ValueError, "Unknown benchmark"):
            self.load(SWEEP, name="unknown")

    def test_registered_components_come_from_the_correct_operation(self):
        from benchmarks.workloads.attention import attention_training_candidates
        from benchmarks.workloads.rms_norm import rms_norm_candidates

        for kind, candidates, baseline in (("norm", rms_norm_candidates, "rms_norm"),
                                           ("attention", attention_training_candidates, "eager")):
            path = PACKAGE / "modeling" / "gpt" / "components" / kind / "benchmark.json"
            point, = load_comparisons(path)
            self.assertEqual(point.candidates, tuple(name for name in candidates() if name != baseline))
        explicit, = self.load(NAMED)
        self.assertEqual(explicit.candidates, ("torch_rms_norm",))
        self.assertEqual(explicit.arguments["shape"], (2, 8, 16))
        for item in (dict(NAMED, candidates=["sdpa"]),
                     dict(NAMED, baseline="torch_rms_norm", candidates=["rms_norm"])):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.load(item)

    def test_non_component_comparisons_require_explicit_candidates(self):
        for directory, candidate in (("inference", "fork"), ("training/state", "bfloat16")):
            path = PACKAGE / directory / "benchmark.json"
            entry, = json.loads(path.read_text(encoding="utf-8"))["benchmarks"]
            point, = self.load(entry)
            self.assertEqual(point.candidates, (candidate,))
            for values in ("registered", ["unknown"]):
                with self.subTest(directory=directory, candidates=values), self.assertRaises(ValueError):
                    self.load(dict(entry, candidates=values))

    def test_validate_all_points_and_definitions_before_filtering(self):
        for item in (
            dict(SWEEP, variable={DEPTH: [2, 4, 0]}),
            dict(SWEEP, variable={"engine.grad_transfer_window": [1, 2]},
                 baseline={"engine.grad_transfer_window": 1}),
            dict(SWEEP, fixed={"unknown.setting": True}),
            dict(SWEEP, fixed={"engine.check_finite": True}),
            dict(SWEEP, fixed={"offload.weight": "true"}),
            dict(SWEEP, fixed={"precision.grad_storage_dtype": "bfloat16"}),
        ):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "prefetch"):
                self.load(NAMED, item, name="norm")

    def test_workload_parameters_and_comparison_style_are_closed(self):
        params = NAMED["parameters"]
        for item in (
            dict(NAMED, parameters=dict(params, extra=1)),
            dict(NAMED, parameters={key: value for key, value in params.items() if key != "dtype"}),
            dict(NAMED, parameters=dict(params, batch_size=True)),
            dict(NAMED, parameters=dict(params, sequence_length=0)),
            dict(NAMED, parameters=dict(params, dtype="unknown")),
            dict(NAMED, parameters=dict(params, mode="decode")),
            dict(SWEEP, parameters=dict(SWEEP["parameters"], hidden_size=7)),
            dict(SWEEP, workload=NAMED["workload"], parameters=params),
            dict(NAMED, workload=SWEEP["workload"], parameters=SWEEP["parameters"]),
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.load(item)

    def test_json_identifiers_never_trigger_imports(self):
        class CheckImports:
            def find_spec(self, fullname, path, target=None):
                if fullname.partition(".")[0] == "unlisted_plugin":
                    raise AssertionError("A declaration requested a Python module")

        with patch.object(sys, "meta_path", [CheckImports(), *sys.meta_path]):
            for item in (dict(NAMED, workload="unlisted_plugin.factory"),
                         dict(NAMED, candidates=["unlisted_plugin.kernel"]),
                         dict(NAMED, baseline="unlisted_plugin.baseline"),
                         dict(NAMED, module="unlisted_plugin")):
                with self.subTest(item=item), self.assertRaises(ValueError):
                    self.load(item)


if __name__ == "__main__":
    unittest.main()
