"""Data-only workload declarations, registry bindings and pre-execution checks."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.benchmarking.catalog import DEFAULTS, build_registry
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
            return build_registry().resolve(path, name=name)

    def test_discover_and_list_every_shipped_manifest_without_site_packages(self):
        # Start with a clean interpreter so earlier tests cannot mask an eager
        # dependency on torch or external kernels.
        program = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from examples.benchmarking.catalog import DEFAULTS, build_registry
listing = [point.label for point in build_registry().resolve(DEFAULTS)]
print(json.dumps([listing, "torch" in sys.modules]))
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-S", "-c", program],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        listing, torch_loaded = json.loads(result.stdout)
        self.assertFalse(torch_loaded)
        self.assertFalse(list(PACKAGE.rglob("benchmark.json")))
        self.assertEqual(len(listing), len(set(listing)))
        self.assertEqual({label.split()[0] for label in listing}, {
            "nanogpt_training", "shared_prefix", "gradient_storage", "rms_norm_training",
            "causal_attention_training", "weight_prefetch", "gradient_transfer", "optimizer_window",
            "linear_weights", "embedding_training", "lm_head_training", "dense_ffn_gelu", "dense_ffn_swiglu",
            "transformer_block_training", "moe_gelu", "moe_swiglu", "gated_delta_training",
            "adamw_update", "activation_recomputation", "prefill", "decode", "kv_cache",
        })

    def test_sweep_expands_from_a_fresh_baseline_in_declaration_order(self):
        points = self.load(NAMED, SWEEP, name="prefetch")
        self.assertEqual(len(points), 2)
        for point, value in zip(points, (4, 1)):
            left, right = point.settings()
            self.assertEqual(point.definition.parameters, SWEEP["parameters"])
            self.assertEqual(left, {"offload.weight": True, DEPTH: 2})
            self.assertEqual(right, {"offload.weight": True, DEPTH: value})
        self.assertIsNot(points[0].settings()[0], points[1].settings()[0])
        with self.assertRaisesRegex(ValueError, "Unknown benchmark"):
            self.load(SWEEP, name="unknown")

    def test_registered_components_come_from_the_correct_operation(self):
        from examples.benchmarking.workloads.attention import attention_training_candidates
        from examples.benchmarking.workloads.dense_ffn import dense_ffn_candidates
        from examples.benchmarking.workloads.embedding import embedding_candidates
        from examples.benchmarking.workloads.gated_delta import gated_delta_candidates
        from examples.benchmarking.workloads.inference_stages import decode_candidates
        from examples.benchmarking.workloads.lm_head import lm_head_candidates
        from examples.benchmarking.workloads.moe import moe_candidates
        from examples.benchmarking.workloads.rms_norm import rms_norm_candidates

        for name, candidates, baseline in (("rms_norm_training", rms_norm_candidates, "rms_norm"),
                                           ("dense_ffn_gelu", dense_ffn_candidates, "functional"),
                                           ("dense_ffn_swiglu", lambda: dense_ffn_candidates("swiglu"), "functional"),
                                           ("moe_gelu", moe_candidates, "all_experts"),
                                           ("moe_swiglu", lambda: moe_candidates("swiglu"), "all_experts"),
                                           ("gated_delta_training", gated_delta_candidates, "functional"),
                                           ("decode", decode_candidates, "eager"),
                                           ("embedding_training", embedding_candidates, "functional"),
                                           ("lm_head_training", lm_head_candidates, "functional"),
                                           ("transformer_block_training", attention_training_candidates, "eager"),
                                           ("causal_attention_training", attention_training_candidates, "eager")):
            point, = build_registry().resolve(DEFAULTS, name=name)
            self.assertEqual(point.definition.baseline, baseline)
            self.assertEqual(point.definition.candidates, tuple(n for n in candidates() if n != baseline))
        explicit, = self.load(NAMED)
        self.assertEqual(explicit.definition.candidates, ("torch_rms_norm",))
        self.assertEqual(explicit.definition.parameters, NAMED["parameters"])
        for item in (dict(NAMED, candidates=["sdpa"]),
                     dict(NAMED, baseline="torch_rms_norm", candidates=["rms_norm"])):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.load(item)

    def test_local_components_reject_incompatible_experiments_during_discovery(self):
        entries = {e["name"]: e for e in json.loads(DEFAULTS.read_text(encoding="utf-8"))["benchmarks"]}
        for name, parameters, candidate in (
            ("embedding_training", {"index_dtype": "float32"}, "linear"),
            ("lm_head_training", {"vocab_size": False}, "learned"),
            ("dense_ffn_gelu", {"bias": 1}, "swiglu"),
            ("dense_ffn_swiglu", {"mode": "decode"}, "gelu"),
            ("moe_gelu", {"top_k": 5}, "sonicmoe"),
            ("moe_swiglu", {"num_experts": True}, "scattermoe"),
            ("gated_delta_training", {"mode": "decode"}, "sdpa"),
            ("decode", {"steps": 0}, "gated_delta"),
            ("transformer_block_training", {"activation": "moe"}, "swiglu"),
        ):
            entry = entries[name]
            with self.subTest(name=name, parameters=parameters), self.assertRaises(ValueError):
                self.load(dict(entry, parameters={**entry["parameters"], **parameters}))
            with self.subTest(name=name, candidate=candidate), self.assertRaises(ValueError):
                self.load(dict(entry, candidates=[candidate]))

    def test_non_component_comparisons_require_explicit_candidates(self):
        entries = {e["name"]: e for e in json.loads(DEFAULTS.read_text(encoding="utf-8"))["benchmarks"]}
        for name, candidate in (("shared_prefix", "fork"), ("gradient_storage", "bfloat16"),
                                ("nanogpt_training", "sdpa"), ("adamw_update", "tierweave_adamw"),
                                ("prefill", "chunked"), ("kv_cache", "candidate")):
            entry = entries[name]
            point, = self.load(entry)
            self.assertEqual(point.definition.candidates, (candidate,))
            for values in ("registered", ["unknown"]):
                with self.subTest(name=name, candidates=values), self.assertRaises(ValueError):
                    self.load(dict(entry, candidates=values))

    def test_invalid_inference_pairs_and_training_settings_fail_before_filtering(self):
        entries = {e["name"]: e for e in json.loads(DEFAULTS.read_text(encoding="utf-8"))["benchmarks"]}
        for name, override in (("prefill", {"chunk_size": 4, "prompt_length": 4}),
                               ("kv_cache", {"candidate_page_size": 7, "reference_page_size": 7}),
                               ("adamw_update", {"rows": 0})):
            entry = entries[name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.load(NAMED, dict(entry, parameters={**entry["parameters"], **override}), name="norm")
        point, = self.load(entries["activation_recomputation"])
        left, right = point.settings()
        self.assertEqual(left.pop("block.activation_policy"), "retain")
        self.assertEqual(right.pop("block.activation_policy"), "recompute")
        self.assertEqual(left, right)
        with self.assertRaisesRegex(ValueError, "activation_recomputation"):
            self.load(NAMED, dict(entries["activation_recomputation"],
                                  variable={"block.activation_policy": ["retain", "invalid"]}), name="norm")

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
