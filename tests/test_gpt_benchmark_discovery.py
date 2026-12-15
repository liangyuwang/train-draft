"""GPT components supply benchmark declarations independently of the example catalog."""
from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest
from unittest.mock import patch

from tierweave.benchmarking import (
    BenchmarkNotApplicable, BenchmarkRegistry, BenchmarkUnavailable, get_benchmark, list_benchmarks,
    register_benchmarks, run_benchmark, run_manifest,
)
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.norm.rms import torch_rms_norm


ROOT = Path(__file__).resolve().parents[1]
SHAPE = {"batch_size": 2, "sequence_length": 4, "hidden_size": 8, "dtype": "float32"}
NORM = {"name": "norm", "workload": "norm.rms", "parameters": dict(SHAPE, mode="training"),
        "baseline": "rms_norm", "candidates": "registered"}
ATTENTION = {"name": "attention", "workload": "attention.causal.training", "parameters": dict(SHAPE, num_heads=2),
             "baseline": "eager", "candidates": "registered"}


class GPTBenchmarkDiscoveryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "manifest.json"

    def write_manifest(self, *entries):
        self.path.write_text(json.dumps({"schema_version": 1, "benchmarks": entries}), encoding="utf-8")

    def run_isolated(self, source):
        program = "import sys\nsys.path.insert(0, sys.argv[1])\n" + textwrap.dedent(source)
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program, str(self.path.parent)],
                                cwd=self.path.parent, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_package_only_discovery_and_case_construction_are_lazy(self):
        shutil.copytree(ROOT / "tierweave", self.path.parent / "tierweave",
                        ignore=shutil.ignore_patterns("__pycache__", "training", "inference"))
        self.write_manifest(NORM, ATTENTION)
        self.run_isolated("""
            from tierweave.modeling.gpt import list_components
            assert list_components()
            assert "tierweave.benchmarking" not in sys.modules
        """)
        self.run_isolated("""
            from tierweave.benchmarking import BenchmarkRegistry, list_benchmarks, register_benchmarks
            assert "tierweave.modeling" not in sys.modules
            from tierweave.modeling import gpt

            benchmarks = {item.workload: item for item in list_benchmarks(gpt)}
            registry = BenchmarkRegistry()
            register_benchmarks(registry, gpt)
            entries = [item.default_experiment() for item in benchmarks.values()]
            points = registry.resolve({"schema_version": 1, "benchmarks": entries})
            for point in points:
                spec = point.definition
                item = benchmarks[spec.workload]
                case = item.case()
                assert case.name == item.operation
                if case.timed_reference is not None:
                    assert case.timed_reference == spec.baseline
                    assert case.reference == spec.baseline + "." + case.conditions["reference_dtype"]
                else:
                    assert case.reference == spec.baseline
                assert spec.candidates == tuple(name for name in item.candidates if name != item.reference)
            norm, attention = registry.resolve("manifest.json")
            for point, candidate in ((norm, "torch_rms_norm"), (attention, "sdpa")):
                spec = point.definition
                item = benchmarks[spec.workload]
                assert item.reference in item.candidates and candidate in item.candidates
            forbidden = {"torch", "tierweave.training", "tierweave.inference", "examples", "scripts"}
            assert not forbidden.intersection(sys.modules)
        """)

    def test_undeclared_and_reference_only_operations_do_not_disrupt_comparisons(self):
        original = gpt.get_component_info("norm", "rms_norm").benchmark
        single = replace(original, name="single_norm", workload="norm.single", reference="single")
        with patch.dict(registry._REGISTRY["norm"]):
            registry.register_component("norm", "first", operation="external_norm.v1")(lambda config: None)
            gpt.register_component("norm", "single", operation="single_norm.v1",
                                   modes=single.modes, benchmark=single)(lambda config: None)
            self.assertNotIn(single.workload, {item.workload for item in list_benchmarks(gpt)})
            self.assertNotIn("first", get_benchmark(gpt, "norm.rms").candidates)
            with self.assertRaises(ValueError):
                get_benchmark(gpt, "external_norm.v1")
            benchmarks = BenchmarkRegistry()
            register_benchmarks(benchmarks, gpt)
            self.write_manifest(NORM)
            point, = benchmarks.resolve(self.path)
            self.assertEqual(point.definition.baseline, "rms_norm")

    def test_discovery_rejects_a_reference_from_another_operation(self):
        original = gpt.get_component_info("norm", "rms_norm").benchmark
        invalid = replace(original, name="other_norm", workload="norm.other")
        with patch.dict(registry._REGISTRY["norm"]), self.assertRaises(ValueError):
            gpt.register_component("norm", "first", operation="other_norm.v1")(lambda config: None)
            gpt.register_component("norm", "other", operation="other_norm.v1",
                                   modes=invalid.modes, benchmark=invalid)(lambda config: None)
            register_benchmarks(BenchmarkRegistry(), gpt)

    def test_functional_references_and_local_candidates_cannot_shadow_registrations(self):
        info = gpt.get_component_info("mlp", "scattermoe")
        for name in (info.benchmark.reference, *info.benchmark.local_candidates):
            with self.subTest(name=name), patch.dict(registry._REGISTRY["mlp"]):
                gpt.register_component("mlp", name, operation=info.operation)(lambda config: None)
                with self.assertRaises(ValueError):
                    list_benchmarks(gpt)

    def test_input_factory_must_match_the_declared_reference_and_local_candidates(self):
        for workload, changes in (("norm.rms", {"functional": lambda: None}),
                                  ("embedding.learned", {"functional": None}),
                                  ("ffn.moe.gelu", {"local_modules": {}}),
                                  ("ffn.moe.gelu", {"local_modules": {"routed": "example.factory"}})):
            with self.subTest(workload=workload, changes=changes):
                item = get_benchmark(gpt, workload)

                def inputs(shape, **options):
                    return dict(item.declaration.inputs(shape, **options), **changes)

                invalid = replace(item, declaration=replace(item.declaration, inputs=inputs))
                with self.assertRaises(ValueError):
                    invalid.case()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_candidate_checks_run_before_operand_allocation_or_construction(self):
        item = get_benchmark(gpt, "embedding.learned")
        for status, error in (("not_applicable", BenchmarkNotApplicable), ("unavailable", BenchmarkUnavailable),
                              ("unexpected", ValueError)):
            def inputs(shape, **options):
                return dict(item.declaration.inputs(shape, **options),
                            check_candidate=lambda name, torch: (status, name))

            with self.subTest(status=status), patch("torch.randint", side_effect=AssertionError):
                case = replace(item, declaration=replace(item.declaration, inputs=inputs)).case()
                with self.assertRaises(error), case.prepare("learned"):
                    self.fail("Unsupported candidate reached execution")

    def test_invalid_declarations_fail_before_binding_or_preparing_modules(self):
        original = gpt.get_component_info("norm", "rms_norm").benchmark
        extra = replace(original, name="extra", workload="norm.extra", reference="extra_ref")
        for change in ({"name": original.name}, {"workload": original.workload},
                       {"local_candidates": ("invalid.name!",)},
                       {"defaults": {"dtype": "float32"}}, {"defaults": dict(extra.defaults, rtol=1)}):
            with self.subTest(change=change), patch.dict(registry._REGISTRY["norm"]):
                declaration = replace(extra, **change)
                gpt.register_component("norm", "extra_ref", operation="extra.v1", modes=extra.modes,
                                       benchmark=declaration)(lambda config: None)
                gpt.register_component("norm", "extra_other", operation="extra.v1")(lambda config: None)
                with patch.object(BenchmarkRegistry, "register") as bind, self.assertRaises(ValueError):
                    register_benchmarks(BenchmarkRegistry(), gpt)
                bind.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_new_operation_runs_from_its_declaration_without_a_catalog_entry(self):
        import torch
        from scripts.benchmark import main

        def inputs(shape, *, columns):
            config = gpt.GPTConfig(vocab_size=columns, hidden_size=shape[-1], num_heads=1)
            return dict(config=config, state_shapes={"weight": (columns, shape[-1])},
                        output_shape=(*shape[:2], columns), parameter_schema="test.projection.v1",
                        formula=lambda x, weights: torch.einsum("bsh,oh->bso", x, weights["weight"]),
                        conditions={"columns": columns}, timing_scope="local test projection")

        spec = gpt.ComponentBenchmark(name="test_projection", workload="test.projection",
                                      reference="test_linear", modes=("training",), inputs=inputs,
                                      defaults=dict(SHAPE, mode="training", columns=5))
        info = gpt.get_component_info("head", "linear")
        options = dict(operation="test_projection.v1", modes=info.modes, devices=("cpu",),
                       contracts=info.contracts, parameter_schema="test.projection.v1")
        with patch.dict(registry._REGISTRY["head"]):
            @gpt.register_component("head", "test_matmul", **options)
            class Matmul(torch.nn.Linear):
                def __init__(self, config):
                    super().__init__(config.hidden_size, config.vocab_size, bias=False)

                def forward(self, hidden):
                    return hidden @ self.weight.T

            @gpt.register_component("head", "test_linear", benchmark=spec, **options)
            def linear(config):
                return torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

            self.assertEqual(gpt.get_component_info("head", "test_matmul").benchmark, spec)
            bench = get_benchmark(gpt, spec.workload)
            self.assertEqual(set(bench.candidates), {"test_matmul", "test_linear"})
            case = bench.case(shape=(1, 3, 8), columns=7)
            ref, candidate = run_benchmark(case, bench.candidates, warmup=0, repeats=1, verify_timed=True).results
            self.assertEqual((ref.candidate, ref.status), ("test_linear", "reference"))
            self.assertEqual((candidate.candidate, candidate.status), ("test_matmul", "passed"))
            output = next(check for check in candidate.checks if check.name == "output")
            self.assertEqual(output.metrics["actual_shape"], [1, 3, 7])

            with patch("scripts.benchmark.source_metadata", return_value={}), redirect_stdout(io.StringIO()) as stream:
                status = main(["run", "--builtin", "--name", spec.name, "--warmup", "0", "--repeats", "1"])
            self.assertEqual(status, 0)
            report, = json.loads(stream.getvalue())["reports"]
            self.assertEqual(report["conditions"]["workload_id"], spec.workload)
            self.assertEqual(report["conditions"]["columns"], 5)
            self.assertEqual([r["status"] for r in report["results"]], ["reference", "passed"])

    def test_case_options_cannot_override_the_reference_or_extend_the_supported_modes(self):
        attention = get_benchmark(gpt, "attention.causal.training")
        for options in ({"reference": "sdpa"}, {"mode": "prefill"}, {"mode": "decode"}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                attention.case(shape=(2, 1, 8), num_heads=2, **options)

    def test_manifest_cannot_replace_reference_or_change_the_declared_parameters(self):
        benchmarks = BenchmarkRegistry()
        register_benchmarks(benchmarks, gpt)
        for entry in (dict(NORM, baseline="torch_rms_norm"), dict(ATTENTION, baseline="sdpa"),
                      dict(NORM, parameters=SHAPE),
                      dict(NORM, parameters=dict(SHAPE, mode="other")),
                      dict(NORM, parameters=dict(SHAPE, mode="decode")),
                      dict(NORM, parameters=dict(NORM["parameters"], rtol=1)),
                      dict(NORM, parameters=dict(NORM["parameters"], inputs="unregistered.factory")),
                      dict(NORM, parameters=dict(NORM["parameters"], formula="unregistered.formula")),
                      dict(ATTENTION, parameters=dict(ATTENTION["parameters"], mode="decode")),
                      dict(ATTENTION, parameters=dict(SHAPE, num_heads=3))):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.write_manifest(entry)
                benchmarks.resolve(self.path)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_external_backend_joins_registered_manifest_by_operation(self):
        info = registry.get_component_info("norm", "torch_rms_norm")
        self.assertNotIn("external_norm", get_benchmark(gpt, "norm.rms").candidates)
        with patch.dict(registry._REGISTRY["norm"]):
            @registry.register_component("norm", "external_norm", operation=info.operation, modes=info.modes,
                                         devices=info.devices, contracts=info.contracts,
                                         parameter_schema=info.parameter_schema,
                                         parameter_layout_kind=info.parameter_layout_kind,
                                         parameter_layout_recipe=info.parameter_layout_recipe)
            def external_norm(config):
                return torch_rms_norm(config)

            self.assertIn("external_norm", get_benchmark(gpt, "norm.rms").candidates)
            benchmarks = BenchmarkRegistry()
            register_benchmarks(benchmarks, gpt)
            self.write_manifest(NORM)
            report, = run_manifest(self.path, registry=benchmarks, warmup=0, repeats=1, verify_timed=True).reports
            self.assertEqual((report.results[0].candidate, report.results[0].status), ("rms_norm", "reference"))
            result = next(item for item in report.results if item.candidate == "external_norm")
            self.assertEqual(result.status, "passed")
            self.assertEqual({check.name for check in result.checks}, {"output", "input_gradient", "weight_gradient"})
        self.assertNotIn("external_norm", get_benchmark(gpt, "norm.rms").candidates)


if __name__ == "__main__":
    unittest.main()
