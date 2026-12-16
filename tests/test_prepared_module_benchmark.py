"""Operation-owned comparisons use the same trial contract with or without a group."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkRegistry, list_benchmarks, register_benchmarks, run_benchmark, run_manifest
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry


def _inputs(*, logical, resources, width):
    if logical.workload != "norm.rms" or width < 1:
        raise ValueError("Expected a positive normalization width")

    def prepare(name, group, target, rank, size, precision, seed):
        import torch

        def run():
            return {"output": torch.ones(width, device=target, dtype=getattr(torch, precision or "float32"))}

        if precision is None and resources is None:
            return "Missing owner resource"
        return gpt.ComponentTrial(run, formula=run, close=lambda: resources.append(name) if resources else None)

    return dict(prepare=prepare, timing_scope="complete a trial")


SPEC = gpt.ComponentComparison("prepared", "norm.prepared", "functional", "norm.rms", {"width": 2}, _inputs)


class PreparedModuleTests(unittest.TestCase):
    def setUp(self):
        mapping = patch.dict(registry._REGISTRY["norm"])
        mapping.start()
        self.addCleanup(mapping.stop)

    def test_comparison_round_trip_preserves_owner_and_validation(self):
        cases = {item.workload: item for item in list_benchmarks(gpt)}
        for name, invalid in (
            ("attention.parallel", {"mode": "decode"}),
            ("attention.causal.low_precision", {"mode": "decode"}),
            ("ffn.moe.swiglu.low_precision", {"bias": True}),
        ):
            item = cases[name]
            with self.subTest(workload=name):
                spec = pickle.loads(pickle.dumps(item.declaration))
                self.assertIs(spec.inputs, item.declaration.inputs)
                settings = dict(spec.defaults, logical=item.logical, resources=None)
                self.assertIn("prepare", spec.inputs(**settings))
                with self.assertRaises(ValueError):
                    spec.inputs(**{**settings, **invalid})

    def test_ordinary_imports_keep_measurement_implementations_dormant(self):
        source = """
import sys
from tierweave import communication, inference
from tierweave.training import optimizers
from tierweave.modeling import gpt
assert gpt.get_component_info('attention', 'eager').comparisons
for name in (
    'benchmarking', 'communication.group_inputs', 'training.optimizers.comparisons',
    'inference.state.attention', 'modeling.gpt.components.low_precision',
    'modeling.gpt.components.parallel_inputs', 'modeling.gpt.components.attention.inference',
):
    assert 'tierweave.' + name not in sys.modules, name
assert 'torch' not in sys.modules
assert communication.list_group_benchmarks()
assert optimizers.list_tensor_benchmarks()
"""
        subprocess.run([sys.executable, "-BS", "-c", source], cwd=Path(__file__).resolve().parents[1],
                       check=True, timeout=20)

    def test_registration_returns_the_original_factory(self):
        factory = lambda config: config
        registered = gpt.register_component("norm", "untouched", comparisons=(SPEC,))(factory)
        self.assertIs(registered, factory)

    def test_sole_local_reference_still_supports_a_prepared_comparison(self):
        entries = registry._REGISTRY["norm"]
        reference = entries["rms_norm"]
        entries.clear()
        entries["rms_norm"] = reference
        gpt.register_component("norm", "prepared_only", comparisons=(SPEC,))(self.fail)
        with patch.dict(sys.modules, {"torch": None}):
            items = {item.workload: item for item in list_benchmarks(gpt)}
            self.assertNotIn(SPEC.logical, items)
            self.assertEqual(items[SPEC.workload].logical.reference, "rms_norm")
            self.assertEqual(items[SPEC.workload].candidates, ("prepared_only",))
            items[SPEC.workload].case()

    def test_exemptions_are_data_and_cannot_also_select_an_implementation(self):
        info = gpt.get_component_info("attention", "auto")
        self.assertEqual(info.benchmark_status, "covered")
        self.assertEqual(info.to_dict()["benchmark_exemption"]["covered_by"], ["sdpa", "flashinfer"])
        for name in info.benchmark_exemption.covered_by:
            self.assertTrue(gpt.get_component_info("attention", name))
        with self.assertRaises(ValueError):
            replace(info, comparisons=(SPEC,))
        with self.assertRaises(ValueError):
            gpt.BenchmarkExemption(" ")
        gpt.register_component("norm", "alias", benchmark_exemption=gpt.BenchmarkExemption("alias"))(self.fail)
        gpt.register_component("norm", "missing")(self.fail)
        self.assertEqual(gpt.get_component_info("norm", "alias").benchmark_status, "exempt")
        self.assertEqual(gpt.get_component_info("norm", "missing").benchmark_status, "missing")

    def test_selection_is_explicit_and_metadata_only(self):
        group = replace(SPEC, name="distributed", workload="norm.distributed", backends=("gloo",))
        gpt.register_component("norm", "first", comparisons=(SPEC, group))(self.fail)
        gpt.register_component("norm", "second", comparisons=(group,))(self.fail)
        bindings = BenchmarkRegistry()
        with patch.dict(sys.modules, {"torch": None}):
            items = {item.workload: item for item in register_benchmarks(bindings, gpt)}
            self.assertIn(group.workload, bindings.distributed_workloads)
            self.assertNotIn(SPEC.workload, bindings.distributed_workloads)
            self.assertEqual(items[group.workload].candidates, ("first", "second"))
            self.assertEqual(items[SPEC.workload].candidates, ("first",))
            self.assertNotIn("inputs", json.dumps(SPEC.to_dict()))
            with self.assertRaises(ValueError):
                items[SPEC.workload].case(process_group=object())
            with self.assertRaises(ValueError):
                items[group.workload].case(width=True)
            for key in (SPEC.workload, group.workload):
                case = items[key].case()
                result = run_benchmark(case, ["first"])
                self.assertEqual([r.status for r in result.results], ["unavailable", "not_run"])
        conflict = replace(SPEC, defaults={"width": 1})
        gpt.register_component("norm", "other", comparisons=(conflict,))(self.fail)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list_benchmarks(gpt)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_borrowed_resources_are_never_manifest_parameters(self):
        gpt.register_component("norm", "first", comparisons=(SPEC,))(self.fail)
        bindings, closed = BenchmarkRegistry(), ["owner"]
        items = register_benchmarks(bindings, gpt, resources={SPEC.workload: closed})
        item = next(item for item in items if item.workload == SPEC.workload)
        self.assertEqual(item.reference_outputs()["output"].tolist(), [1., 1.])
        manifest = {"schema_version": 1, "benchmarks": [item.default_experiment()]}
        result = run_manifest(manifest, registry=bindings, repeats=1, warmup=0, verify_timed=True)
        self.assertTrue(result.passed)
        self.assertEqual(closed, ["owner", "reference", "reference", "functional", "first"])
        manifest["benchmarks"][0]["parameters"]["resources"] = "external"
        with self.assertRaises(ValueError):
            bindings.resolve(manifest)
