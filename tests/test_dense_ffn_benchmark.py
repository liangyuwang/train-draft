"""Local dense FFN comparisons keep GELU and SwiGLU independent."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp


class DenseFFNDeclarationTests(unittest.TestCase):
    def test_discovery_separates_operations_and_rejects_invalid_configuration(self):
        gelu = get_benchmark(gpt, "ffn.dense.gelu")
        swiglu = get_benchmark(gpt, "ffn.dense.swiglu")
        self.assertIn("gelu", gelu.candidates)
        self.assertTrue({"swiglu", "liger_swiglu"}.issubset(swiglu.candidates))
        self.assertTrue(set(gelu.candidates).isdisjoint(swiglu.candidates))
        self.assertNotIn("tensor_parallel_gelu", gelu.candidates)
        self.assertNotIn("flashinfer_fp8_swiglu", swiglu.candidates)
        with self.assertRaises(ValueError):
            get_benchmark(gpt, "ffn.dense.unknown")
        for settings in ({"activation": "swiglu"}, {"intermediate_size": 0}, {"intermediate_size": True},
                         {"bias": 1}, {"mode": "decode", "shape": (1, 2, 3)}):
            with self.subTest(settings=settings), self.assertRaises((ValueError, TypeError)):
                gelu.case(**settings)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class DenseFFNBenchmarkTests(unittest.TestCase):
    def test_training_checks_each_projection_and_preserves_rng(self):
        import torch

        rng = torch.get_rng_state()
        for activation in ("gelu", "swiglu"):
            benchmark = get_benchmark(gpt, f"ffn.dense.{activation}")
            for bias in (False, True):
                with self.subTest(activation=activation, bias=bias):
                    case = benchmark.case(shape=(2, 3, 7), intermediate_size=11, bias=bias, seed=3)
                    report = run_benchmark(case, [activation], warmup=1, repeats=2, verify_timed=True)
                    reference, candidate = report.results
                    self.assertEqual((reference.status, candidate.status), ("reference", "passed"))
                    self.assertEqual(report.conditions["intermediate_size"], 11)
                    shapes = {"output": [2, 3, 7], "input_gradient": [2, 3, 7],
                              "up.weight_gradient": [11, 7], "down.weight_gradient": [7, 11]}
                    if activation == "swiglu":
                        shapes["gate.weight_gradient"] = [11, 7]
                    if bias:
                        shapes.update({"up.bias_gradient": [11], "down.bias_gradient": [7]})
                        if activation == "swiglu":
                            shapes["gate.bias_gradient"] = [11]
                    self.assertEqual({c.name: c.metrics["actual_shape"] for c in candidate.checks}, shapes)
                    self.assertEqual({c.name for c in reference.checks if c.name.startswith("formula.")},
                                     {"formula." + name for name in shapes})
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_bfloat16_formula_matches_biased_projections_and_gradients(self):
        for activation in ("gelu", "swiglu"):
            with self.subTest(activation=activation):
                benchmark = get_benchmark(gpt, f"ffn.dense.{activation}")
                case = benchmark.case(shape=(2, 16, 32), intermediate_size=128, dtype="bfloat16",
                                      reference_dtype="bfloat16")
                report = run_benchmark(case, [activation], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([r.status for r in report.results], ["reference", "passed"])

    def test_bfloat16_swiglu_checks_every_gradient_against_the_unrounded_fp32_result(self):
        import torch

        benchmark = get_benchmark(gpt, "ffn.dense.swiglu")
        case = benchmark.case(shape=(2, 16, 32), intermediate_size=128, dtype="bfloat16")
        counts = []

        def compare(expected, actual):
            for left, right in zip(expected, actual, strict=True):
                self.assertEqual((left.dtype, right.dtype), (torch.float32, torch.bfloat16))
                close = torch.isclose(right.double(), left.double(), rtol=0.03, atol=0.03)
                counts.append(int((~close).sum()))
            return case.compare(expected, actual)

        report = run_benchmark(replace(case, compare=compare), ["swiglu"], warmup=0, repeats=1, verify_timed=True)
        reference, candidate = report.results
        self.assertEqual((reference.status, reference.seconds), ("reference", ()))
        self.assertEqual(len(counts), 8)
        self.assertEqual([check.metrics["mismatched"] for check in candidate.checks], counts)
        self.assertEqual(candidate.status, "mismatch" if any(counts) else "passed")
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_forward_only_modes_and_cpu_exclusion(self):
        benchmark = get_benchmark(gpt, "ffn.dense.swiglu")
        for mode, length in (("prefill", 4), ("decode", 1)):
            with self.subTest(mode=mode):
                case = benchmark.case(shape=(2, length, 8), mode=mode, dtype="float64")
                report = run_benchmark(case, ["swiglu", "gelu", "liger_swiglu"], warmup=0, repeats=1,
                                       verify_timed=True)
                self.assertEqual([r.status for r in report.results],
                                 ["reference", "passed", "not_applicable", "not_applicable"])
                self.assertEqual([c.name for c in report.results[1].checks], ["output"])

    def test_unverified_samples_reject_operand_writes_and_weight_replacement(self):
        import torch

        factory, info = registry._REGISTRY["mlp"]["gelu"]

        def build(config):
            module = factory(config)

            def after_forward(layer, args, output):
                if mutation == "input":
                    args[0].zero_()
                elif mutation == "cotangent":
                    output.register_hook(lambda gradient: gradient.zero_())
                elif mutation == "replace":
                    layer.up.weight = torch.nn.Parameter(layer.up.weight.clone())
                else:
                    layer.up.weight.zero_()

            module.register_forward_hook(after_forward)
            return module

        with patch.dict(registry._REGISTRY["mlp"], gelu=(build, info)):
            for mutation in ("input", "cotangent", "weight", "replace"):
                with self.subTest(mutation=mutation):
                    mode = "training" if mutation == "cotangent" else "prefill"
                    case = get_benchmark(gpt, "ffn.dense.gelu").case(shape=(1, 2, 8), mode=mode)
                    result, = run_benchmark(case, ["gelu"], mode="performance", warmup=0, repeats=1).results
                    self.assertEqual(result.status, "mismatch")
                    field = mutation if mutation in ("input", "cotangent") else "up.weight"
                    self.assertIn(f"Modified module operand {field}", result.reason)
                    with case.prepare("gelu") as prepared:
                        sample = prepared.run()
                        with self.assertRaisesRegex(RuntimeError, "Modified module operand"):
                            prepared.snapshot(sample)

    def test_warmup_cannot_change_the_inputs_of_a_timed_call(self):
        factory, info = registry._REGISTRY["mlp"]["gelu"]

        def build(config):
            module = factory(config)

            def overwrite_input(layer, args, output):
                args[0].zero_()

            module.register_forward_hook(overwrite_input)
            return module

        case = get_benchmark(gpt, "ffn.dense.gelu").case(shape=(1, 2, 8), mode="prefill")
        with (patch.dict(registry._REGISTRY["mlp"], gelu=(build, info)),
              patch("tierweave.benchmarking.runner.perf_counter", side_effect=AssertionError("Started timer")),
              self.assertRaisesRegex(RuntimeError, "Modified module operand input")):
            run_benchmark(case, ["gelu"], mode="performance", warmup=1, repeats=2)

    def test_independent_formula_rejects_an_incorrect_functional_baseline(self):
        case = get_benchmark(gpt, "ffn.dense.gelu").case(shape=(1, 3, 8))
        with patch("torch.nn.functional.gelu", side_effect=lambda value: value):
            report = run_benchmark(case, ["gelu"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("formula.output", [c.name for c in report.results[0].checks if not c.passed])

    def test_registered_variant_with_incorrect_gate_gradient_cannot_win(self):
        info = registry.get_component_info("mlp", "swiglu")
        with patch.dict(registry._REGISTRY["mlp"]):
            @registry.register_component("mlp", "test_gate_gradient", operation=info.operation, modes=info.modes,
                                         devices=info.devices, contracts=info.contracts,
                                         parameter_schema=info.parameter_schema,
                                         parameter_layout_kind=info.parameter_layout_kind,
                                         parameter_layout_recipe=info.parameter_layout_recipe)
            def bad_gradient(config):
                module = swiglu_mlp(config)
                module.gate.weight.register_hook(lambda grad: -grad)
                return module

            benchmark = get_benchmark(gpt, "ffn.dense.swiglu")
            self.assertIn("test_gate_gradient", benchmark.candidates)
            case = benchmark.case(shape=(2, 2, 8))
            report = run_benchmark(case, ["test_gate_gradient"], warmup=0, repeats=1, verify_timed=True)
            result = report.results[-1]
            self.assertEqual(result.status, "mismatch")
            self.assertEqual([c.name for c in result.checks if not c.passed], ["gate.weight_gradient"])
            self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])
