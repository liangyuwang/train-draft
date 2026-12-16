"""Local MoE admission, routing semantics and named gradient evidence."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkNotApplicable, get_benchmark, run_benchmark
from tierweave.modeling import gpt


class MoEDeclarationTests(unittest.TestCase):
    def test_declaration_does_not_expand_per_expert_state(self):
        with patch("tierweave.modeling.gpt.components.ffn.moe.range", create=True,
                   side_effect=AssertionError("expert enumeration during discovery")):
            case = get_benchmark(gpt, "ffn.moe.swiglu").case(num_experts=4096, top_k=2)
        self.assertEqual(case.conditions["num_experts"], 4096)

    def test_only_local_experts_with_the_selected_activation_are_admitted(self):
        gelu = get_benchmark(gpt, "ffn.moe.gelu").candidates
        swiglu = get_benchmark(gpt, "ffn.moe.swiglu").candidates
        self.assertTrue({"routed", "scattermoe"}.issubset(gelu))
        self.assertTrue({"routed", "sonicmoe"}.issubset(swiglu))
        self.assertNotIn("scattermoe", swiglu)
        self.assertNotIn("sonicmoe", gelu)
        self.assertTrue(set(gelu + swiglu).isdisjoint({"expert_parallel", "flash_comm", "deep_ep_deepgemm"}))
        with self.assertRaisesRegex(BenchmarkNotApplicable, "precision contract"):
            with get_benchmark(gpt, "ffn.moe.swiglu").case(device="cuda").prepare("sonicmoe"):
                self.fail("Unsupported dtype reached the device")

    def test_sonicmoe_limits_do_not_apply_to_other_implementations(self):
        declaration = get_benchmark(gpt, "ffn.moe.swiglu").declaration
        for shape in ((1, 1, 7), (2**30, 1, 64)):
            check = declaration.inputs(shape, intermediate_size=128, num_experts=4, top_k=2,
                                       bias=True)["check_candidate"]
            self.assertEqual(check("sonicmoe", None)[0], "not_applicable")
            self.assertIsNone(check("routed", None))

    def test_sonicmoe_checks_the_current_trial_device_after_geometry(self):
        inputs = get_benchmark(gpt, "ffn.moe.swiglu").declaration.inputs
        check = inputs((1, 2, 64), intermediate_size=128, num_experts=4, top_k=2, bias=False)["check_candidate"]
        torch = SimpleNamespace(version=SimpleNamespace(hip="6.0"))
        self.assertEqual(check("sonicmoe", torch)[0], "not_applicable")
        torch.version.hip = None
        torch.cuda = SimpleNamespace(get_device_capability=lambda: (8, 0))
        self.assertEqual(check("sonicmoe", torch)[0], "not_applicable")
        torch.cuda.get_device_capability = lambda: (9, 0)
        self.assertIsNone(check("sonicmoe", torch))

    def test_invalid_routes_and_shapes_are_rejected_before_execution(self):
        for options in ({"num_experts": 0}, {"num_experts": True}, {"num_experts": 2, "top_k": 3},
                        {"top_k": 0}, {"top_k": True}, {"activation": "unknown"}, {"mode": "decode"},
                        {"intermediate_size": -1}, {"bias": 1}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                get_benchmark(gpt, "ffn.moe.gelu").case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class MoEBenchmarkTests(unittest.TestCase):
    def test_registered_factory_receives_requested_routing_dimensions(self):
        from tierweave.modeling.gpt.components import registry

        info = registry.get_component_info("mlp", "scattermoe")
        with patch.dict(registry._REGISTRY["mlp"]):
            @registry.register_component("mlp", "test_moe", operation=info.operation, modes=info.modes,
                                         devices=("cpu",), contracts=info.contracts,
                                         parameter_schema=info.parameter_schema,
                                         parameter_layout_kind=info.parameter_layout_kind,
                                         parameter_layout_recipe=info.parameter_layout_recipe)
            def build(config, *, num_experts, top_k):
                self.assertEqual((config.hidden_size, config.intermediate_size, num_experts, top_k), (7, 11, 5, 3))
                raise BenchmarkNotApplicable("Reached the configured factory")

            benchmark = get_benchmark(gpt, "ffn.moe.gelu")
            self.assertIn("test_moe", benchmark.candidates)
            case = benchmark.case(shape=(2, 3, 7), intermediate_size=11, num_experts=5, top_k=3)
            with self.assertRaisesRegex(BenchmarkNotApplicable, "configured factory"):
                with case.prepare("test_moe"):
                    self.fail("Expected the factory to decline this trial")

    def test_router_and_all_experts_share_inputs_weights_and_cotangents(self):
        import torch

        rng = torch.get_rng_state()
        for activation in ("gelu", "swiglu"):
            for bias, dtype, top_k in ((True, "float32", 2), (False, "bfloat16", 3)):
                with self.subTest(activation=activation, dtype=dtype):
                    benchmark = get_benchmark(gpt, f"ffn.moe.{activation}")
                    case = benchmark.case(shape=(2, 5, 7), intermediate_size=11, num_experts=3,
                                          top_k=top_k, bias=bias, dtype=dtype)
                    report = run_benchmark(case, benchmark.candidates, warmup=1, repeats=2, verify_timed=True)
                    reference, routed, *others = report.results
                    self.assertEqual((reference.status, routed.status), ("reference", "passed"))
                    for item in others:
                        if item.candidate in ("scattermoe", "sonicmoe"):
                            self.assertEqual(item.status, "not_applicable")
                    shapes = {"output": [2, 5, 7], "input_gradient": [2, 5, 7], "router.weight_gradient": [3, 7]}
                    for i in range(3):
                        projections = {"up": [11, 7], "down": [7, 11]}
                        if activation == "swiglu":
                            projections["gate"] = [11, 7]
                        for name, size in projections.items():
                            shapes[f"experts.{i}.{name}.weight_gradient"] = size
                            if bias:
                                shapes[f"experts.{i}.{name}.bias_gradient"] = size[:1]
                    self.assertEqual({c.name: c.metrics["actual_shape"] for c in routed.checks}, shapes)
                    self.assertEqual({c.name for c in reference.checks if c.name.startswith("formula.")},
                                     {f"formula.{key}" for key in shapes})
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_single_route_has_zero_router_and_unused_expert_gradients(self):
        benchmark = get_benchmark(gpt, "ffn.moe.gelu")
        case = benchmark.case(shape=(1, 1, 7), num_experts=5, top_k=1, bias=False)
        with case.prepare("routed") as trial:
            values = trial.run()
            trial.validate_sample(values)
            fields = dict(zip((c.name for c in case.compare(values, values)), values, strict=True))
            self.assertEqual(fields["router.weight_gradient"].count_nonzero().item(), 0)
            for projection in ("up", "down"):
                active = [fields[f"experts.{i}.{projection}.weight_gradient"].count_nonzero().item() for i in range(5)]
                self.assertEqual(sum(bool(count) for count in active), 1)

    def test_forward_modes_and_wrong_family_exclusions(self):
        for mode, length in (("prefill", 3), ("decode", 1)):
            benchmark = get_benchmark(gpt, "ffn.moe.gelu")
            case = benchmark.case(mode=mode, shape=(2, length, 5), num_experts=1, top_k=1)
            report = run_benchmark(case, ["routed", "gelu", "sonicmoe"], warmup=0, repeats=1, verify_timed=True)
            self.assertEqual([r.status for r in report.results],
                             ["reference", "passed", "not_applicable", "not_applicable"])
            self.assertEqual([c.name for c in report.results[1].checks], ["output"])

    def test_matching_output_cannot_hide_an_incorrect_router_gradient(self):
        from torch import nn

        original = nn.Linear.forward

        def broken(module, value):
            logits = original(module, value)
            if module.bias is None:
                module.weight.register_hook(lambda grad: grad * 0)
            return logits

        case = get_benchmark(gpt, "ffn.moe.gelu").case(shape=(2, 3, 8), bias=True)
        with patch.object(nn.Linear, "forward", broken):
            report = run_benchmark(case, ["routed"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual(report.results[1].status, "mismatch")
        self.assertEqual([c.name for c in report.results[1].checks if not c.passed], ["router.weight_gradient"])
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])
