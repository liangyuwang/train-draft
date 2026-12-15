"""Accuracy uses complete logical tensors, timing compares implementations at one precision."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import (
    BenchmarkRegistry, PreparedModuleBenchmark, get_benchmark, list_benchmarks, project_reference, register_benchmarks, run_benchmark,
)
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry


class ReferenceDeclarationTests(unittest.TestCase):
    def test_reference_precision_defaults_and_invalid_overrides_are_lazy(self):
        registry = BenchmarkRegistry()
        entries = register_benchmarks(registry, gpt)
        for item in entries:
            if isinstance(item, PreparedModuleBenchmark):
                case = item.case()
                self.assertIsNotNone(case.prepare_reference)
                self.assertEqual(case.timed_reference, item.reference)
                self.assertEqual(case.reference, f"{item.reference}.{case.conditions['reference_dtype']}")
                with self.assertRaises(ValueError):
                    item.case(dtype="float64", reference_dtype="float32")
                continue
            for dtype in ("float16", "bfloat16", "float32", "float64"):
                case = item.case(dtype=dtype)
                low = dtype in ("float16", "bfloat16")
                self.assertEqual(case.conditions["reference_dtype"], "float32" if low else dtype)
                self.assertEqual(case.prepare_reference is not None, low)
                self.assertEqual(case.reference, f"{item.reference}.float32" if low else item.reference)
        spec = get_benchmark(gpt, "norm.rms").default_experiment()
        manifest = {"schema_version": 1, "benchmarks": [dict(spec, candidates=["torch_rms_norm"])]}
        for options in ({"reference_dtype": "float16"}, {"reference_dtype": "float8"},
                        {"reference_dtype": "float32", "dtype": "float64"}, {"performance_baseline": "unknown"},
                        {"performance_baseline": "liger_rms_norm"}, {"performance_baseline": 1},
                        {"logical_operands": "factory"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                registry.resolve(manifest, name=spec["name"], overrides={"parameters": options})

    def test_qualified_reference_label_cannot_hide_a_backend(self):
        info = gpt.get_component_info("attention", "eager")
        with patch.dict(registry._REGISTRY["attention"]):
            gpt.register_component("attention", "eager.float32", operation=info.operation)(lambda config: None)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                get_benchmark(gpt, info.benchmark.workload).case(dtype="float16")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LogicalReferenceTests(unittest.TestCase):
    def test_high_precision_only_reference_does_not_block_low_precision_candidates(self):
        factory, info = registry._REGISTRY["norm"]["rms_norm"]
        contracts = tuple(c for c in info.contracts if c.forward.inputs["activation"] == "float32")
        with patch.dict(registry._REGISTRY["norm"], rms_norm=(factory, replace(info, contracts=contracts))):
            item = get_benchmark(gpt, "norm.rms")
            case = item.case(dtype="float16", performance_baseline="torch_rms_norm")
            report = run_benchmark(case, ["rms_norm", "torch_rms_norm"], warmup=0, repeats=1, verify_timed=True)
            anchor, excluded, measured = report.results
            self.assertEqual([r.status for r in report.results], ["reference", "not_applicable", "passed"])
            self.assertEqual((anchor.seconds, excluded.seconds), ((), ()))
            self.assertTrue(measured.seconds)
            self.assertEqual(measured.checks[0].metrics["reference_dtype"], "torch.float32")
            self.assertEqual(measured.checks[0].metrics["actual_dtype"], "torch.float16")
            self.assertTrue(all(r["median_speedup"] is None for r in report.to_dict()["results"]))

    def test_full_logical_results_match_every_builtin_reference_and_are_independent(self):
        import torch

        rng = torch.get_rng_state()
        from tierweave.benchmarking import ModuleBenchmark

        for item in list_benchmarks(gpt):
            if not isinstance(item, ModuleBenchmark):
                self.assertIsInstance(item.logical, ModuleBenchmark)
                continue
            with self.subTest(workload=item.workload):
                options = dict(item.declaration.defaults)
                shape = tuple(options.pop(key) for key in item.declaration.shape_fields)
                options.pop("dtype")
                options.pop("mode", None)
                setup = item.declaration.inputs(shape, **options)
                shapes = setup["state_shapes"]
                shapes = shapes() if callable(shapes) else shapes
                generator = torch.Generator().manual_seed(321)
                weights = {key: torch.randn(size, generator=generator) * 0.1 for key, size in shapes.items()}
                if "index_dtype" in setup:
                    inputs = torch.randint(setup["index_limit"], shape[:2], generator=generator)
                    options["hidden_size"] = shape[2]
                else:
                    inputs = torch.randn(shape, generator=generator)
                cotangent = torch.randn(setup.get("output_shape", shape), generator=generator)
                before = inputs.clone()
                with torch.inference_mode():
                    values = item.reference_outputs(inputs, weights, output_gradient=cotangent, **options)
                expected = {"output", *(key + "_gradient" for key in weights)}
                if "index_dtype" not in setup:
                    expected.add("input_gradient")
                self.assertEqual(set(values), expected)
                self.assertTrue(all(t.dtype == torch.float32 and not t.requires_grad for t in values.values()))
                self.assertTrue(torch.equal(inputs, before))
                self.assertTrue(all(weight.grad is None and not weight.requires_grad for weight in weights.values()))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_invalid_operands_rejected_before_reference_construction(self):
        import torch

        item = get_benchmark(gpt, "norm.rms")
        x, w = torch.randn(2, 3, 5), torch.ones(5)
        for inputs, state, params in (
            (x, {}, {}), (x, {"weight": w, "extra": w}, {}), (x, {"weight": w[:4]}, {}),
            (x, {"weight": w.long()}, {}), (x, {"weight": w * float("nan")}, {}),
            (x, {"weight": w}, {"output_gradient": x[:, :1]}), (x, {"weight": w}, {"mode": "training"}),
            (x, {"weight": w}, {"dtype": "bfloat16"}), (x, {"weight": w}, {"mode": "decode", "output_gradient": x}),
        ):
            with self.subTest(params=params), patch.object(gpt, "component_builder", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    item.reference_outputs(inputs, state, **params)

    def test_embedding_case_keeps_the_same_positions_across_preparations(self):
        import torch

        item = get_benchmark(gpt, "embedding.learned")
        positions = torch.tensor([0, 1])
        case = item.case(shape=(1, 2, 8), mode="prefill", position_ids=positions)
        with case.prepare(case.reference) as prepared:
            expected, = prepared.snapshot(prepared.run())
        positions.copy_(positions.flip(0))
        with case.prepare("learned") as prepared:
            actual, = prepared.snapshot(prepared.run())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        report = run_benchmark(case, ["learned"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual([result.status for result in report.results], ["reference", "passed"])

    def test_embedding_positions_and_repeated_rows_use_the_global_tables(self):
        import torch
        from tierweave.modeling.gpt.components.embedding.learned import learned_embedding

        item = get_benchmark(gpt, "embedding.learned")
        config = gpt.GPTConfig(vocab_size=7, max_seq_len=12, num_heads=1, hidden_size=4)
        module = learned_embedding(config).double()
        tokens = torch.tensor([[1, 1, 5], [3, 4, 6]], dtype=torch.int32)
        positions = torch.tensor([[2, 4, 5], [7, 4, 9]])
        gradient = torch.randn(2, 3, 4, dtype=torch.float64)
        output = module(tokens, position_ids=positions)
        output.backward(gradient)
        options = dict(vocab_size=7, max_seq_len=12, hidden_size=4, dtype="float64")
        values = item.reference_outputs(tokens, module.state_dict(), output_gradient=gradient,
                                        position_ids=positions, **options)
        expected = project_reference(module, values, tokens=(2, 0))
        torch.testing.assert_close(expected["output"], output[:, (2, 0)])
        self.assertNotIn("input_gradient", expected)
        for key, parameter in module.named_parameters():
            torch.testing.assert_close(expected[key + "_gradient"], parameter.grad)
        decoded = item.reference_outputs(tokens[:, :1], module.state_dict(), mode="decode", position_offset=7, **options)
        torch.testing.assert_close(decoded["output"], module(tokens[:, :1], position_ids=torch.tensor([7])))
        for extra in ({"position_offset": 10}, {"position_ids": positions - 3},
                      {"position_ids": positions.float()}, {"position_ids": positions[:, :1]}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                item.reference_outputs(tokens, module.state_dict(), **options, **extra)
        case = item.case(shape=(2, 3, 4), max_seq_len=12, position_ids=positions, vocab_size=7)
        report = run_benchmark(case, ["learned"], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual(report.results[1].status, "passed")


if __name__ == "__main__":
    unittest.main()
