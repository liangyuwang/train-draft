"""Local learned embeddings with integer inputs and two floating table gradients."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components import registry
from tierweave.modeling.gpt.components.embedding.learned import learned_embedding


class EmbeddingBenchmarkTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_nested_keyword_operands_cannot_be_modified(self):
        item = get_benchmark(gpt, "embedding.learned")

        def inputs(shape, **options):
            setup = item.declaration.inputs(shape, **options)
            lookup = setup["functional"]

            def functional(torch, tokens, weights, *, context):
                self.assertEqual(tuple(tokens.shape), shape[:2])
                context["positions"][0].add_(1)
                return lookup(torch, tokens, weights)

            def kwargs(torch, target):
                return {"context": {"positions": (torch.arange(shape[1], device=target),)}}

            return dict(setup, functional=functional, prepare_kwargs=kwargs)

        custom = replace(item, declaration=replace(item.declaration, inputs=inputs))
        case = custom.case(shape=(1, 2, 4), mode="prefill")
        result, = run_benchmark(case, ["functional"], mode="performance", warmup=0, repeats=1).results
        self.assertEqual(result.status, "mismatch")
        self.assertIn("Modified module operand kwargs['context']['positions'][0]", result.reason)

    def test_discovery_and_validation_require_no_tensor_runtime(self):
        benchmark = get_benchmark(gpt, "embedding.learned")
        self.assertIn("learned", benchmark.candidates)
        for options in ({"index_dtype": "float32"}, {"vocab_size": 0}, {"vocab_size": True},
                        {"index_dtype": "int32", "vocab_size": 2**31 + 1},
                        {"mode": "decode", "shape": (1, 2, 8)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                benchmark.case(**options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_repeated_tokens_accumulate_into_both_tables_without_input_gradients(self):
        import torch

        benchmark = get_benchmark(gpt, "embedding.learned")
        rng = torch.get_rng_state()
        for index_dtype, itemsize in (("int32", 4), ("int64", 8)):
            with self.subTest(index_dtype=index_dtype):
                case = benchmark.case(shape=(3, 4, 7), vocab_size=1, index_dtype=index_dtype, seed=31)
                report = run_benchmark(case, ["learned"], warmup=1, repeats=2, verify_timed=True)
                baseline, candidate = report.results
                self.assertEqual((baseline.status, candidate.status), ("reference", "passed"))
                self.assertEqual(candidate.metadata["contract"]["name"], f"{index_dtype}-float32")
                self.assertEqual(candidate.metadata["tensor_bytes"]["input"], 3 * 4 * itemsize)
                self.assertEqual({c.name: c.metrics["actual_shape"] for c in candidate.checks},
                                 {"output": [3, 4, 7], "token.weight_gradient": [1, 7],
                                  "position.weight_gradient": [4, 7]})
                with case.prepare("learned") as prepared:
                    _, token_gradient, position_gradient = prepared.run()
                    torch.testing.assert_close(token_gradient[0], position_gradient.sum(0))
        torch.testing.assert_close(torch.get_rng_state(), rng)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_forward_only_uses_integer_tokens_and_floating_outputs(self):
        benchmark = get_benchmark(gpt, "embedding.learned")
        for mode, query in (("prefill", 3), ("decode", 1)):
            with self.subTest(mode=mode):
                case = benchmark.case(shape=(2, query, 7), vocab_size=11, mode=mode, dtype="float64")
                report = run_benchmark(case, ["learned"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual([r.status for r in report.results], ["reference", "passed"])
                output, = report.results[1].checks
                self.assertEqual(output.metrics["actual_shape"], [2, query, 7])
                self.assertEqual(output.metrics["actual_dtype"], "torch.float64")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_registered_candidate_with_wrong_position_gradient_cannot_win(self):
        info = registry.get_component_info("embedding", "learned")
        with patch.dict(registry._REGISTRY["embedding"]):
            @registry.register_component(
                "embedding", "test_bad_positions", operation=info.operation, modes=info.modes,
                devices=info.devices, contracts=info.contracts, parameter_schema=info.parameter_schema,
                parameter_layout_kind=info.parameter_layout_kind, parameter_layout_recipe=info.parameter_layout_recipe,
            )
            def faulty(config):
                module = learned_embedding(config)
                module.position.weight.register_hook(lambda gradient: -gradient)
                return module

            benchmark = get_benchmark(gpt, "embedding.learned")
            self.assertIn("test_bad_positions", benchmark.candidates)
            report = run_benchmark(benchmark.case(shape=(2, 3, 7)), ["test_bad_positions"],
                                   warmup=0, repeats=1, verify_timed=True)
            result = report.results[1]
            self.assertEqual(result.status, "mismatch")
            self.assertEqual([c.name for c in result.checks if not c.passed], ["position.weight_gradient"])
            self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])
