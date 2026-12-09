"""Explicit projection replay preserves the surrounding inference transaction."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch


_PREPARE = "tierweave.runtime.backends.graphs.prepare_cuda_graph"


class _Graph:
    """CPU test double for the native graph boundary, not a CUDA simulation."""

    def __init__(self, call, arguments):
        self.call = call
        self.geometry = tuple((tuple(value.shape), value.dtype, value.stride(), value.requires_grad)
                              for value in arguments)
        self.nbytes = (sum(value.numel() * value.element_size() for value in arguments)
                       + arguments[0].numel() // arguments[0].shape[-1]
                       * arguments[1].shape[0] * arguments[0].element_size())
        self.calls = 0
        self.closed = False
        self.failure = None

    def matches(self, arguments):
        return self.geometry == tuple((tuple(value.shape), value.dtype, value.stride(), value.requires_grad)
                                      for value in arguments)

    def __call__(self, *arguments):
        if self.failure is not None:
            raise self.failure
        self.calls += 1
        return self.call(*arguments).clone()

    def close(self):
        self.closed = True


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceHeadGraphTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        self.torch = torch
        torch.manual_seed(802)
        self.model = build_gpt(GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                       num_layers=1, max_seq_len=16)).eval()
        self.graphs = []

    def prepare(self, call, arguments):
        self.assertTrue(self.torch.is_inference_mode_enabled())
        self.assertTrue(all(not value.requires_grad and not value.count_nonzero() for value in arguments))
        graph = _Graph(call, arguments)
        self.graphs.append(graph)
        return graph

    def engine(self, *, shapes=((1, 1), (1, 2)), model=None):
        from tierweave.inference import InferenceEngine, gpt_adapter

        adapter = gpt_adapter(self.model if model is None else model, head_graph_shapes=shapes)
        with patch(_PREPARE, side_effect=self.prepare):
            engine = InferenceEngine(adapter, num_pages=12, page_size=2)
        self.addCleanup(engine.close)
        return engine

    def test_prefill_decode_and_unprepared_shape_keep_cache_and_outputs(self):
        torch = self.torch
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            expected = self.model(tokens)
        engine = self.engine()
        engine.create("session")
        with patch(_PREPARE, side_effect=AssertionError("capture on warm execution")):
            first = engine.prefill(("session",), tokens[:, :2])
            saved = first.clone()
            middle = engine.prefill(("session",), tokens[:, 2:5])
            last = engine.decode(("session",), tokens[:, 5:])
        torch.testing.assert_close(torch.cat((first, middle, last), dim=1), expected)
        torch.testing.assert_close(first, saved)
        self.assertEqual([graph.calls for graph in self.graphs], [1, 1])
        self.assertEqual(engine.cached_length("session"), 6)
        self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
        engine.close()
        self.assertTrue(all(graph.closed for graph in self.graphs))

    def test_tied_weights_and_current_injected_values_are_used(self):
        from tierweave.runtime.backends.module import ParameterInjection

        torch = self.torch
        self.model.head.projection.weight = self.model.embedding.token.weight
        engine = self.engine(shapes=((1, 1),))
        head = self.model.head.projection
        original = head.weight.detach().clone()
        weight = original.clone()
        injection = ParameterInjection(head, {"weight": "weight"})
        hidden = torch.randn(1, 1, self.model.config.hidden_size)
        with torch.inference_mode(), engine.adapter._compute.bind(type("Lease", (), {"released": False, "version": 0})()):
            first = injection({"weight": weight}, hidden)
            weight.fill_(0)
            second = injection({"weight": weight}, hidden)
        self.assertTrue(first.count_nonzero())
        self.assertEqual(second.count_nonzero(), 0)
        self.assertEqual(self.graphs[0].calls, 2)
        torch.testing.assert_close(head.weight, original)

    def test_payload_is_declared_before_preparation_and_pool_remains_unknown(self):
        from tierweave.inference import gpt_adapter, plan_inference

        adapter = gpt_adapter(self.model, head_graph_shapes=((1, 1), (2, 3)))
        with patch(_PREPARE, side_effect=AssertionError("inspection allocated graphs")):
            plan = plan_inference(adapter, device_type="cuda", num_pages=12, page_size=2)
        expected = ((1 + 6) * (8 + 19) + 2 * 8 * 19) * 4
        self.assertEqual(dict(plan.persistent_bytes)["adapter.head_graph.payload"], expected)
        self.assertIn("adapter.head_graph.native_pool", plan.unknown_bytes)
        with patch(_PREPARE, side_effect=self.prepare):
            from tierweave.runtime.backends.device import prepare_device_operations
            operations = prepare_device_operations("cpu")
            adapter.resolve_execution(operations, num_pages=12, page_size=2, max_batch_size=2)
            adapter.prepare(operations)
        self.assertEqual(adapter.nbytes, expected)
        adapter.close()

    def test_preparation_failure_closes_earlier_variants(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        def prepare(call, arguments):
            if self.graphs:
                raise RuntimeError("capture failed")
            return self.prepare(call, arguments)

        with patch(_PREPARE, side_effect=prepare), self.assertRaisesRegex(RuntimeError, "capture failed"):
            InferenceEngine(gpt_adapter(self.model, head_graph_shapes=((1, 1), (1, 2))),
                            num_pages=12, page_size=2)
        self.assertEqual(len(self.graphs), 1)
        self.assertTrue(self.graphs[0].closed)

    def test_replay_failure_is_not_retried_eager_and_cache_is_not_committed(self):
        engine = self.engine(shapes=((1, 1),))
        engine.create("failed")
        self.graphs[0].failure = RuntimeError("replay failed")
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            engine.prefill(("failed",), self.torch.tensor([[1]]))
        self.assertEqual(engine.cache.used_pages, 0)

    def test_default_does_not_prepare_graphs_and_training_compile_keeps_math(self):
        from tierweave.inference import InferenceEngine, gpt_adapter

        with patch(_PREPARE, side_effect=AssertionError("default capture")):
            engine = InferenceEngine(gpt_adapter(self.model), num_pages=12, page_size=2)
            engine.close()
        module = deepcopy(self.model.head.projection).train()
        value = self.torch.randn(2, 3, 8)
        expected = module(value)
        compiled = self.torch.compile(module, backend="eager", fullgraph=True)
        self.torch.testing.assert_close(compiled(value), expected)

    def test_invalid_shapes_missing_capability_and_compiled_calls_are_rejected(self):
        from tierweave.inference import gpt_adapter

        for shapes in ("all", ((0, 1),), ((True, 1),), ((1, 1), (1, 1)), ((1, 17),)):
            with self.subTest(shapes=shapes), self.assertRaises((ValueError, TypeError)):
                gpt_adapter(self.model, head_graph_shapes=shapes)
        head = self.model.head.projection
        original = head._tierweave_component_info
        head._tierweave_component_info = replace(original, contracts=tuple(
            replace(contract, native_graph_backends=()) for contract in original.contracts))
        with self.assertRaisesRegex(ValueError, "does not declare"):
            gpt_adapter(self.model, head_graph_shapes=((1, 1),))
        head._tierweave_component_info = original
        head.forward = self.torch.compile(head.forward, backend="eager")
        with self.assertRaisesRegex(ValueError, "uncompiled"):
            gpt_adapter(self.model, head_graph_shapes=((1, 1),))
        del head.forward
        head.compile(backend="eager")
        with self.assertRaisesRegex(ValueError, "uncompiled"):
            gpt_adapter(self.model, head_graph_shapes=((1, 1),))

    def test_compile_after_adaptation_invalidates_existing_guards(self):
        from tierweave.inference import gpt_adapter

        adapter = gpt_adapter(self.model, head_graph_shapes=((1, 1),))
        self.model.head.projection.compile(backend="eager")
        with self.assertRaisesRegex(RuntimeError, "configuration attribute"):
            adapter.check()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceHeadGraphCUDA(unittest.TestCase):
    def test_actual_projection_replay_in_cached_execution(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt
        from tierweave.runtime.backends.graphs import PreparedCUDAGraph

        if not torch.cuda.is_available():
            self.skipTest("Requires an NVIDIA GPU")
        model = build_gpt(GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                   num_layers=1, max_seq_len=16)).eval().cuda()
        # The engine stages CPU token IDs; the direct reference runs on CUDA.
        tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.inference_mode():
            expected = model(tokens.to("cuda"))
        engine = InferenceEngine(gpt_adapter(model, head_graph_shapes=((1, 2), (1, 1))),
                                 device="cuda", num_pages=12, page_size=2)
        replays = []
        native_call = PreparedCUDAGraph.__call__

        def replay(graph, *arguments):
            replays.append(graph)
            return native_call(graph, *arguments)

        try:
            engine.create("one")
            with patch.object(PreparedCUDAGraph, "__call__", replay):
                first = engine.prefill(("one",), tokens[:, :2])
                second = engine.decode(("one",), tokens[:, 2:3])
                third = engine.decode(("one",), tokens[:, 3:])
            self.assertEqual(len(replays), 3, "Prepared shapes must execute native replay, not eager fallback")
            torch.testing.assert_close(torch.cat((first, second, third), dim=1), expected.cpu())
            self.assertEqual(engine.cached_length("one"), 4)
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
