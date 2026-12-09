"""Prepared FlashInfer decode policy with CPU math and native-replay doubles."""
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
import sys
import unittest
from unittest.mock import Mock, patch

from tests import test_inference_flashinfer as fixtures


class _Replay:
    """Exercise explicit borrowing/selection; this does not simulate CUDA capture."""

    def __init__(self, call, samples, *, borrowed_inputs, resources, events):
        self.call, self.borrowed, self.resources = call, borrowed_inputs, resources
        self.inputs = tuple(value if index in borrowed_inputs else value.detach().clone()
                            for index, value in enumerate(samples))
        self.specs = self._specs(samples)
        self.bindings = tuple(self._binding(samples[index]) for index in borrowed_inputs)
        self.events = events
        self.calls = 0
        self.closed = False
        self.failure = self.close_failure = None
        self.on_close = None
        self.nbytes = 4 * samples[0].numel() * samples[0].element_size()

    @staticmethod
    def _specs(values):
        return tuple((tuple(value.shape), tuple(value.stride()), value.dtype, value.requires_grad)
                     for value in values)

    @staticmethod
    def _binding(value):
        return value.untyped_storage()._cdata, value.data_ptr(), value.storage_offset()

    def matches(self, values):
        if self.closed:
            raise RuntimeError("closed graph")
        return (self._specs(values) == self.specs
                and tuple(self._binding(values[index]) for index in self.borrowed) == self.bindings)

    def wait(self):
        self.events.append(("wait", self))

    def __call__(self, *values):
        self.calls += 1
        self.events.append(("replay", self))
        if self.failure is not None:
            raise self.failure
        if not self.matches(values):
            raise ValueError("graph bindings changed")
        for index, (target, source) in enumerate(zip(self.inputs, values)):
            if index not in self.borrowed:
                target.copy_(source)
        return self.call(*self.inputs).detach().clone()

    def close(self):
        if self.closed:
            return
        self.events.append(("close", self))
        if self.on_close is not None:
            self.on_close()
        if self.close_failure is not None:
            raise self.close_failure
        self.closed = True
        self.inputs = self.resources = ()
        self.call = None
        self.nbytes = 0


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class FlashInferDecodeGraphTests(unittest.TestCase):
    def setUp(self):
        fixtures.FlashInferBackendTests.setUp(self)
        self.torch.manual_seed(804)
        self.graphs, self.events, self.graph_wrappers = [], [], []
        original = self.library.BatchDecodeWithPagedKVCacheWrapper
        test = self

        class Wrapper(original):
            def __init__(self, workspace, *, kv_layout, use_cuda_graph=False,
                         paged_kv_indptr_buffer=None, paged_kv_indices_buffer=None,
                         paged_kv_last_page_len_buffer=None):
                super().__init__(workspace, kv_layout=kv_layout)
                self.graph_mode = use_cuda_graph
                self.buffers = (paged_kv_indptr_buffer, paged_kv_indices_buffer,
                                paged_kv_last_page_len_buffer)
                if use_cuda_graph:
                    test.graph_wrappers.append(self)
                self.runs = 0

            def plan(self, *args, **kwargs):
                test.events.append(("plan", self))
                if self.graph_mode:
                    indptr, indices, last = self.buffers
                    test.assertEqual(indptr.numel(), last.numel() + 1)
                    test.assertEqual(args[0].numel(), indptr.numel())
                    indptr.copy_(args[0])
                    indices[:args[1].numel()].copy_(args[1])
                    last.copy_(args[2])
                    args = (indptr, indices, last, *args[3:])
                super().plan(*args, **kwargs)

            def run(self, query, pages):
                self.runs += 1
                test.events.append(("run", self))
                return super().run(query, pages)

        self.library.BatchDecodeWithPagedKVCacheWrapper = Wrapper
        self.library.BatchPrefillWithPagedKVCacheWrapper = Wrapper
        original_append = self.page.append_paged_kv_cache

        def append(*args, **kwargs):
            self.events.append(("append", None))
            return original_append(*args, **kwargs)

        self.page.append_paged_kv_cache = append
        # Restore only our fake imports, never unload Torch's lazy native registrations.
        originals = {name: sys.modules.get(name) for name in ("flashinfer", "flashinfer.page")}

        def restore_imports():
            for name, value in originals.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

        self.addCleanup(restore_imports)
        sys.modules.update({"flashinfer": self.library, "flashinfer.page": self.page})
        self.enterContext(patch("tierweave.inference.backends.flashinfer._check_device"))
        self.enterContext(patch("torch.cuda.device", return_value=nullcontext()))
        self.enterContext(patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=self.prepare))

    def prepare(self, call, samples, *, borrowed_inputs, resources):
        self.assertFalse(self.torch.is_grad_enabled())
        self.assertEqual(borrowed_inputs, (3, 4, 5, 6, 7))
        graph = _Replay(call, samples, borrowed_inputs=borrowed_inputs, resources=resources, events=self.events)
        self.graphs.append(graph)
        return graph

    def engine(self, batches=(1, 2)):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=32, max_seq_len=16, num_layers=2, hidden_size=8, num_heads=2)
        reference = build_gpt(config).half().eval()
        model = build_gpt(config, GPTComponents(attention="flashinfer")).half().eval()
        model.load_state_dict(reference.state_dict())
        adapter = gpt_adapter(model, backend_options={"flashinfer": {
            "workspace_bytes": 256, "decode_graph_batch_sizes": batches}})
        engine = InferenceEngine(adapter, num_pages=12, page_size=2, max_batch_size=3)
        self.addCleanup(engine.close)
        return engine, reference

    def test_engine_replays_current_kv_through_growth_reorder_and_page_reuse(self):
        torch = self.torch
        engine, reference = self.engine()
        backend = next(iter(engine.adapter.cache_backends.values()))
        self.assertEqual(len(self.graphs), 4)  # Two state identities and two batch shapes.
        self.assertEqual(len(self.graph_wrappers), 2)
        self.assertEqual(len({id(value) for value in engine.adapter.cache_backends.values()}), 1)
        memory = engine.adapter.nbytes
        requirements = engine.adapter.memory_requirements(num_pages=12, page_size=2)
        self.assertEqual(memory, sum(value for value in requirements.values() if value is not None))
        self.assertEqual(requirements["cache.0.decode_graph.payload"], 4 * (1 + 2) * 2 * 4 * 2 * 2)
        self.assertEqual(requirements["host.cache.0.metadata"], requirements["cache.0.metadata"])
        self.assertIsNone(requirements["cache.0.decode_graph.native_pool"])
        for (key, batch), graph in backend._graphs.items():
            self.assertIs(graph.resources[1], engine.cache._storage.tensors[key, "key"])
            self.assertIs(graph.resources[2], engine.cache._storage.tensors[key, "value"])
        history = {"a": [1, 2, 3], "b": [4, 5]}
        for key, values in history.items():
            engine.create(key)
            engine.prefill((key,), torch.tensor([values]))
        self.plans.clear()
        self.events.clear()
        saved_outputs = []

        def decode(ids, tokens):
            with patch.object(backend, "_append", side_effect=AssertionError("uncaptured KV append")):
                output = engine.decode(ids, torch.tensor(tokens)[:, None])
            saved_outputs.append((output, output.clone()))
            expected = []
            with torch.no_grad():
                for key, value in zip(ids, tokens):
                    history[key].append(value)
                    expected.append(reference(torch.tensor([history[key]]))[:, -1:])
            torch.testing.assert_close(output, torch.cat(expected), rtol=1e-2, atol=3e-3)

        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=AssertionError("hot capture")):
            decode(("a", "b"), (6, 7))
            decode(("b", "a"), (8, 9))
            engine.prefill(("a",), torch.tensor([[10, 11]]))
            history["a"].extend((10, 11))
            decode(("a",), (12,))
            engine.release("b")
            engine.create("b")
            history["b"] = [13]
            engine.prefill(("b",), torch.tensor([[13]]))
            decode(("b", "a"), (14, 15))
        self.assertEqual(sum(graph.calls for graph in self.graphs), 8)
        self.assertEqual(len(self.plans), 6, "Compatible layers must share one plan per engine call")
        self.assertEqual(engine.adapter.nbytes, memory)
        for output, saved in saved_outputs:
            torch.testing.assert_close(output, saved, rtol=0, atol=0)
        self.assertEqual((engine.cached_length("a"), engine.cached_length("b")), (9, 2))
        # Once replay has run, wait precedes each subsequent metadata/append use,
        # including a graph -> prefill transition and a different batch variant.
        events = [kind for kind, _ in self.events]
        for index, kind in enumerate(events):
            if kind == "plan" and index:
                self.assertEqual(events[index - 1], "wait")
            if kind == "replay":
                self.assertEqual(events[index + 1:index + 3], ["append", "run"],
                                 "Current K/V append must run inside the same prepared call as Attention")

    def test_unprepared_batch_uses_ordinary_math_without_new_capture(self):
        torch = self.torch
        engine, reference = self.engine(batches=(1,))
        for key in ("a", "b"):
            engine.create(key)
        engine.prefill(("a", "b"), torch.tensor([[1, 2], [3, 4]]))
        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=AssertionError("hot capture")):
            output = engine.decode(("a", "b"), torch.tensor([[5], [6]]))
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 5], [3, 4, 6]]))[:, -1:]
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=3e-3)
        self.assertEqual(sum(graph.calls for graph in self.graphs), 0)
        self.assertEqual(len(self.graphs), 2)

    def test_replay_failure_is_not_retried_and_does_not_commit_new_history(self):
        torch = self.torch
        engine, _ = self.engine(batches=(1,))
        engine.create("a")
        engine.prefill(("a",), torch.tensor([[1, 2]]))
        self.graphs[0].failure = RuntimeError("native replay failed")
        runs = sum(wrapper.runs for wrapper in self.graph_wrappers)
        with self.assertRaisesRegex(RuntimeError, "native replay failed"):
            engine.decode(("a",), torch.tensor([[3]]))
        self.assertEqual(sum(graph.calls for graph in self.graphs), 1)
        self.assertEqual(sum(wrapper.runs for wrapper in self.graph_wrappers), runs)
        self.assertEqual(engine.cache.length("a"), 2)
        self.assertEqual(engine.cache.used_pages, 1)
        self.assertTrue(engine._failed)

    def test_failed_graph_close_retains_cache_and_metadata_until_retry(self):
        engine, _ = self.engine(batches=(1,))
        backend = next(iter(engine.adapter.cache_backends.values()))
        cache_pool = engine.cache._storage.pool
        metadata_pool = backend._metadata.pool
        host_pool = backend._host_metadata.pool
        graph = self.graphs[0]

        def require_live_storage():
            self.assertGreater(cache_pool.allocated_bytes, 0)
            self.assertGreater(metadata_pool.allocated_bytes, 0)
            self.assertGreater(host_pool.allocated_bytes, 0)
            self.assertGreater(backend._pool.allocated_bytes, 0)

        graph.on_close = require_live_storage
        graph.close_failure = RuntimeError("unconfirmed graph completion")
        with self.assertRaisesRegex(RuntimeError, "unconfirmed graph completion"):
            engine.close()
        self.assertFalse(engine.cache.closed)
        require_live_storage()
        graph.close_failure = None
        engine.close()
        self.assertTrue(all(graph.closed for graph in self.graphs))
        self.assertEqual(cache_pool.allocated_bytes, 0)
        self.assertEqual(metadata_pool.allocated_bytes, 0)
        self.assertEqual(host_pool.allocated_bytes, 0)
        self.assertEqual(engine.adapter.nbytes, 0)

    def test_failed_preparation_closes_earlier_variants_before_cache_retirement(self):
        def fail_second(*args, **kwargs):
            if self.graphs:
                raise RuntimeError("capture failed")
            graph = self.prepare(*args, **kwargs)
            pages = graph.inputs[1:]
            graph.on_close = lambda: self.assertTrue(all(value.numel() for value in pages))
            return graph

        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                self.engine()
        self.assertEqual(len(self.graphs), 1)
        self.assertTrue(self.graphs[0].closed)
        self.assertEqual(self.graphs[0].inputs, ())

    def test_plan_failure_before_first_graph_drains_before_cache_retirement(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.inference.state.cache import PagedKVCache

        observed = []

        def complete(event=None, *, resources):
            backend, tensors = resources
            self.assertIsNone(event)
            self.assertFalse(backend._graphs)
            self.assertGreater(backend._pool.allocated_bytes, 0)
            self.assertGreater(backend._metadata.pool.allocated_bytes, 0)
            self.assertTrue(all(value.numel() for pages in tensors.values() for value in pages))
            observed.append("drained")

        backend = FlashInferBackend(self.spec, self.torch.float16,
            replace(self.operations, complete_external_event=complete),
            workspace_bytes=256, decode_graph_batch_sizes=(1,))
        factory = backend._decode_factory

        def fail_plan(*args, **kwargs):
            wrapper = factory(*args, **kwargs)
            wrapper.plan = Mock(side_effect=RuntimeError("plan failed after submission"))
            return wrapper

        backend._decode_factory = fail_plan
        with self.assertRaisesRegex(RuntimeError, "plan failed after submission"):
            PagedKVCache((self.spec,), num_pages=4, page_size=2, max_seq_len=8,
                         dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
        self.assertEqual(observed, ["drained"])
        self.assertTrue(backend._closed)
        self.assertEqual(backend.nbytes, 0)

    def test_failed_setup_drain_keeps_workspace_and_refuses_close_retry(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.inference.state.cache import PagedKVCache

        retained = []

        def complete(event=None, *, resources):
            retained.append(resources)
            raise RuntimeError("setup drain failed")

        callback = Mock(side_effect=complete)
        backend = FlashInferBackend(self.spec, self.torch.float16,
            replace(self.operations, complete_external_event=callback),
            workspace_bytes=256, decode_graph_batch_sizes=(1,))
        factory = backend._decode_factory

        def fail_plan(*args, **kwargs):
            wrapper = factory(*args, **kwargs)
            wrapper.plan = Mock(side_effect=RuntimeError("plan failed after submission"))
            return wrapper

        backend._decode_factory = fail_plan
        try:
            with self.assertRaisesRegex(RuntimeError, "completion was not confirmed"):
                PagedKVCache((self.spec,), num_pages=4, page_size=2, max_seq_len=8,
                             dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
            self.assertIs(retained[0][0], backend)
            self.assertTrue(all(value.numel() for pages in retained[0][1].values() for value in pages))
            self.assertFalse(backend._closed)
            self.assertGreater(backend._pool.allocated_bytes, 0)
            self.assertGreater(backend._metadata.pool.allocated_bytes, 0)
            with self.assertRaisesRegex(RuntimeError, "completion was not confirmed"):
                backend.close()
            callback.assert_called_once()
        finally:
            # No native work ran in this CPU double; release test storage only.
            backend._prepare_drain_error = None
            backend.close()

    def test_private_capture_drain_failure_survives_successful_setup_drain(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.inference.state.cache import PagedKVCache
        from tierweave.runtime.backends.device import IncompleteNativeCompletion, _quarantined_preparations

        failure = IncompleteNativeCompletion("private capture completion unconfirmed")
        complete = Mock()
        backend = FlashInferBackend(self.spec, self.torch.float16,
            replace(self.operations, complete_external_event=complete),
            workspace_bytes=256, decode_graph_batch_sizes=(1,))
        retained_before = len(_quarantined_preparations)
        try:
            with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=failure):
                with self.assertRaisesRegex(RuntimeError, "completion was not confirmed"):
                    PagedKVCache((self.spec,), num_pages=4, page_size=2, max_seq_len=8,
                                 dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
            complete.assert_called_once()
            self.assertIs(backend._prepare_drain_error, failure)
            self.assertFalse(backend._closed)
            owner, tensors = _quarantined_preparations[-1][2]
            self.assertIs(owner, backend)
            self.assertTrue(all(value.numel() for pages in tensors.values() for value in pages))
            self.assertGreater(backend._pool.allocated_bytes, 0)
            with self.assertRaisesRegex(RuntimeError, "remain retained"):
                backend.close()
        finally:
            # No asynchronous work exists in this CPU failure double.
            backend._prepare_drain_error = None
            backend.close()
            del _quarantined_preparations[retained_before:]


if __name__ == "__main__":
    unittest.main()
