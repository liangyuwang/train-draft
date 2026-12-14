"""Whole-model decode with CPU math and FlashInfer/CUDA replay doubles."""
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
import sys
import unittest
from unittest.mock import patch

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
        self.failure_after_forward = self.close_failure = None
        self.on_close = None
        # Exercise the setup calculation on unassigned pages with actual loaded
        # weights, just as native warmup/capture do before a request exists.
        output = call(*self.inputs)
        self.output_shape = tuple(output.shape)
        self.nbytes = output.numel() * output.element_size() + sum(
            value.numel() * value.element_size() for index, value in enumerate(self.inputs)
            if index not in borrowed_inputs)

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

    def __call__(self, *values, allow_miss=False):
        if allow_miss and not self.matches(values):
            return None
        self.calls += 1
        self.events.append(("replay", self))
        if not self.matches(values):
            raise ValueError("graph bindings changed")
        for index, (target, source) in enumerate(zip(self.inputs, values)):
            if index not in self.borrowed:
                target.copy_(source)
        result = self.call(*self.inputs)
        if self.failure_after_forward is not None:
            raise self.failure_after_forward
        return result.detach().clone()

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

    def prepare(self, call, samples, *, borrowed_inputs=(), resources=()):
        with self.torch.no_grad():
            graph = _Replay(call, samples, borrowed_inputs=borrowed_inputs, resources=resources, events=self.events)
        self.graphs.append(graph)
        return graph

    def engine(self, batches=(1, 2), norm="rms_norm"):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=32, max_seq_len=16, num_layers=2, hidden_size=8, num_heads=2)
        reference = build_gpt(config, GPTComponents(norm=norm)).half().eval()
        model = build_gpt(config, GPTComponents(attention="flashinfer", norm=norm)).half().eval()
        # Make the template unusable as a source of calculation weights.
        reference.head.projection.weight = reference.embedding.token.weight
        model.to("meta")
        model.head.projection.weight = model.embedding.token.weight
        weights = {name: value.detach() for name, value in reference.named_parameters()}
        adapter = gpt_adapter(model, backend_options={"flashinfer": {"workspace_bytes": 256}},
                              decode_graph_batch_sizes=batches)
        engine = InferenceEngine(adapter, num_pages=12, page_size=2, max_batch_size=3, weight_values=weights)
        self.addCleanup(engine.close)
        return engine, reference

    def test_engine_replays_current_kv_through_growth_reorder_and_page_reuse(self):
        torch = self.torch
        engine, reference = self.engine()
        backend = next(iter(engine.adapter.cache_backends.values()))
        self.assertEqual([graph.output_shape for graph in self.graphs], [(1, 1, 32), (2, 1, 32)])
        self.assertEqual(len(self.graph_wrappers), 2)
        self.assertEqual(len({id(value) for value in engine.adapter.cache_backends.values()}), 1)
        memory = engine.adapter.nbytes
        requirements = engine.adapter.memory_requirements(num_pages=12, page_size=2)
        self.assertEqual(memory, sum(value for value in requirements.values() if value is not None))
        self.assertEqual(requirements["decode_graph.payload"], (1 + 2) * (16 + 32 * 2))
        self.assertIsNone(requirements["decode_graph.native_pool"])
        self.assertEqual(requirements["host.cache.0.metadata"], requirements["cache.0.metadata"])
        for graph in self.graphs:
            resource_addresses = {value.data_ptr() for value in graph.resources}
            for spec in engine.adapter.cache_specs:
                for key in ("key", "value"):
                    self.assertIn(engine.cache._storage.tensors[spec.key, key].data_ptr(), resource_addresses)
        history = {"a": [1, 2, 3], "b": [4, 5]}
        for key, values in history.items():
            engine.create(key)
            engine.prefill((key,), torch.tensor([values]))
        self.plans.clear()
        self.events.clear()
        saved_outputs = []

        def decode(ids, tokens):
            # Single-token slices of a continuation keep its row stride, even
            # when batch=1 makes the view contiguous.
            continuation = torch.tensor([[0, value] for value in tokens])
            with patch.object(backend, "run", side_effect=AssertionError("per-layer host dispatch during replay")):
                output = engine.decode(ids, continuation[:, 1:2])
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
        self.assertEqual(sum(graph.calls for graph in self.graphs), 4)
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
                self.assertEqual(events[index + 1:index + 5], ["append", "run"] * 2,
                                 "Both layers must use the prepared plan inside one replay")

    def test_decode_replay_reads_current_fork_page_tables(self):
        from tierweave.inference import ScoreSelection

        torch = self.torch
        engine, reference = self.engine()
        engine.create("prompt")
        engine.prefill(("prompt",), torch.tensor([[3, 4, 5]]))
        with self.assertRaisesRegex(ValueError, "score_full"):
            engine.score_full(torch.tensor([[3, 4, 5]]), selection=ScoreSelection(((0, 2),)))
        engine.fork("prompt", ("left", "right"))
        engine.release("prompt")
        self.assertEqual(engine.cache.used_pages, 2)
        with torch.no_grad():
            for appended, rows in (([7, 9], [[3, 4, 5, 7], [3, 4, 5, 9]]),
                                   ([1, 2], [[3, 4, 5, 7, 1], [3, 4, 5, 9, 2]])):
                result = engine.decode(("left", "right"), torch.tensor(appended)[:, None])
                torch.testing.assert_close(result, reference(torch.tensor(rows))[:, -1:], rtol=.003, atol=.003)

    def test_shared_prefix_can_exceed_physical_page_count_in_prefill_and_decode(self):
        torch = self.torch
        for batches in ((), (2,)):
            with self.subTest(batches=batches):
                engine, reference = self.engine(batches=batches)
                backend = next(iter(engine.adapter.cache_backends.values()))
                storage = backend._metadata.tensors["indices"]
                pointer, size = storage.data_ptr(), engine.adapter.nbytes
                prefix = torch.arange(12).reshape(1, 12)
                engine.create("root")
                engine.prefill(("root",), prefix)
                engine.fork("root", ("a", "b"))
                engine.release("root")
                self.assertEqual(engine.cache.used_pages, 6)
                continuation = torch.tensor([[12, 13, 14], [15, 16, 17]])
                with torch.no_grad():
                    expected = reference(torch.cat((prefix.expand(2, -1), continuation), dim=1))[:, -3:]
                decoded = engine.decode(("a", "b"), continuation[:, :1])
                self.assertEqual(engine.cache.used_pages, 8)
                self.assertEqual(self.appends[-1][4], [0, 7, 14])
                appended = engine.prefill(("b", "a"), continuation.flip(0)[:, 1:])
                torch.testing.assert_close(torch.cat((decoded, appended.flip(0)), dim=1), expected,
                                           rtol=1e-2, atol=3e-3)
                self.assertEqual(engine.cache.used_pages, 10)
                self.assertEqual(self.appends[-1][4], [0, 8, 16])
                self.assertEqual(engine.adapter.nbytes, size)
                self.assertEqual(backend._metadata.tensors["indices"].data_ptr(), pointer)
                if batches:
                    self.assertEqual(self.graphs[-1].calls, 1)
                    self.assertEqual(self.graph_wrappers[-1].buffers[1].data_ptr(), pointer)
                for key in ("a", "b"):
                    engine.release(key)
                self.assertEqual(engine.cache.used_pages, 0)
                engine.close()

    def test_shared_partial_tail_reaches_reference_limit_without_overwriting_parent(self):
        torch = self.torch
        engine, reference = self.engine(batches=(3,))
        engine.create("parent")
        prefix = torch.arange(15)[None, :]
        engine.prefill(("parent",), prefix)
        children = ("b", "a", "c")
        engine.fork("parent", children)
        with self.assertRaisesRegex(ValueError, "max_batch_size"):
            engine.cache.reserve(("parent", *children), 1)
        self.assertEqual(engine.cache.used_pages, 8)
        tokens = torch.tensor([[21], [23], [25]])
        result = engine.decode(children, tokens)
        self.assertEqual(self.appends[-1][4], [0, 8, 16, 24])
        self.assertEqual(engine.cache.used_pages, 11)
        self.assertEqual(self.graph_wrappers[0].buffers[1].numel(), 24)
        parent = engine.decode(("parent",), torch.tensor([[27]]))
        with torch.no_grad():
            expected = reference(torch.cat((prefix.expand(4, -1), torch.tensor([[21], [23], [25], [27]])), dim=1))
        torch.testing.assert_close(torch.cat((result, parent)), expected[:, -1:], rtol=1e-2, atol=3e-3)

    def test_compact_greedy_output_uses_one_whole_model_replay(self):
        from tierweave.inference import GenerationRows

        engine, reference = self.engine(batches=(1,))
        engine.create("sequence")
        tokens = self.torch.tensor([[2, 8, 4]])
        engine.generation_step(("sequence",), tokens[:, :2], phase="prefill", rows=GenerationRows())
        ids, scores = engine.generation_step(("sequence",), tokens[:, -1:], phase="decode",
                                             rows=GenerationRows((0,)))
        self.assertEqual(self.graphs[0].calls, 1)
        with self.torch.no_grad():
            self.torch.testing.assert_close(ids, reference(tokens)[:, -1].argmax(-1))
        self.assertIsNone(scores)
        self.assertEqual(engine.cached_length("sequence"), 3)

    def test_decode_replay_produces_fp32_selected_log_prob_from_fp16_logits(self):
        from tierweave.inference import ScoreSelection

        torch = self.torch
        engine, _ = self.engine(batches=(1,))
        ids = ("score", "oracle")
        tokens = torch.tensor([[6, 5, 2]])
        for name in ids:
            engine.create(name)
            engine.prefill((name,), tokens[:, :2])
        result = engine.score(("score",), tokens[:, 2:], phase="decode",
                              selection=ScoreSelection(((0, 0),), token_ids=(3,), temperature=.7))
        logits = engine.decode(("oracle",), tokens[:, 2:])
        self.assertEqual(logits.dtype, torch.float16)
        torch.testing.assert_close(result.values, (logits[:, 0].float() / .7).log_softmax(-1)[:, 3])
        self.assertIsNone(result.token_ids)
        self.assertEqual(self.graphs[0].calls, 2)

    def test_prepared_decode_rejects_changed_model_before_replay_or_fallback(self):
        torch = self.torch
        engine, reference = self.engine(batches=(1,))
        graph = self.graphs[0]
        block = engine.adapter.module.blocks[0]
        tokens = torch.tensor([[6, 2, 9, 3, 5]])
        engine.create("a")
        engine.prefill(("a",), tokens[:, :2])
        engine.decode(("a",), tokens[:, 2:3])
        for length, matches in ((3, True), (4, False)):
            with self.subTest(matches=matches), patch.object(graph, "matches", return_value=matches):
                token = tokens[:, length:length + 1]
                begin = len(self.events)
                embedding = engine.adapter.module.embedding.token
                with patch.object(embedding, "forward", reference.embedding.token.forward):
                    with self.assertRaisesRegex(RuntimeError, "implementation"):
                        engine.decode(("a",), token)
                with block.register_forward_hook(lambda *args: None):
                    with self.assertRaisesRegex(RuntimeError, "Model hooks changed"):
                        engine.decode(("a",), token)
                self.assertEqual(len(self.events), begin)
                self.assertEqual(engine.cached_length("a"), length)
                output = engine.decode(("a",), token)
                with torch.no_grad():
                    expected = reference(tokens[:, :length + 1])[:, -1:]
                torch.testing.assert_close(output, expected, rtol=1e-2, atol=3e-3)
        self.assertEqual(graph.calls, 2)
        self.assertEqual(engine.cached_length("a"), 5)

    def test_prepared_decode_checks_output_width_before_cache_append(self):
        torch = self.torch
        engine, _ = self.engine(batches=(1,))
        engine.create("a")
        engine.prefill(("a",), torch.tensor([[1, 2]]))
        with patch.object(engine.adapter, "output_width", engine.adapter.output_width + 1):
            with self.assertRaisesRegex(ValueError, "Adapter output width"):
                engine.decode(("a",), torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("a"), 2)
        output = engine.decode(("a",), torch.tensor([[3]]))
        self.assertEqual(output.shape, (1, 1, engine.adapter.output_width))
        self.assertEqual(engine.cached_length("a"), 3)

    def test_native_rms_norm_composition_replays_whole_model_decode(self):
        torch = self.torch
        engine, reference = self.engine(batches=(1,), norm="torch_rms_norm")
        self.assertEqual(len(self.graphs), 1)
        engine.create("a")
        engine.prefill(("a",), torch.tensor([[1, 2]]))
        output = engine.decode(("a",), torch.tensor([[3]]))
        self.assertEqual(self.graphs[0].calls, 1)
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 3]]))[:, -1:]
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=3e-3)

    def test_only_prepared_decode_batches_select_short_completion_polling(self):
        engine, _ = self.engine(batches=(1,))
        for key in ("a", "b"):
            engine.create(key)
        token = self.torch.tensor([[1]])
        with patch.object(engine.executor, "run", wraps=engine.executor.run) as run:
            engine.prefill(("a",), token)
            engine.prefill(("b",), token)
            engine.decode(("a",), token)
            engine.decode(("a", "b"), token.repeat(2, 1))
            with patch.object(self.graphs[0], "matches", return_value=False):
                engine.decode(("a",), token)
            self.assertEqual([call.kwargs["max_poll_seconds"] for call in run.call_args_list],
                             [None, None, 0.00002, None, 0.00002])
        self.assertEqual(self.graphs[0].calls, 1)

        eager, _ = self.engine(batches=())
        eager.create("a")
        eager.prefill(("a",), token)
        with patch.object(eager.executor, "run", wraps=eager.executor.run) as run:
            eager.decode(("a",), token)
        self.assertIsNone(run.call_args.kwargs["max_poll_seconds"])

    def test_unprepared_batch_uses_ordinary_math_without_new_capture(self):
        torch = self.torch
        engine, reference = self.engine(batches=(1,))
        backend = next(iter(engine.adapter.cache_backends.values()))
        forward = engine.adapter.forward

        def require_prepared(*args, **kwargs):
            batch = next(iter(kwargs["cache"].values())).batch
            backend.validate_plan(batch)
            with patch.object(backend, "plan_metadata", side_effect=AssertionError("planning inside forward")):
                return forward(*args, **kwargs)

        for key in ("a", "b"):
            engine.create(key)
        with patch.object(engine.adapter, "forward", side_effect=require_prepared), \
                patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=AssertionError("hot capture")):
            engine.prefill(("a", "b"), torch.tensor([[1, 2], [3, 4]]))
            output = engine.decode(("a", "b"), torch.tensor([[5], [6]]))
        with torch.no_grad():
            expected = reference(torch.tensor([[1, 2, 5], [3, 4, 6]]))[:, -1:]
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=3e-3)
        self.assertEqual(sum(graph.calls for graph in self.graphs), 0)
        self.assertEqual(len(self.graphs), 1)

    def test_replay_failure_is_not_retried_and_does_not_commit_new_history(self):
        torch = self.torch
        engine, _ = self.engine(batches=(1,))
        engine.create("a")
        engine.prefill(("a",), torch.tensor([[1, 2]]))
        self.graphs[0].failure_after_forward = RuntimeError("native replay failed")
        begin = len(self.events)
        with self.assertRaisesRegex(RuntimeError, "native replay failed"):
            engine.decode(("a",), torch.tensor([[3]]))
        self.assertEqual(sum(graph.calls for graph in self.graphs), 1)
        events = self.events[begin:]
        self.assertEqual(events.count(("append", None)), len(engine.adapter.cache_specs))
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
        with self.assertRaisesRegex(RuntimeError, "closed or failed"):
            engine.create("after-close")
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
            pages = graph.resources
            graph.on_close = lambda: self.assertTrue(all(value.numel() for value in pages))
            return graph

        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                self.engine()
        self.assertEqual(len(self.graphs), 1)
        self.assertTrue(self.graphs[0].closed)
        self.assertEqual(self.graphs[0].inputs, ())

    def test_synthetic_plan_failure_drains_before_retiring_cache_and_weight_reader(self):
        observed = []

        def complete(event=None, *, resources):
            engine, lease = resources
            if getattr(engine, "cache", None) is not None:
                self.assertIsNone(event)
                self.assertFalse(lease.released)
                self.assertFalse(engine.cache.closed)
                backend = next(iter(engine.adapter.cache_backends.values()))
                self.assertGreater(backend.nbytes, 0)
                observed.append((engine, lease))

        operations = replace(self.operations, complete_external_event=complete)
        with patch("tierweave.inference.engine.execution.prepare_device_operations", return_value=operations), \
                patch.object(self.library.BatchDecodeWithPagedKVCacheWrapper, "plan",
                             side_effect=RuntimeError("plan failed after submission")):
            with self.assertRaisesRegex(RuntimeError, "plan failed after submission"):
                self.engine()
        self.assertEqual(len(observed), 1)
        engine, lease = observed[0]
        self.assertTrue(lease.released)
        self.assertTrue(engine.cache.closed)
        self.assertTrue(engine.adapter._closed)
        self.assertEqual(engine.adapter.nbytes, 0)

    def test_unconfirmed_setup_keeps_graph_cache_workspace_and_weight_reader(self):
        from tierweave.runtime.backends.device import IncompleteNativeCompletion, _quarantined_preparations

        for private_failure in (False, True):
            with self.subTest(private_capture_failure=private_failure):
                retained = []
                start = len(_quarantined_preparations)
                self.graphs.clear()
                failure = (IncompleteNativeCompletion("private capture drain failed")
                           if private_failure else RuntimeError("setup drain failed"))

                def prepare(*args, **kwargs):
                    if private_failure and self.graphs:
                        raise failure
                    return self.prepare(*args, **kwargs)

                def complete(event=None, *, resources):
                    engine, lease = resources
                    if getattr(engine, "cache", None) is not None:
                        retained.append((engine, lease))
                        if not private_failure:
                            raise failure

                operations = replace(self.operations, complete_external_event=complete)
                try:
                    with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=prepare), \
                            patch("tierweave.inference.engine.execution.prepare_device_operations", return_value=operations):
                        with self.assertRaisesRegex(RuntimeError, "drain failed"):
                            self.engine()
                    engine, lease = retained[-1]
                    self.assertIs(engine._drain_error, failure)
                    self.assertFalse(lease.released)
                    self.assertFalse(engine.cache.closed)
                    self.assertFalse(engine.adapter._closed)
                    self.assertTrue(all(entry.active_leases == 1 for entry in engine.weights.entries.values()))
                    self.assertTrue(self.graphs and all(not graph.closed for graph in self.graphs))
                    self.assertGreater(engine.cache._storage.pool.allocated_bytes, 0)
                    backend = next(iter(engine.adapter.cache_backends.values()))
                    self.assertGreater(backend.nbytes, 0)
                    with self.assertRaisesRegex(RuntimeError, "remain retained"):
                        engine.close()
                finally:
                    # The CPU double has no asynchronous native work.
                    if retained:
                        engine, lease = retained[-1]
                        engine._drain_error = None
                        engine.weights.release_weights(lease)
                        engine.close()
                    del _quarantined_preparations[start:]


if __name__ == "__main__":
    unittest.main()
