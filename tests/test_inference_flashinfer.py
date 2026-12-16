"""Optional paged-kernel adaptation, fixed workspace lifetime and lazy imports."""
from contextlib import nullcontext
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import weakref


class FlashInferImportTests(unittest.TestCase):
    def test_backend_metadata_import_keeps_optional_libraries_lazy(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy', 'flashinfer'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference.backends.flashinfer import FlashInferBackend
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class FlashInferBackendTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.runtime.backends.device import prepare_device_operations

        self.torch = torch
        self.spec = KVCacheSpec("attention", 2, 4)
        self.operations = prepare_device_operations("cpu")
        self.constructed, self.plans, self.appends = [], [], []
        test = self

        class Wrapper:
            def __init__(self, workspace, *, kv_layout):
                test.constructed.append((weakref.ref(workspace), kv_layout, workspace.numel(),
                                         workspace.dtype, torch.count_nonzero(workspace).item()))
                self.workspace = workspace

            def plan(self, *args, **kwargs):
                test.assertFalse(torch.is_inference_mode_enabled())
                test.plans.append((len(args), kwargs.copy(), [value.tolist() for value in args if isinstance(value, torch.Tensor)]))
                self.metadata = args  # Simulate FlashInfer's retained device views.

            def run(self, query, pages):
                test.assertFalse(torch.is_inference_mode_enabled())
                if len(self.metadata) == 8:
                    qo_indptr, indptr, indices, last, _, _, _, page_size = self.metadata
                else:
                    indptr, indices, last, _, _, _, page_size = self.metadata
                    qo_indptr = torch.arange(len(last) + 1)
                outputs = []
                for row in range(len(last)):
                    start, end = indptr[row].item(), indptr[row + 1].item()
                    total = (end - start - 1) * page_size + last[row].item()
                    q = query[qo_indptr[row]:qo_indptr[row + 1]].transpose(0, 1).float()
                    k, v = (page[indices[start:end].long()].flatten(0, 1)[:total].transpose(0, 1).float()
                            for page in pages)
                    mask = torch.arange(total)[None, :] <= (total - q.shape[1] + torch.arange(q.shape[1]))[:, None]
                    output = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                    outputs.append(output.transpose(0, 1).to(query.dtype))
                return torch.cat(outputs)

        def append(key, value, rows, positions, pages, indices, indptr, last, *, kv_layout):
            test.appends.append((tuple(key.shape), rows.tolist(), positions.tolist(),
                                 indices.tolist(), indptr.tolist(), last.tolist(), kv_layout))
            page_size = pages[0].shape[1]
            slots = indices[indptr[rows.long()].long() + positions.long() // page_size].long() * page_size + positions % page_size
            for target, source in zip(pages, (key, value)):
                target.view(-1, *source.shape[1:])[slots] = source

        self.library = ModuleType("flashinfer")
        self.library.BatchPrefillWithPagedKVCacheWrapper = Wrapper
        self.library.BatchDecodeWithPagedKVCacheWrapper = Wrapper
        self.page = ModuleType("flashinfer.page")
        self.page.append_paged_kv_cache = append

    def fake_backend(self, num_pages=5, page_size=2, **limits):
        from tierweave.inference.backends.flashinfer import FlashInferBackend

        with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                mock.patch("torch.cuda.device", return_value=nullcontext()):
            backend = FlashInferBackend(self.spec, self.torch.float16, self.operations, workspace_bytes=256)
        self.addCleanup(backend.close)
        backend.prepare_cache(num_pages, page_size, {}, **limits)
        return backend

    def state(self, *, phase="prefill"):
        torch = self.torch
        length = 2 if phase == "prefill" else 1
        positions = torch.tensor([1, 3])[:, None] + torch.arange(length)
        batch = SimpleNamespace(lengths=(1, 3), query_length=length, positions=positions,
                                block_table=torch.tensor([[0, 1, -1], [2, 3, 4]], dtype=torch.int32),
                                pages=((0, 1), (2, 3, 4)),
                                phase=phase, prepared={})
        return SimpleNamespace(spec=self.spec, dtype=torch.float16, device=torch.device("cpu"),
                               validate=mock.Mock(), page_size=2, batch=batch,
                               key=torch.zeros(5, 2, 2, 4, dtype=torch.float16),
                               value=torch.ones(5, 2, 2, 4, dtype=torch.float16))

    def test_workspaces_are_zeroed_once_bounded_and_released(self):
        backend = self.fake_backend()
        # Three rows can each reference two shared pages and one private tail.
        self.assertEqual(backend.nbytes, 512 + 2 * 184)
        self.assertEqual(backend._pool.active_leases, 1)
        self.assertEqual([(layout, size, dtype, count) for _, layout, size, dtype, count in self.constructed],
                         [("NHD", 256, self.torch.uint8, 0)] * 2)
        backend.close()
        self.assertEqual(backend.nbytes, 0)
        self.assertEqual(backend._pool.active_leases, 0)
        self.assertTrue(all(reference() is None for reference, *_ in self.constructed))
        backend.close()

    def test_persistent_buffers_created_in_inference_mode_work_in_no_grad(self):
        with self.torch.inference_mode():
            backend = self.fake_backend()
        self.assertTrue(all(not value.is_inference() for value in backend._storage.tensors.values()))
        self.assertTrue(all(not value.is_inference() for value in backend._metadata.tensors.values()))
        state = self.state()
        query = self.torch.ones(2, 2, 2, 4, dtype=self.torch.float16)
        backend.plan_metadata(state.batch)
        with self.torch.inference_mode():
            self.torch.testing.assert_close(backend.run(state, query, query, query), query)
        with self.torch.no_grad():
            self.torch.testing.assert_close(backend.run(state, query, query, query), query)

    def test_cache_cannot_enlarge_prepared_reference_storage(self):
        backend = self.fake_backend(12, 2, max_batch_size=3, max_seq_len=9)
        size = backend.nbytes
        with self.assertRaisesRegex(ValueError, "geometry changed"):
            backend.prepare_cache(12, 2, {}, max_batch_size=3, max_seq_len=11)
        self.assertEqual(backend.nbytes, size)
        backend.prepare_cache(12, 2, {}, max_batch_size=3, max_seq_len=9)

    def test_page_table_staging_ignores_default_device(self):
        backend = self.fake_backend()
        batch = self.state().batch
        with self.torch.device("meta"):
            backend.plan_metadata(batch)
        self.assertEqual(self.plans[-1][2][2], [0, 1, 2, 3, 4])

    def test_plan_reuse_requires_unchanged_complete_metadata(self):
        backend = self.fake_backend()
        state = self.state()
        query = self.torch.ones(2, 2, 2, 4, dtype=self.torch.float16)
        backend.plan_metadata(state.batch)
        with self.torch.no_grad():
            self.torch.testing.assert_close(backend.run(state, query, query, query), query)
            # Another layer has separate page payload but the same batch plan.
            other = SimpleNamespace(**vars(state))
            other.key, other.value = state.key.clone(), state.value.clone()
            backend.run(other, query, query, query)
            self.assertEqual(len(self.plans), 1)
            identical = self.state()
            backend.plan_metadata(identical.batch)
            backend.run(identical, query, query, query)
            self.assertEqual(len(self.plans), 1, "An unchanged exact native plan may be reused across batches")
            decode = self.state(phase="decode")
            backend.plan_metadata(decode.batch)
            backend.run(decode, query[:, :1], query[:, :1], query[:, :1])
        self.assertEqual(len(self.constructed), 2)
        self.assertEqual(len(self.plans), 2)
        self.assertTrue(self.plans[0][1]["causal"])
        self.assertNotIn("causal", self.plans[-1][1])
        self.assertEqual(self.appends[0], ((4, 2, 4), [0, 0, 1, 1], [1, 2, 3, 4],
                                          [0, 1, 2, 3, 4], [0, 2, 5], [1, 1], "NHD"))

    def test_single_token_prefill_refreshes_query_offsets_after_longer_prefill(self):
        backend = self.fake_backend(num_pages=8, page_size=4)
        batch = SimpleNamespace(phase="prefill", query_length=3, lengths=(0, 2, 5),
                                pages=((6,), (4, 0), (1, 5)), prepared={})
        backend.plan_metadata(batch)
        self.assertEqual(self.plans[-1][2], [[0, 3, 6, 9], [0, 1, 3, 5], [6, 4, 0, 1, 5], [3, 1, 4]])
        host = backend._host_metadata.tensors
        self.assertEqual(host["positions"][:9].tolist(), [0, 1, 2, 2, 3, 4, 5, 6, 7])
        self.assertEqual(host["rows"][:9].tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 2])
        single = SimpleNamespace(phase="prefill", query_length=1, lengths=(3, 5, 8),
                                 pages=((6,), (4, 0), (1, 5, 2)), prepared={})
        backend.plan_metadata(single)
        self.assertEqual(self.plans[-1][2], [[0, 1, 2, 3], [0, 1, 3, 6], [6, 4, 0, 1, 5, 2], [4, 2, 1]])
        self.assertEqual(host["positions"][:3].tolist(), [3, 5, 8])
        self.assertEqual(host["rows"][:3].tolist(), [0, 1, 2])

    def test_host_metadata_refill_waits_for_pending_dma_and_reuses_allocations(self):
        backend = self.fake_backend()
        query = self.torch.ones(2, 2, 2, 4, dtype=self.torch.float16)
        first, identical, changed = self.state(), self.state(), self.state()
        changed.batch.lengths = (2, 4)  # Same page counts, different effective lengths.
        changed.batch.positions = self.torch.tensor([[2, 3], [4, 5]])
        host = backend._host_metadata.tensors
        bindings = {name: value.data_ptr() for name, value in host.items()}
        event = SimpleNamespace(query=mock.Mock(return_value=False), record=mock.Mock())
        stream = object()
        completions = []

        def complete(target, *, resources):
            self.assertIs(target, event)
            self.assertEqual(resources, (backend,))
            self.assertEqual(host["last"][:2].tolist(), [1, 1], "Refill must follow the preceding DMA")
            completions.append(target)

        backend._host_event = event
        backend._operations = replace(self.operations, complete_external_event=complete)
        with self.torch.no_grad(), mock.patch("torch.cuda.current_stream", return_value=stream):
            backend.plan_metadata(first.batch)
            backend.run(first, query, query, query)
            with mock.patch.object(self.torch, "tensor", side_effect=AssertionError("per-call metadata allocation")):
                backend.plan_metadata(identical.batch)
                backend.run(identical, query, query, query)
                self.assertEqual(len(self.plans), 1)
                event.query.assert_not_called()
                backend.plan_metadata(changed.batch)
                backend.run(changed, query, query, query)
        self.assertEqual(len(self.plans), 2, "Length changes must replan even within the same pages")
        self.assertEqual(completions, [event])
        self.assertEqual(host["last"][:2].tolist(), [2, 2])
        self.assertEqual({name: value.data_ptr() for name, value in host.items()}, bindings)
        self.assertEqual(event.record.call_args_list, [mock.call(stream), mock.call(stream)])
        event.query.return_value = True
        backend.close()

    def test_same_length_page_reordering_invalidates_native_plan(self):
        backend = self.fake_backend()
        first, changed = self.state(), self.state()
        changed.batch.pages = ((1, 0), (4, 3, 2))
        query = self.torch.ones(2, 2, 2, 4, dtype=self.torch.float16)
        with self.torch.no_grad():
            backend.plan_metadata(first.batch)
            backend.run(first, query, query, query)
            backend.plan_metadata(changed.batch)
            backend.run(changed, query, query, query)
        self.assertEqual(len(self.plans), 2)
        self.assertEqual(backend._metadata.tensors["indices"][:5].tolist(), [1, 0, 4, 3, 2])

    def test_metadata_event_record_failure_keeps_exact_stream_until_close(self):
        backend = self.fake_backend()
        event = SimpleNamespace(query=mock.Mock(), record=mock.Mock(side_effect=RuntimeError("record failed")))
        stream = object()
        complete = mock.Mock()
        backend._host_event = event
        backend._operations = replace(self.operations, complete_external_event=complete)
        state = self.state()
        query = self.torch.ones(2, 2, 2, 4, dtype=self.torch.float16)
        with self.torch.no_grad(), mock.patch("torch.cuda.current_stream", return_value=stream):
            with self.assertRaisesRegex(RuntimeError, "record failed"):
                backend.plan_metadata(state.batch)
        self.assertIs(backend._host_upload, stream)
        self.assertGreater(backend._host_metadata.pool.allocated_bytes, 0)
        backend.close()
        complete.assert_called_once_with(stream, resources=(backend,))
        event.query.assert_not_called()
        self.assertEqual(backend.nbytes, 0)

    def test_metadata_upload_drain_failure_quarantines_host_and_device_storage(self):
        from tierweave.runtime.backends.device import IncompleteNativeCompletion, _quarantined_preparations

        backend = self.fake_backend()
        before = len(_quarantined_preparations)
        event = SimpleNamespace(query=mock.Mock(return_value=False))
        backend._host_event = backend._host_upload = event
        backend._operations = replace(self.operations,
            complete_external_event=mock.Mock(side_effect=RuntimeError("upload drain failed")))
        try:
            with self.assertRaises(IncompleteNativeCompletion):
                backend._wait_host_metadata()
            self.assertEqual(_quarantined_preparations[-1][2], (backend,))
            self.assertGreater(backend._host_metadata.pool.allocated_bytes, 0)
            self.assertGreater(backend._metadata.pool.allocated_bytes, 0)
            with self.assertRaisesRegex(RuntimeError, "remain retained"):
                backend.close()
        finally:
            # All tensor operations in this failure double completed on CPU.
            backend._host_upload = backend._prepare_drain_error = None
            backend.close()
            del _quarantined_preparations[before:]

    def test_wrapper_retains_only_backend_owned_metadata_after_reservation(self):
        from tierweave.inference.state.cache import PagedKVCache

        backend = self.fake_backend()
        cache = PagedKVCache((self.spec,), num_pages=5, page_size=2, max_seq_len=10,
                            dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
        self.addCleanup(cache.close)
        cache.create("a")
        reservation = cache.reserve(("a",), 2)
        state = reservation.views("prefill")[self.spec.key]
        positions = weakref.ref(state.positions)
        self.assertNotIn("torch_indices", vars(state.batch))
        query = self.torch.rand(1, 2, 2, 4, dtype=self.torch.float16)
        with self.torch.no_grad():
            backend.run(state, query, query, query)
            self.assertNotIn("torch_indices", vars(state.batch))
            self.assertTrue(all(isinstance(generation, int) for generation in state.batch.prepared.values()))
        reservation.commit()
        self.assertIsNone(positions())
        self.assertGreater(backend.nbytes, 0)
        backend.close()
        self.assertEqual(backend.nbytes, 0)

    def test_interleaved_live_reservations_replan_overwritten_metadata(self):
        from tierweave.inference.state.cache import PagedKVCache

        backend = self.fake_backend(num_pages=8)
        cache = PagedKVCache((self.spec,), num_pages=8, page_size=2, max_seq_len=10,
                            dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
        self.addCleanup(cache.close)
        cache.create("a")
        cache.create("b")
        first, second = cache.reserve(("a",), 2), cache.reserve(("b",), 1)
        a = first.views("prefill")[self.spec.key]
        query = self.torch.rand(1, 2, 2, 4, dtype=self.torch.float16)
        with self.torch.no_grad():
            expected = backend.run(a, query, query, query)
            b = second.views("decode")[self.spec.key]
            backend.run(b, query[:, :1], query[:, :1], query[:, :1])
            with self.assertRaisesRegex(RuntimeError, "Prepare current FlashInfer metadata"):
                backend.run(a, query, query, query)
            first.views("prefill")
            actual = backend.run(a, query, query, query)
        self.assertEqual(len(self.plans), 3)
        self.torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        first.commit()
        second.commit()

    def test_attention_benchmark_checks_native_paged_append_and_decode_against_full_history(self):
        from functools import partial
        from tierweave.benchmarking import get_benchmark, run_benchmark
        from tierweave.inference import prepare_attention_cache
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.modeling import gpt

        benchmark = get_benchmark(gpt, "attention.causal.inference")
        get_info = gpt.get_component_info

        def with_cpu_fixture(kind, name):
            info = get_info(kind, name)
            return replace(info, devices=("cpu",)) if name == "flashinfer" else info

        backend = partial(FlashInferBackend, workspace_bytes=256)
        with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                mock.patch("tierweave.inference.backends.flashinfer.FlashInferBackend", backend), \
                mock.patch("torch.cuda.device", return_value=nullcontext()), \
                mock.patch.object(gpt, "get_component_info", with_cpu_fixture):
            for mode, query in (("prefill", 4), ("decode", 1)):
                case = benchmark.case(mode=mode, dtype="float16", hidden_size=8, num_heads=2, page_size=2,
                                      cache=True, history_length=3, sequence_length=query,
                                      resources=prepare_attention_cache)
                report = run_benchmark(case, ["flashinfer"], warmup=1, repeats=2, verify_timed=True)
                self.assertEqual(report.results[1].status, "passed")
                self.assertEqual(self.appends[-1][2], list(range(3, 3 + query)) * 2)
                self.assertGreater(report.results[1].metadata["cache_backend_bytes"], 512)
        self.assertEqual(len(self.appends), 8)

    def test_fake_library_runs_prepared_gpt_engine_without_retaining_model_state(self):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        torch = self.torch
        config = GPTConfig(vocab_size=19, max_seq_len=12, num_layers=2, num_heads=2, hidden_size=8)
        reference = build_gpt(config).half().eval()
        model = build_gpt(config, GPTComponents(attention="flashinfer")).half().eval()
        model.load_state_dict(reference.state_dict())
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with torch.no_grad():
            expected = reference(tokens)
        for options, workspace_bytes in ((None, 32 << 20), ({"flashinfer": {"workspace_bytes": 256}}, 256)):
            with self.subTest(workspace_bytes=workspace_bytes):
                self.constructed.clear()
                self.plans.clear()
                adapter = gpt_adapter(model, backend_options=options)
                with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                        mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                        mock.patch("torch.cuda.device", return_value=nullcontext()), \
                        InferenceEngine(adapter, num_pages=8, page_size=2) as engine:
                    engine.create("a")
                    outputs = [engine.prefill(("a",), tokens[:, :3]), engine.prefill(("a",), tokens[:, 3:5]),
                               engine.decode(("a",), tokens[:, 5:])]
                    torch.testing.assert_close(torch.cat(outputs, dim=1), expected, rtol=1e-2, atol=3e-3)
                    self.assertEqual([size for _, _, size, *_ in self.constructed], [workspace_bytes] * 2)
                    self.assertEqual(adapter.nbytes, 2 * workspace_bytes + 2 * 312)
                    self.assertEqual(len({id(backend) for backend in adapter.cache_backends.values()}), 1)
                    self.assertEqual(len(self.plans), 3)
                    self.assertEqual(engine.cached_length("a"), 6)
                self.assertEqual(adapter.nbytes, 0)
                self.assertTrue(all(reference() is None for reference, *_ in self.constructed))

    def test_dynamic_input_liveness_and_closed_guards_are_preserved(self):
        backend = self.fake_backend()
        state = self.state()
        query = self.torch.rand(2, 2, 2, 4, dtype=self.torch.float16)
        with self.assertRaisesRegex(RuntimeError, "gradients"):
            backend.run(state, query, query, query)
        with self.torch.no_grad():
            with self.assertRaisesRegex(ValueError, "geometry"):
                backend.run(state, query.float(), query, query)
            state.validate.side_effect = RuntimeError("retired reservation")
            with self.assertRaisesRegex(RuntimeError, "retired reservation"):
                backend.run(state, query, query, query)
            backend.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                backend.run(state, query, query, query)

    def test_native_device_requirements_stay_in_backend(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend

        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA"):
            FlashInferBackend(self.spec, self.torch.float16, self.operations)

    def test_partial_preparation_failure_retires_workspace_after_completion(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.runtime.memory import PinnedPool

        pool = PinnedPool(512, pin=False, device="cpu")
        self.library.BatchDecodeWithPagedKVCacheWrapper = mock.Mock(side_effect=RuntimeError("wrapper setup failed"))
        def synchronize(event=None, *, resources):
            self.assertEqual(pool.active_leases, 1)
            self.assertIsNone(event)
            self.assertIs(resources[0]._pool, pool)
        completion = mock.Mock(side_effect=synchronize)
        operations = replace(self.operations, complete_external_event=completion)
        with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                mock.patch("tierweave.inference.backends.flashinfer.PinnedPool", return_value=pool), \
                mock.patch("torch.cuda.device", return_value=nullcontext()), \
                mock.patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected device-wide drain")):
            with self.assertRaisesRegex(RuntimeError, "wrapper setup failed"):
                FlashInferBackend(self.spec, self.torch.float16, operations, workspace_bytes=256)
        completion.assert_called_once()
        self.assertEqual(pool.active_leases, 0)
        self.assertEqual(pool.allocated_bytes, 0)

    def test_fixed_wrapper_constructor_failure_drains_with_actual_cache_pages(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.inference.state.cache import PagedKVCache

        observed = []

        def complete(event, *, resources):
            owner, tensors = resources
            self.assertIsNone(event)
            self.assertFalse(owner._storage.released)
            self.assertFalse(owner._metadata.released)
            for pages in tensors.values():
                self.assertTrue(all(tensor.shape == (4, 2, 2, 4) for tensor in pages))
            observed.append(owner)

        operations = replace(self.operations, complete_external_event=complete)
        with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                mock.patch("torch.cuda.device", return_value=nullcontext()):
            backend = FlashInferBackend(self.spec, self.torch.float16, operations, workspace_bytes=256,
                                        decode_graph_batch_sizes=(1,))
            backend._decode_factory = mock.Mock(side_effect=RuntimeError("fixed wrapper failed"))
            with self.assertRaisesRegex(RuntimeError, "fixed wrapper failed"):
                PagedKVCache((self.spec,), num_pages=4, page_size=2, max_seq_len=8,
                             dtype=self.torch.float16, device="cpu", backends={self.spec.key: backend})
        self.assertEqual(observed, [backend])
        self.assertEqual(backend.nbytes, 0)

    def test_failed_constructor_drain_keeps_native_workspace_quarantined(self):
        from tierweave.inference.backends.flashinfer import FlashInferBackend
        from tierweave.runtime.backends.device import _complete_external, _quarantined_preparations

        self.library.BatchDecodeWithPagedKVCacheWrapper = mock.Mock(side_effect=RuntimeError("wrapper setup failed"))
        failure = RuntimeError("constructor drain failed")
        native = SimpleNamespace(synchronize=mock.Mock(side_effect=failure))
        key = ("event", id(native))
        before = len(_quarantined_preparations)

        def complete(event=None, *, resources):
            self.assertIsNone(event)
            _complete_external(native, key, resources)

        operations = replace(self.operations, complete_external_event=complete)
        backend = None
        try:
            with mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}), \
                    mock.patch("tierweave.inference.backends.flashinfer._check_device"), \
                    mock.patch("torch.cuda.device", return_value=nullcontext()), \
                    mock.patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected device-wide drain")):
                with self.assertRaisesRegex(RuntimeError, "constructor drain failed"):
                    FlashInferBackend(self.spec, self.torch.float16, operations, workspace_bytes=256)
            self.assertEqual(len(_quarantined_preparations), before + 1)
            backend, = _quarantined_preparations[-1][2]
            self.assertIs(backend._prepare_drain_error, failure)
            self.assertFalse(backend._storage.released)
            self.assertEqual(backend._pool.active_leases, 1)
            self.assertEqual(backend.nbytes, 512)
            self.assertTrue(backend._wrappers)
            with self.assertRaisesRegex(RuntimeError, "remain retained"):
                backend.close()
            native.synchronize.assert_called_once()
        finally:
            # No asynchronous work exists in this CPU failure double.
            native.synchronize.side_effect = None
            _complete_external(native, key, ())
            if backend is not None:
                backend._prepare_drain_error = None
                backend.close()
            self.assertEqual(len(_quarantined_preparations), before)

    def test_cuda_cached_execution_matches_full_reference(self):
        torch = self.torch
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("NVIDIA CUDA is required")
        if importlib.util.find_spec("flashinfer") is None:
            self.skipTest("flashinfer-python is required")
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
        from tierweave.inference import InferenceEngine, gpt_adapter

        config = GPTConfig(vocab_size=37, max_seq_len=48, num_layers=2, num_heads=2,
                           hidden_size=128, intermediate_size=256)
        reference = build_gpt(config).to(device="cuda", dtype=torch.float16).eval()
        model = build_gpt(config, GPTComponents(attention="flashinfer")).to(dtype=torch.float16).eval()
        model.load_state_dict(reference.state_dict())
        tokens = torch.randint(config.vocab_size, (1, 24))
        with torch.no_grad():
            expected = reference(tokens.to("cuda")).cpu()
        adapter = gpt_adapter(model)
        with InferenceEngine(adapter, device="cuda", num_pages=8, page_size=16) as engine:
            engine.create("cuda")
            outputs = [engine.prefill(("cuda",), tokens[:, :17]),
                       engine.prefill(("cuda",), tokens[:, 17:20])]
            for index in range(20, 24):
                outputs.append(engine.decode(("cuda",), tokens[:, index:index + 1]))
            torch.testing.assert_close(torch.cat(outputs, dim=1), expected, rtol=1e-2, atol=5e-3)
            backends = tuple(adapter.cache_backends.values())
            self.assertEqual(len({id(backend) for backend in backends}), 1)
            self.assertEqual(backends[0].nbytes, (64 << 20) + 8 * (4 * 8 + 2 + 2 * 8 * 16))
        self.assertEqual(backends[0].nbytes, 0)


if __name__ == "__main__":
    unittest.main()
