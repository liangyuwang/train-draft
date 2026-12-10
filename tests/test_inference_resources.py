"""Preparation-time resource bounds and lightweight cached-call admission."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from datetime import timedelta
import gc
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import PropertyMock, patch
import weakref


def _model(*, meta=False, buffers=False, tied=False):
    import torch
    from tierweave.modeling.gpt import GPTConfig, build_gpt

    config = GPTConfig(vocab_size=13, max_seq_len=24, hidden_size=8,
                       num_heads=2, num_layers=2, intermediate_size=12)
    with torch.device("meta" if meta else "cpu"):
        model = build_gpt(config).eval()
        if tied:
            model.head.projection.weight = model.embedding.token.weight
        if buffers:
            value = torch.zeros(5, dtype=torch.float64)
            model.register_buffer("resource_buffer", value)
            model.register_buffer("resource_buffer_alias", value)
    return model


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceResourceTests(unittest.TestCase):
    def test_meta_preview_allocates_no_tensors_or_native_resources(self):
        import torch
        from tierweave.core.communication import GroupSpec
        from tierweave.inference import DistributedExecution, gpt_adapter, plan_inference

        model = _model(meta=True)
        adapter = gpt_adapter(model)
        adapter.parallel = DistributedExecution(GroupSpec("tp", "tp", (0, 1)), object(), 0, "preview.v1")
        with ExitStack() as stack:
            for name in ("empty", "zeros", "ones", "tensor", "arange", "empty_like"):
                stack.enter_context(patch.object(torch, name, side_effect=AssertionError("tensor allocation")))
            for name in ("to", "cpu", "cuda", "clone"):
                stack.enter_context(patch.object(torch.Tensor, name, side_effect=AssertionError("tensor transfer")))
            for name in ("current_device", "is_available", "mem_get_info", "synchronize"):
                stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("CUDA probe")))
            stack.enter_context(patch("tierweave.inference.backends.distributed.bind_communication",
                                      side_effect=AssertionError("native group binding")))
            plan = plan_inference(adapter, device_type="cuda", num_pages=8,
                                  page_size=2, max_batch_size=2, max_batch_tokens=4)
        self.assertEqual(dict(plan.persistent_bytes)["distributed_control"], 3 * 6 * 8)
        self.assertEqual(plan.execution.to_dict()["summary"]["tasks"], 2)
        self.assertEqual(adapter.nbytes, 0)
        self.assertTrue(all(value.device.type == "meta" for value in model.parameters()))

    def test_cpu_cuda_payload_accounting_uses_unique_target_weights_and_buffers(self):
        import torch
        from tierweave.inference import ModelLimits, TorchModelAdapter, plan_inference

        model = _model(meta=True, buffers=True, tied=True)
        adapter = TorchModelAdapter(model, limits=ModelLimits(13, 24), cache_specs=model.cache_specs(),
            dtype=torch.bfloat16, output_dtype=torch.float32, cache_dtype=torch.float16,
            buffer_dtypes={"resource_buffer": torch.float32})
        cpu = plan_inference(adapter, num_pages=7, page_size=3, max_batch_size=2,
                             max_batch_tokens=5, reserve_bytes=91)
        cuda = plan_inference(adapter, device_type="cuda", num_pages=7, page_size=3,
                              max_batch_size=2, max_batch_tokens=5, reserve_bytes=91)
        weights = sum(value.numel() * 2 for value in model.parameters())
        kv = 2 * 7 * 3 * 2 * 2 * 8  # K/V, pages, page size, bytes, layers, head width.
        self.assertEqual(dict(cpu.persistent_bytes),
                         {"compute_weights": weights, "kv_cache": kv, "adapter.frozen_buffers": 20})
        self.assertEqual(cpu.persistent_bytes, cuda.persistent_bytes)
        self.assertEqual(dict(cpu.call_payload_bytes), {"input_tokens": 40, "logits": 260})
        self.assertEqual(cpu.host_backing_bytes, weights)
        self.assertEqual(cpu.host_transfer_bytes, 260)
        self.assertEqual(cuda.host_transfer_bytes, 300)
        self.assertEqual(cuda.accounted_bytes, weights + kv + 20 + 300 + 91)
        self.assertEqual(cpu.accounted_bytes, cuda.accounted_bytes + weights + 260)

    def test_host_output_capacity_covers_greedy_ids_for_a_small_vocabulary(self):
        import torch
        from tierweave.inference import ModelLimits, TorchModelAdapter, plan_inference

        model = _model(meta=True)
        adapter = TorchModelAdapter(model, limits=ModelLimits(1, 24), cache_specs=model.cache_specs(),
                                    dtype=torch.float16)
        plan = plan_inference(adapter, device_type="cuda", max_batch_size=3, max_batch_tokens=3)
        self.assertEqual(dict(plan.call_payload_bytes)["logits"], 6)
        self.assertEqual(plan.host_transfer_bytes, 24 + 24)  # Input tokens plus selected int64 IDs.

    def test_plan_snapshot_is_immutable_and_retains_no_adapter_or_model(self):
        from tierweave.inference import gpt_adapter, plan_inference

        model = _model(meta=True)
        adapter = gpt_adapter(model)
        model_ref, adapter_ref = weakref.ref(model), weakref.ref(adapter)
        parameter_ref = weakref.ref(next(model.parameters()))
        plan = plan_inference(adapter, max_batch_tokens=5)
        original_id = plan.execution.plan_id
        exported = plan.to_dict()
        exported["persistent_bytes"].clear()
        exported["execution"]["ranks"].clear()
        with self.assertRaises(FrozenInstanceError):
            plan.max_batch_tokens = 3
        del adapter, model
        gc.collect()
        self.assertIsNone(model_ref())
        self.assertIsNone(adapter_ref())
        self.assertIsNone(parameter_ref())
        self.assertTrue(plan.to_dict()["persistent_bytes"])
        self.assertTrue(plan.to_dict()["execution"]["ranks"])
        self.assertEqual(plan.execution.plan_id, original_id)

    def test_host_preparation_storage_is_reported_without_using_device_budget(self):
        from tierweave.inference import gpt_adapter, plan_inference

        adapter = gpt_adapter(_model(meta=True))
        options = dict(num_pages=8, page_size=2, max_batch_size=2, max_batch_tokens=3)
        cpu_base = plan_inference(adapter, **options)
        device_base = plan_inference(adapter, device_type="cuda", **options)
        describe = adapter._describe_memory
        adapter._describe_memory = lambda **kwargs: {**describe(**kwargs), "host.metadata": 128, "host.native": None}
        cpu = plan_inference(adapter, **options)
        device = plan_inference(adapter, device_type="cuda",
                                memory_budget_bytes=device_base.accounted_bytes, **options)
        self.assertEqual(dict(device.host_persistent_bytes),
                         {"adapter.host.metadata": 128, "adapter.host.native": None})
        self.assertEqual(device.persistent_bytes, device_base.persistent_bytes)
        self.assertEqual(device.accounted_bytes, device_base.accounted_bytes)
        self.assertTrue(device.fits_budget)
        self.assertEqual(cpu.accounted_bytes, cpu_base.accounted_bytes + 128)
        self.assertIn("adapter.host.native", device.unknown_bytes)
        self.assertEqual(device.to_dict()["host_persistent_bytes"], dict(device.host_persistent_bytes))

    def test_unknown_costs_remain_explicit_under_a_sufficient_budget(self):
        from tierweave.inference import ModelLimits, TorchModelAdapter, plan_inference

        model = _model(meta=True)
        adapter = TorchModelAdapter(model, limits=ModelLimits(13, 24), cache_specs=model.cache_specs(),
                                    prepare_compute=lambda operations: None)
        initial = plan_inference(adapter, max_batch_tokens=2)
        plan = plan_inference(adapter, max_batch_tokens=2,
                              memory_budget_bytes=initial.accounted_bytes, reserve_bytes=0)
        self.assertTrue(plan.fits_budget)
        self.assertIsNone(dict(plan.persistent_bytes)["adapter.compute_backends"])
        self.assertIn("adapter.compute_backends", plan.unknown_bytes)
        self.assertIn("model_activations_and_workspace", plan.unknown_bytes)
        self.assertIn("allocator_overhead", plan.unknown_bytes)
        plan.require_budget()

    def test_budget_rejection_precedes_preparation_loading_and_cache_allocation(self):
        from tierweave.inference import InferenceEngine, gpt_adapter, plan_inference

        adapter = gpt_adapter(_model())
        preview = plan_inference(adapter, num_pages=8, page_size=2, max_batch_size=2,
                                 max_batch_tokens=3, memory_budget_bytes=1)
        self.assertFalse(preview.fits_budget)
        with patch.object(adapter, "prepare", side_effect=AssertionError("backend preparation")) as prepare, \
                patch("tierweave.inference.engine.execution.TorchBackend", side_effect=AssertionError("execution backend")) as backend, \
                patch("tierweave.inference.engine.execution.load_weights", side_effect=AssertionError("weights")) as load, \
                patch("tierweave.inference.engine.execution.PagedKVCache", side_effect=AssertionError("KV allocation")) as cache:
            with self.assertRaisesRegex(MemoryError, "memory_budget_bytes"):
                InferenceEngine(adapter, num_pages=8, page_size=2, max_batch_size=2,
                                max_batch_tokens=3, memory_budget_bytes=1)
        for action in (prepare, backend, load, cache):
            action.assert_not_called()
        adapter.check()
        with InferenceEngine(adapter, num_pages=8, page_size=2, max_batch_size=2,
                             max_batch_tokens=3) as engine:
            self.assertTrue(engine.plan.fits_budget)

    def test_prepared_plan_matches_actual_local_allocations(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter, plan_inference

        model = _model(buffers=True, tied=True)
        adapter = gpt_adapter(model, buffer_dtypes={"resource_buffer": torch.float32})
        preview = plan_inference(adapter, num_pages=8, page_size=2, max_batch_size=2,
                                 max_batch_tokens=3, reserve_bytes=25)
        with InferenceEngine(adapter, num_pages=8, page_size=2, max_batch_size=2,
                             max_batch_tokens=3, reserve_bytes=25,
                             memory_budget_bytes=preview.accounted_bytes) as engine:
            requirements = dict(engine.plan.persistent_bytes)
            self.assertEqual(engine.cache.nbytes, requirements["kv_cache"])
            self.assertEqual(adapter.nbytes, requirements["adapter.frozen_buffers"])
            self.assertEqual(sum(entry.gpu_weight.numel() * entry.gpu_weight.element_size()
                                 for entry in engine.weights.entries.values()), requirements["compute_weights"])
            self.assertEqual(engine.plan.execution.plan_id, preview.execution.plan_id)
            engine.create("request")
            engine.prefill(("request",), torch.tensor([[1, 2]]))
            self.assertEqual(engine.cache.nbytes, requirements["kv_cache"])
            engine.release("request")

    def test_oversized_call_rejects_before_reservation_and_lease_then_retries(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter

        model = _model()
        with InferenceEngine(gpt_adapter(model), num_pages=16, page_size=2,
                             max_batch_size=2, max_batch_tokens=3) as engine:
            engine.create("a")
            engine.create("b")
            with patch.object(engine.cache, "reserve", wraps=engine.cache.reserve) as reserve, \
                    patch.object(engine.weights, "acquire_weights", wraps=engine.weights.acquire_weights) as acquire:
                with self.assertRaisesRegex(ValueError, "max_batch_tokens capacity"):
                    engine.prefill(("a", "b"), torch.tensor([[1, 2], [3, 4]]))
                reserve.assert_not_called()
                acquire.assert_not_called()
            self.assertFalse(engine._failed)
            self.assertEqual(engine.cache.used_pages, 0)
            tokens = torch.tensor([[1], [2]])
            output = engine.prefill(("a", "b"), tokens)
            with torch.inference_mode():
                torch.testing.assert_close(output, model(tokens))
            self.assertEqual((engine.cached_length("a"), engine.cached_length("b")), (1, 1))
            engine.release("a")
            engine.release("b")

    def test_unsupported_cache_schema_rejects_preview_and_setup_before_allocation(self):
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.inference import InferenceEngine, ModelLimits, TorchModelAdapter, plan_inference

        adapter = TorchModelAdapter(_model(meta=True), limits=ModelLimits(13, 24),
                                    cache_specs=(KVCacheSpec("state", 2, 4, "other.state.v1"),))
        with patch.object(adapter, "prepare", side_effect=AssertionError("backend preparation")) as prepare, \
                patch("tierweave.inference.engine.execution.TorchBackend", side_effect=AssertionError("execution backend")) as backend, \
                patch("tierweave.inference.engine.execution.load_weights", side_effect=AssertionError("weights")) as load, \
                patch("tierweave.inference.engine.execution.PagedKVCache", side_effect=AssertionError("KV allocation")) as cache:
            with self.assertRaisesRegex(ValueError, "attention.kv.nhd.v1 only"):
                plan_inference(adapter)
            with self.assertRaisesRegex(ValueError, "attention.kv.nhd.v1 only"):
                InferenceEngine(adapter)
        for action in (prepare, backend, load, cache):
            action.assert_not_called()

    def test_warm_calls_never_replan_or_collect_memory_reports(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter

        model = _model()
        adapter = gpt_adapter(model)
        with InferenceEngine(adapter, num_pages=16, page_size=2,
                             max_batch_size=2, max_batch_tokens=3) as engine:
            engine.create("request")
            engine.prefill(("request",), torch.tensor([[1, 2]]))
            with ExitStack() as stack:
                for target in ("tierweave.inference.engine.execution.plan_inference",
                               "tierweave.inference.engine.resources.plan_inference",
                               "tierweave.inference.engine.resources.describe_execution_plan",
                               "tierweave.inference.engine.execution.build_execution_graph"):
                    stack.enter_context(patch(target, side_effect=AssertionError("warm planning")))
                stack.enter_context(patch.object(adapter, "memory_requirements",
                                                side_effect=AssertionError("warm resource discovery")))
                stack.enter_context(patch.object(type(adapter), "nbytes", new_callable=PropertyMock,
                                                side_effect=AssertionError("warm byte accounting")))
                for name in ("named_parameters", "named_modules", "named_buffers"):
                    stack.enter_context(patch.object(model, name, side_effect=AssertionError("warm model discovery")))
                engine.decode(("request",), torch.tensor([[3]]))
                engine.prefill(("request",), torch.tensor([[4, 5]]))
            self.assertEqual(engine.cached_length("request"), 5)
            engine.release("request")

    def test_serving_batches_obey_engine_token_capacity(self):
        from tierweave.inference import InferenceEngine, InferenceServing, SamplingParams, gpt_adapter

        with InferenceEngine(gpt_adapter(_model()), num_pages=32, page_size=2,
                             max_batch_size=4, max_batch_tokens=3) as engine:
            with patch.object(engine, "generation_step", wraps=engine.generation_step) as step:
                with InferenceServing(engine, prefill_chunk_size=9, token_budget=32) as serving:
                    handles = [serving.submit([1, 2, 3, 4, 5], SamplingParams(max_new_tokens=3))
                               for _ in range(5)]
                    for handle in handles:
                        self.assertEqual(len(handle.result(timeout=10).token_ids), 3)
                    self.assertEqual(serving.token_budget, 3)
            phases = [call.kwargs["phase"] for call in step.call_args_list]
            self.assertGreater(phases.count("prefill"), 5)
            self.assertIn("decode", phases)
            self.assertTrue(all(call.args[1].numel() <= 3 for call in step.call_args_list))
            self.assertEqual(engine.cache.used_pages, 0)


def _distributed_worker(rank, path):
    import torch
    import torch.distributed as dist
    from tests.test_inference_pipeline import _models
    from tierweave.inference import InferenceEngine, gpt_pipeline_adapter, plan_inference

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        reference, stage, values = _models(rank, 2)
        adapter = gpt_pipeline_adapter(stage, process_group=dist.group.WORLD)
        for options in ({"memory_budget_bytes": 1 if rank == 0 else None, "max_batch_tokens": 2},
                        {"max_batch_tokens": 2 + rank}):
            with patch.object(adapter, "prepare", side_effect=AssertionError("prepare before agreement")) as prepare, \
                    patch("tierweave.inference.engine.execution.load_weights", side_effect=AssertionError("weight allocation")) as load, \
                    patch("tierweave.inference.engine.execution.PagedKVCache", side_effect=AssertionError("KV allocation")) as cache:
                try:
                    InferenceEngine(adapter, weight_values=values, num_pages=16, page_size=2,
                                    max_batch_size=2, **options)
                except RuntimeError as error:
                    assert "resource configuration" in str(error), str(error)
                else:
                    raise AssertionError("Mismatched local resource configuration was admitted")
            prepare.assert_not_called()
            load.assert_not_called()
            cache.assert_not_called()
            adapter.check()
        local_plan = plan_inference(adapter, num_pages=16, page_size=2,
                                    max_batch_size=2, max_batch_tokens=2)
        # Local stages have unequal allocations; local budgets need not agree.
        with InferenceEngine(adapter, weight_values=values, num_pages=16, page_size=2,
                             max_batch_size=2, max_batch_tokens=2,
                             memory_budget_bytes=local_plan.accounted_bytes + rank * 1000) as engine:
            engine.create("request")
            tokens = torch.tensor([[1, 2]])
            output = engine.prefill(("request",), tokens)
            with torch.inference_mode():
                torch.testing.assert_close(output, reference(tokens), rtol=3e-5, atol=3e-6)
            engine.release("request")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class DistributedInferenceResourceTests(unittest.TestCase):
    def test_rank_local_budgets_and_shared_call_limits_agree_before_allocation(self):
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with TemporaryDirectory(prefix="tierweave-inference-resources-") as directory:
            path = str(Path(directory) / "rendezvous")
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_inference_resources", "worker", str(rank), path],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                logs = [worker.communicate(timeout=60)[0] for worker in workers]
                self.assertEqual([worker.returncode for worker in workers], [0, 0], "\n".join(logs))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _distributed_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
