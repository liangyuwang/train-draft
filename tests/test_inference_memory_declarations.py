"""Allocation-free adapter declarations and prepared storage accounting."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


class MemoryDeclarationImportTests(unittest.TestCase):
    def test_reference_limit_covers_all_append_batch_sizes(self):
        from tierweave.inference.backends.flashinfer import describe_memory

        # Fork one full-page prefix into r children, then append to each
        # child. A smaller batch can have more references than the largest.
        for pages in range(1, 15):
            for batch in (1, 3, 8, 16):
                for context in (1, 3, 8, 23, 40):
                    capacity = min(pages, batch)
                    references = max(r * (1 + min((context - 1) // 2, pages - r))
                                     for r in range(1, capacity + 1))
                    tokens = min(2 * pages, capacity * context)
                    expected = 4 * (3 * capacity + 2 + references + 2 * tokens)
                    declared = describe_memory(num_pages=pages, page_size=2, max_batch_size=batch,
                                               max_seq_len=context)
                    self.assertEqual(declared["metadata"], expected)
                    self.assertEqual(declared["host.metadata"], expected)

    def test_infeasible_reference_offsets_and_graph_batches_fail_in_preview(self):
        from tierweave.inference.backends.flashinfer import describe_memory

        with self.assertRaisesRegex(ValueError, "int32"):
            describe_memory(num_pages=100000, page_size=1, max_batch_size=50000, max_seq_len=50001)
        with self.assertRaisesRegex(ValueError, "batch capacity"):
            describe_memory(num_pages=8, page_size=3, max_batch_size=2, decode_graph_batch_sizes=(3,))
        for bounds in ({"max_batch_size": False}, {"max_seq_len": 0}):
            with self.assertRaises(ValueError):
                describe_memory(num_pages=8, page_size=3, **bounds)

    def test_cache_backend_description_needs_no_tensor_or_kernel_library(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference.backends.flashinfer import describe_memory
values = describe_memory(num_pages=5, page_size=2, workspace_bytes=256)
assert values['workspace'] == 512
assert values['metadata'] == values['host.metadata'] == 184
assert values['native_workspace'] is None
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceMemoryDeclarationTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def adapter(self, *, meta=False, **options):
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.inference import ModelLimits, TorchModelAdapter

        torch = self.torch
        model = torch.nn.Linear(3, 3, device="meta" if meta else "cpu").eval()
        constant = torch.empty(7, dtype=torch.float64, device="meta" if meta else "cpu")
        model.register_buffer("constant", constant)
        model.register_buffer("alias", constant)
        return TorchModelAdapter(model, limits=ModelLimits(3, 16), cache_specs=(KVCacheSpec("kv", 1, 3),),
                                 buffer_dtypes={"constant": torch.float16}, **options)

    def test_meta_buffers_are_counted_once_at_target_dtype_without_allocation(self):
        torch = self.torch
        adapter = self.adapter(meta=True)
        with patch.object(torch, "empty", side_effect=AssertionError("allocation")), \
                patch.object(torch.Tensor, "to", side_effect=AssertionError("copy")), \
                patch.object(torch.cuda, "current_device", side_effect=AssertionError("device query")), \
                patch.object(adapter.module, "named_modules", side_effect=AssertionError("rediscovery")):
            requirements = adapter.memory_requirements(num_pages=5, page_size=2)
        self.assertEqual(requirements, {"frozen_buffers": 14})
        self.assertEqual(adapter.nbytes, 0)
        with self.assertRaises(TypeError):
            requirements["frozen_buffers"] = 0

    def test_declared_frozen_buffers_match_actual_prepared_allocation(self):
        from tierweave.runtime.backends.device import prepare_device_operations

        adapter = self.adapter()
        required = adapter.memory_requirements(num_pages=5, page_size=2)
        adapter.prepare(prepare_device_operations("cpu"))
        self.addCleanup(adapter.close)
        self.assertEqual(adapter.nbytes, required["frozen_buffers"])
        self.assertIs(adapter._buffers["constant"], adapter._buffers["alias"])

    def test_custom_resources_stay_unknown_without_explicit_description(self):
        cache, compute = Mock(), Mock()
        adapter = self.adapter(prepare_backends=cache, prepare_compute=compute)
        self.assertEqual(adapter.memory_requirements(num_pages=5, page_size=2),
                         {"frozen_buffers": 14, "cache_backends": None, "compute_backends": None})
        cache.assert_not_called()
        compute.assert_not_called()

    def test_custom_description_is_validated_and_never_prepares_resources(self):
        callback = Mock(return_value={"workspace": 512, "opaque": None})
        prepare = Mock()
        adapter = self.adapter(prepare_compute=prepare, describe_memory=callback)
        self.assertEqual(adapter.memory_requirements(num_pages=5, page_size=2),
                         {"frozen_buffers": 14, "workspace": 512, "opaque": None})
        callback.assert_called_once_with(num_pages=5, page_size=2)
        prepare.assert_not_called()
        for values in ([], {"": 1}, {" space": 1}, {"frozen_buffers": 0},
                       {"invalid": True}, {"invalid": -1}, {"invalid": 1.5}):
            with self.subTest(values=values), self.assertRaises((TypeError, ValueError)):
                callback.return_value = values
                adapter.memory_requirements(num_pages=5, page_size=2)
        with self.assertRaises(ValueError):
            adapter.memory_requirements(num_pages=True, page_size=2)
        adapter.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            adapter.memory_requirements(num_pages=5, page_size=2)

    def test_flashinfer_declaration_matches_allocations_and_rejects_invalid_capacity(self):
        from tierweave.core.model_state import KVCacheSpec
        from tierweave.inference.backends.flashinfer import FlashInferBackend, describe_memory
        from tierweave.runtime.backends.device import prepare_device_operations

        library, page = ModuleType("flashinfer"), ModuleType("flashinfer.page")
        library.BatchPrefillWithPagedKVCacheWrapper = library.BatchDecodeWithPagedKVCacheWrapper = Mock()
        page.append_paged_kv_cache = Mock()
        declared = describe_memory(num_pages=5, page_size=2, workspace_bytes=256)
        with patch.dict(sys.modules, {"flashinfer": library, "flashinfer.page": page}), \
                patch("tierweave.inference.backends.flashinfer._check_device"), \
                patch.object(self.torch.cuda, "device", return_value=nullcontext()):
            backend = FlashInferBackend(KVCacheSpec("kv", 2, 4), self.torch.float16,
                                        prepare_device_operations("cpu"), workspace_bytes=256)
        self.addCleanup(backend.close)
        backend.prepare_cache(5, 2, {})
        self.assertEqual(backend.nbytes, sum(value for value in declared.values() if value is not None))
        for options in ({"workspace_bytes": True}, {"workspace_bytes": 0},
                        {"num_pages": 0}, {"num_pages": 1 << 30}, {"page_size": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                describe_memory(**{**dict(num_pages=5, page_size=2), **options})

    def test_gpt_cache_geometries_and_tied_projections_share_requirements(self):
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        config = GPTConfig(vocab_size=31, max_seq_len=16, hidden_size=128, num_heads=4,
                           num_layers=2, intermediate_size=128)
        with self.torch.device("meta"):
            model = build_gpt(config, GPTComponents(attention="flashinfer", mlp="flashinfer_fp8_gelu"))
        model.blocks[0].mlp.down.weight = model.blocks[0].mlp.up.weight
        adapter = gpt_adapter(model.eval(), dtype=self.torch.bfloat16,
                              backend_options={"flashinfer": {"workspace_bytes": 256}})
        with patch.object(self.torch, "empty", side_effect=AssertionError("allocation")), \
                patch.object(self.torch.Tensor, "to", side_effect=AssertionError("copy")), \
                patch.object(adapter, "prepare", side_effect=AssertionError("preparation")):
            declared = adapter.memory_requirements(num_pages=5, page_size=2)
        self.assertEqual(declared["cache.0.workspace"], 512)
        self.assertNotIn("cache.1.workspace", declared)
        derived = {name: value for name, value in declared.items() if name.endswith("derived_weights")}
        self.assertEqual(len(derived), 3)
        self.assertTrue(all(value is None for value in derived.values()))
        self.assertIsNone(declared["cache.0.native_workspace"])

    def test_flashinfer_plan_budgets_shared_references_before_preparation(self):
        from tierweave.inference import InferenceEngine, gpt_adapter, plan_inference
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        model = build_gpt(GPTConfig(vocab_size=32, max_seq_len=15, hidden_size=8,
                                    num_heads=2, num_layers=2), GPTComponents(attention="flashinfer"))
        adapter = gpt_adapter(model.half().eval(), decode_graph_batch_sizes=(1, 2))
        options = dict(num_pages=12, page_size=2, max_batch_size=3, max_batch_tokens=3)
        with patch("tierweave.inference.backends.flashinfer.supports_auto", side_effect=AssertionError("probe")):
            plan = plan_inference(adapter, **options)
            smaller = plan_inference(adapter, **dict(options, max_batch_size=2))
            with self.assertRaisesRegex(ValueError, "batch capacity"):
                plan_inference(adapter, **dict(options, max_batch_size=1))
        # All three 15-token histories can share seven full pages. A
        # three-token append budget does not cap references to the prefix.
        self.assertEqual(dict(plan.persistent_bytes)["adapter.cache.0.metadata"], 332)
        self.assertEqual(dict(plan.host_persistent_bytes)["adapter.host.cache.0.metadata"], 332)
        self.assertEqual(dict(smaller.persistent_bytes)["adapter.cache.0.metadata"], 288)
        with patch.object(adapter, "prepare", side_effect=AssertionError("native preparation")):
            with self.assertRaisesRegex(MemoryError, "memory_budget_bytes"):
                InferenceEngine(adapter, memory_budget_bytes=plan.accounted_bytes - 1, **options)
        self.assertEqual(plan_inference(adapter, **options).accounted_bytes, plan.accounted_bytes)
        self.assertEqual(adapter.nbytes, 0)

    def test_gpt_preserves_host_placement_when_nesting_cache_requirements(self):
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        with self.torch.device("meta"):
            model = build_gpt(GPTConfig(vocab_size=31, max_seq_len=16, hidden_size=128,
                                       num_heads=4, num_layers=1, intermediate_size=128),
                              GPTComponents(attention="flashinfer"))
        adapter = gpt_adapter(model.eval(), dtype=self.torch.bfloat16)
        with patch("tierweave.inference.backends.flashinfer.describe_memory",
                   return_value={"metadata": 128, "host.metadata": 64}):
            declared = adapter.memory_requirements(num_pages=5, page_size=2)
        self.assertEqual(declared["cache.0.metadata"], 128)
        self.assertEqual(declared["host.cache.0.metadata"], 64)
        self.assertNotIn("cache.0.host.metadata", declared)

    def test_prequantized_fp8_borrows_weight_storage_but_native_scratch_stays_unknown(self):
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

        with self.torch.device("meta"):
            model = build_gpt(GPTConfig(vocab_size=31, max_seq_len=16, hidden_size=128,
                                       num_heads=4, num_layers=1, intermediate_size=128),
                              GPTComponents(mlp="flashinfer_fp8_quantized_gelu"))
        adapter = gpt_adapter(model.eval(), dtype=self.torch.bfloat16)
        requirements = adapter.memory_requirements(num_pages=5, page_size=2)
        derived = {name: value for name, value in requirements.items() if name.endswith("derived_weights")}
        self.assertEqual(len(derived), 2)
        self.assertTrue(all(value == 0 for value in derived.values()))
        self.assertIsNone(requirements["compute.0.native_workspace"])


if __name__ == "__main__":
    unittest.main()
