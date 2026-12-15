"""Setup-only optional Attention admission and bounded default graph shapes."""
import builtins
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from tierweave.core.model_state import KVCacheSpec
from tierweave.inference.backends.flashinfer import default_decode_graph_batches, supports_auto


class FlashInferDefaultShapeTests(unittest.TestCase):
    def test_defaults_cover_powers_of_two_and_exact_capacity(self):
        for maximum, pages, expected in ((1, 8, (1,)), (8, 8, (1, 2, 4, 8)),
                                         (11, 30, (1, 2, 4, 8, 11)),
                                         (30, 5, (1, 2, 4, 5))):
            with self.subTest(maximum=maximum, pages=pages):
                self.assertEqual(default_decode_graph_batches(maximum, pages), expected)
        for invalid in (0, -1, True, 2.0, "2", None):
            for values in ((invalid, 8), (8, invalid)):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    default_decode_graph_batches(*values)

    def test_shape_sizing_and_cpu_rejection_need_no_optional_imports(self):
        script = """
import sys
from types import SimpleNamespace
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.core.model_state import KVCacheSpec
from tierweave.inference.backends.flashinfer import default_decode_graph_batches, supports_auto
assert default_decode_graph_batches(9, 7) == (1, 2, 4, 7)
assert not supports_auto(KVCacheSpec('kv', 4, 128), object(),
                         SimpleNamespace(device=SimpleNamespace(type='cpu')))
assert not supports_auto(KVCacheSpec('kv', 4, 128), object(),
                         SimpleNamespace(device=SimpleNamespace(type='cuda')),
                         num_pages=1 << 30, page_size=2)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_optional_capacity_arguments_reject_invalid_values(self):
        operations = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        for invalid in (0, -1, True, 2.0, "2"):
            for bounds in ({"num_pages": invalid}, {"page_size": invalid},
                           {"max_batch_size": invalid}, {"max_seq_len": invalid}):
                with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                    supports_auto(KVCacheSpec("kv", 4, 128), object(), operations, **bounds)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class FlashInferAutoAdmissionTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.spec = KVCacheSpec("kv", 4, 128)
        self.operations = SimpleNamespace(device=torch.device("cuda:2"))

        class Wrapper:
            def __init__(self, workspace, kv_layout="NHD", use_cuda_graph=False,
                         paged_kv_indptr_buffer=None, paged_kv_indices_buffer=None,
                         paged_kv_last_page_len_buffer=None):
                raise AssertionError("probe instantiated a wrapper")

            def plan(self, *args, **kwargs):
                raise AssertionError("probe planned native work")

            def run(self, *args, **kwargs):
                raise AssertionError("probe ran native work")

        self.library = ModuleType("flashinfer")
        self.library.BatchDecodeWithPagedKVCacheWrapper = Wrapper
        self.library.BatchPrefillWithPagedKVCacheWrapper = Wrapper
        self.page = ModuleType("flashinfer.page")
        self.page.append_paged_kv_cache = mock.Mock(side_effect=AssertionError("probe appended KV"))
        stack = self.enterContext(ExitStack())
        stack.enter_context(mock.patch.dict(sys.modules, {"flashinfer": self.library, "flashinfer.page": self.page}))
        stack.enter_context(mock.patch.object(torch.version, "hip", None))
        self.available = stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
        self.capability = stack.enter_context(mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)))
        for name in ("empty", "zeros", "ones", "tensor", "arange", "full"):
            stack.enter_context(mock.patch.object(torch, name, side_effect=AssertionError("probe allocated a tensor")))

    def test_supported_geometry_uses_selected_device_without_allocating(self):
        for dimension in (64, 128, 256):
            for dtype in (self.torch.float16, self.torch.bfloat16):
                with self.subTest(dimension=dimension, dtype=dtype):
                    self.assertTrue(supports_auto(KVCacheSpec("kv", 4, dimension), dtype, self.operations))
        self.capability.assert_called_with(self.operations.device)
        self.page.append_paged_kv_cache.assert_not_called()

    def test_capacity_admission_preserves_the_int32_boundary(self):
        self.assertTrue(supports_auto(self.spec, self.torch.float16, self.operations,
                                      num_pages=(1 << 31) - 1, page_size=1, max_batch_size=1))
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations,
                                       num_pages=1 << 31, page_size=1, max_batch_size=1))
        self.assertTrue(supports_auto(self.spec, self.torch.float16, self.operations,
                                      num_pages=100000, page_size=1, max_batch_size=50000, max_seq_len=4096))
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations,
                                       num_pages=100000, page_size=1, max_batch_size=50000, max_seq_len=50001))

    def test_unknown_geometry_and_non_native_execution_are_not_selected(self):
        cases = ((KVCacheSpec("kv", 4, 96), self.torch.float16, self.operations),
                 (KVCacheSpec("kv", 4, 128, "custom.state"), self.torch.float16, self.operations),
                 (self.spec, self.torch.float32, self.operations),
                 (self.spec, self.torch.float16, SimpleNamespace(device=self.torch.device("cpu"))))
        for values in cases:
            with self.subTest(values=values):
                self.assertFalse(supports_auto(*values))
        self.capability.assert_not_called()
        self.available.return_value = False
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))
        self.available.return_value = True
        with mock.patch.object(self.torch.version, "hip", "6.0"):
            self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))

    def test_dtype_capability_limits_are_checked_before_optional_import(self):
        self.capability.return_value = (7, 5)
        self.assertTrue(supports_auto(self.spec, self.torch.float16, self.operations))
        self.assertFalse(supports_auto(self.spec, self.torch.bfloat16, self.operations))
        self.capability.return_value = (7, 0)
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))

    def test_missing_installation_or_required_public_api_is_not_selected(self):
        with mock.patch.dict(sys.modules, {"flashinfer": None}):
            self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))
        del self.library.BatchDecodeWithPagedKVCacheWrapper
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))
        self.library.BatchDecodeWithPagedKVCacheWrapper = type("MissingRun", (), {"plan": lambda self: None})
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))
        self.library.BatchDecodeWithPagedKVCacheWrapper = self.library.BatchPrefillWithPagedKVCacheWrapper
        self.page.append_paged_kv_cache = None
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))

    def test_known_loader_failures_and_unexpected_errors_are_distinct(self):
        original_import = builtins.__import__
        for failure in (ImportError("missing dependency"), OSError("missing native library"),
                        RuntimeError("unexpected initialization failure")):
            def importing(name, *args, **kwargs):
                if name == "flashinfer":
                    raise failure
                return original_import(name, *args, **kwargs)

            with self.subTest(failure=failure), mock.patch("builtins.__import__", side_effect=importing):
                if isinstance(failure, RuntimeError):
                    with self.assertRaisesRegex(RuntimeError, "unexpected initialization"):
                        supports_auto(self.spec, self.torch.float16, self.operations)
                else:
                    self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))
        self.capability.side_effect = RuntimeError("device probe failed")
        with self.assertRaisesRegex(RuntimeError, "device probe failed"):
            supports_auto(self.spec, self.torch.float16, self.operations)

    def test_default_graph_selection_requires_explicit_native_graph_interface(self):
        class OlderWrapper:
            def __init__(self, workspace, kv_layout="NHD", **kwargs):
                raise AssertionError("probe instantiated a wrapper")

            plan = self.library.BatchDecodeWithPagedKVCacheWrapper.plan
            run = self.library.BatchDecodeWithPagedKVCacheWrapper.run

        self.library.BatchDecodeWithPagedKVCacheWrapper = OlderWrapper
        self.assertFalse(supports_auto(self.spec, self.torch.float16, self.operations))


if __name__ == "__main__":
    unittest.main()
