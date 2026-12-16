"""Model kernel preparation follows concrete operands, including after a device move."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.modeling.backends.device import device_capability, kernel_device


class ArchitectureTests(unittest.TestCase):
    def test_explicit_device_reuses_architecture_but_current_selection_stays_dynamic(self):
        probe = Mock(side_effect=[(8, 0), (9, 0), (10, 0), (9, 0)])
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=probe))
        first, second = (SimpleNamespace(type="cuda", index=i) for i in (0, 1))
        for device, expected in ((first, (8, 0)), (second, (9, 0)), (first, (8, 0))):
            self.assertEqual(device_capability(torch, device), expected)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(device_capability(torch), (10, 0))
        self.assertEqual(device_capability(torch), (9, 0))
        torch.cuda.get_device_capability = Mock(return_value=(10, 0))
        self.assertEqual(device_capability(torch, first), (10, 0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_kernel_device_rejects_wrapped_ordinals_before_accessing_hardware(self):
        import torch

        with patch.object(torch.cuda, "current_device", side_effect=AssertionError("Unexpected CUDA probe")):
            for name in ("cuda:255", "cuda:256"):
                with self.assertRaises(ValueError):
                    kernel_device(torch, name)
            narrowed = SimpleNamespace(type="cuda", index=-2)
            with self.assertRaises(ValueError):
                kernel_device(SimpleNamespace(device=lambda value: value), narrowed)
            self.assertEqual(kernel_device(torch, "cuda:1"), torch.device("cuda:1"))
