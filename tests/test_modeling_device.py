"""Model kernel preparation follows concrete operands, including after a device move."""
from contextlib import ExitStack, nullcontext
import importlib.util
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.modeling.backends.device import (
    complete_before_release, device_capability, kernel_device, module_initialization,
)


class ArchitectureTests(unittest.TestCase):
    def test_production_imports_and_cpu_execution_need_no_gpu_or_benchmark_dependencies(self):
        # A fresh interpreter also catches imports masked by test discovery.
        source = """
            from importlib import import_module
            from importlib.util import find_spec
            from pathlib import Path
            import sys
            from unittest.mock import Mock

            from scripts.check_structure import CUDA_LIBRARIES

            blocked = {"torch", *CUDA_LIBRARIES}

            class Guard:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.partition(".")[0] in blocked or fullname == "tierweave.benchmarking":
                        raise AssertionError("Unexpected import of " + fullname)

            guard = Guard()
            sys.meta_path.insert(0, guard)
            for path in sorted(Path("tierweave").rglob("*.py")):
                if "benchmarking" not in path.parts:
                    import_module(".".join(path.with_suffix("").parts).removesuffix(".__init__"))

            # Exclude PyTorch's own installation-specific imports.
            sys.meta_path.remove(guard)
            if find_spec("torch") is None:
                sys.exit(0)
            import torch
            blocked.remove("torch")
            sys.meta_path.insert(0, guard)
            from tierweave.inference import InferenceEngine, gpt_adapter
            from tierweave.modeling.gpt import GPTConfig, build_gpt
            from tierweave.training.adapters import gpt_invocations

            cuda = Mock()
            for name in ("is_available", "device_count", "current_device", "get_device_capability",
                         "get_device_properties", "is_bf16_supported", "current_stream", "synchronize", "_lazy_init"):
                probe = getattr(cuda, name)
                probe.side_effect = AssertionError("CPU execution called torch.cuda." + name)
                setattr(torch.cuda, name, probe)
            model = build_gpt(GPTConfig(vocab_size=16, max_seq_len=4, hidden_size=8, num_heads=2, num_layers=1))
            tokens = torch.tensor([[1, 2]], device="cpu")
            gpt_invocations(model)
            model(tokens).sum().backward()
            with InferenceEngine(gpt_adapter(model.eval()), device="cpu", num_pages=2, page_size=2) as engine:
                engine.create("cpu")
                engine.prefill(("cpu",), tokens)
            assert not cuda.mock_calls, cuda.mock_calls
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_parallel_initialization_and_cleanup_use_only_the_bound_device(self):
        calls = []
        target = SimpleNamespace(type="cuda", index=3)
        torch = SimpleNamespace(device=lambda _: nullcontext(),
                                random=SimpleNamespace(fork_rng=Mock(side_effect=lambda **_: nullcontext())))
        with module_initialization(torch), ExitStack() as stack:
            torch.random.fork_rng.assert_called_once_with(devices=[])
            complete_before_release(stack, torch, SimpleNamespace(type="cpu"))
        torch.cuda = SimpleNamespace(synchronize=lambda device: calls.append(device))
        with module_initialization(torch, target), ExitStack() as stack:
            torch.random.fork_rng.assert_called_with(devices=[3])
            stack.callback(calls.append, "release")
            complete_before_release(stack, torch, target)
            self.assertFalse(calls)
        self.assertEqual(calls, [target, "release"])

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
