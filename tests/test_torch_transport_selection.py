"""Metadata transport choices stay inert; concrete placement is setup-only."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.communication.backends.torch_distributed import (
    default_group_backend, describe_group_backend, group_device, require_nccl_device, transport_device,
    validate_group_backend,
)
from tierweave.communication.binding import bind_communication


class TorchTransportSelectionTests(unittest.TestCase):
    def test_metadata_helpers_share_catalogue_records_without_tensor_imports(self):
        source = """
import sys
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('Metadata imported tensor runtime: ' + fullname)
sys.meta_path.insert(0, NoTorch())
from tierweave.communication import list_group_benchmarks
from tierweave.communication.backends.torch_distributed import default_group_backend, describe_group_backend
from tierweave.communication.registry import list_communication_backends
records = {info.name: info for info in list_communication_backends()}
for device, backend in (('cpu', 'gloo'), ('cuda', 'nccl')):
    assert default_group_backend(device) == backend
    assert describe_group_backend(backend) is records[backend]
    assert describe_group_backend(backend).devices == (device,)
assert list_group_benchmarks()
assert 'torch' not in sys.modules and 'tierweave.benchmarking' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-c", source],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_choices_do_not_silently_fall_back_to_cpu_or_gloo(self):
        for value in (None, "", "unknown", [], "cuda:0"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    default_group_backend(value)
                with self.assertRaises(ValueError):
                    describe_group_backend(value)
                with patch.dict("sys.modules", {"torch": None}), self.assertRaises(ValueError):
                    group_device(value)

    def test_collective_registration_rejects_unknown_group_backends(self):
        from tierweave.communication.collectives import common

        with patch.object(common, "register_communication_implementation") as register:
            with self.assertRaisesRegex(ValueError, "Unsupported PyTorch communication backend"):
                common.register("unknown_reduce", "reduce", self.fail, backends=("gloo", "unknown"))
            register.assert_not_called()

    def test_cpu_group_device_does_not_inspect_an_accelerator(self):
        device = object()
        torch = SimpleNamespace(device=Mock(return_value=device))
        self.assertIs(group_device("gloo", torch_module=torch), device)
        torch.device.assert_called_once_with("cpu")

    def test_cuda_group_device_preserves_current_explicit_index_without_switching(self):
        device = object()
        torch = SimpleNamespace(device=Mock(return_value=device),
            cuda=SimpleNamespace(current_device=Mock(return_value=3), set_device=Mock()))
        self.assertIs(group_device("nccl", torch_module=torch), device)
        torch.cuda.current_device.assert_called_once_with()
        torch.cuda.set_device.assert_not_called()
        torch.device.assert_called_once_with("cuda", 3)

    def test_transport_scratch_respects_group_binding_and_endpoint_placement(self):
        first, other = (SimpleNamespace(type="cuda", index=index) for index in (1, 2))
        handle = SimpleNamespace(bound_device_id=first)
        with patch.dict("sys.modules", {"torch": None}):
            self.assertEqual(transport_device(object(), "gloo", other), "cpu")
            self.assertIs(transport_device(handle, "nccl", first), first)
            with self.assertRaisesRegex(ValueError, "bound device"):
                transport_device(handle, "nccl", other)
            with self.assertRaisesRegex(ValueError, "CUDA"):
                transport_device(handle, "nccl", SimpleNamespace(type="cpu"))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                transport_device(handle, "unknown", other)
        dist = SimpleNamespace(get_backend=lambda _: "nccl")
        with patch("tierweave.communication.backends.torch_distributed.distributed", return_value=dist), \
                patch("tierweave.communication.backends.torch_distributed.group_device", return_value=other):
            with self.assertRaisesRegex(ValueError, "bound device"):
                require_nccl_device(handle, "Invocations")

    def test_availability_is_probed_only_by_explicit_native_validation(self):
        dist = SimpleNamespace(is_nccl_available=Mock(return_value=False),
                               is_gloo_available=Mock(return_value=True))
        with patch.dict("sys.modules", {"torch": None}):
            self.assertEqual(describe_group_backend("nccl").devices, ("cuda",))
            self.assertEqual(default_group_backend("cuda"), "nccl")
        dist.is_nccl_available.assert_not_called()
        self.assertEqual(validate_group_backend("GLOO", dist_module=dist), "gloo")
        dist.is_gloo_available.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            validate_group_backend("nccl", dist_module=dist)
        dist.is_nccl_available.assert_called_once_with()

    def test_binding_rejects_unsupported_transport_before_resolving_operations(self):
        provider = SimpleNamespace(get_backend=lambda group: "unknown",
                                   get_process_group_ranks=Mock(), get_rank=Mock())
        with patch("tierweave.communication.binding.resolve_communication_implementation",
                   side_effect=AssertionError("Unsupported group reached implementation selection")), \
                self.assertRaisesRegex(ValueError, "Unsupported PyTorch communication backend"):
            bind_communication(object(), dist_module=provider)
        provider.get_process_group_ranks.assert_not_called()
        provider.get_rank.assert_not_called()


if __name__ == "__main__":
    unittest.main()
