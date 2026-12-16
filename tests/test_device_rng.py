"""Prepared random-stream operations preserve native replay and device binding."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.runtime.backends.rng import prepare_rng, selected_default_generators


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class PreparedRNGTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch

    def test_cpu_preparation_keeps_direct_callbacks_and_native_fork(self):
        native_context = object()
        get_state, set_state = Mock(), Mock()
        fork = Mock(return_value=native_context)
        # No CUDA namespace is provided: even resolving CPU callbacks must not
        # consult CUDA availability, device inventory, or current streams.
        torch_module = SimpleNamespace(
            device=self.torch.device, get_rng_state=get_state, set_rng_state=set_state,
            random=SimpleNamespace(fork_rng=fork),
        )
        rng = prepare_rng("cpu", torch_module=torch_module)
        self.assertIs(rng.get_cpu_state, get_state)
        self.assertIs(rng.set_cpu_state, set_state)
        self.assertIsNone(rng.get_device_state)
        self.assertIsNone(rng.set_device_state)
        get_state.assert_not_called()
        set_state.assert_not_called()
        fork.assert_not_called()
        self.assertIs(rng.fork(), native_context)
        fork.assert_called_once_with(devices=())

    def test_explicit_cuda_preparation_binds_one_device_without_probing_it(self):
        get_device, set_device, fork = Mock(), Mock(), Mock()
        cuda = SimpleNamespace(get_rng_state=get_device, set_rng_state=set_device)
        torch_module = SimpleNamespace(
            device=self.torch.device, get_rng_state=Mock(), set_rng_state=Mock(),
            cuda=cuda, random=SimpleNamespace(fork_rng=fork),
        )
        rng = prepare_rng("cuda:2", torch_module=torch_module)
        get_device.assert_not_called()
        set_device.assert_not_called()
        fork.assert_not_called()
        rng.get_device_state()
        snapshot = object()
        rng.set_device_state(snapshot)
        rng.fork()
        get_device.assert_called_once_with(self.torch.device("cuda:2"))
        set_device.assert_called_once_with(snapshot, device=self.torch.device("cuda:2"))
        fork.assert_called_once_with(devices=(2,))

    def test_explicit_ordinals_cannot_select_another_device_or_current_stream(self):
        from tierweave.runtime.backends.device import prepare_device_operations
        from tierweave.runtime.backends.torch import TorchBackend
        from tierweave.runtime.weights import WeightStore
        from tierweave.training.checkpointing.states import RNGState

        cuda = self.torch.cuda
        with patch.object(cuda, "current_device", side_effect=AssertionError("Unexpected current device")), \
                patch.object(cuda, "is_available", side_effect=AssertionError("Unexpected CUDA probe")):
            for index in (128, 255, 256, 257):
                for bind in (prepare_device_operations, prepare_rng, WeightStore, TorchBackend):
                    with self.subTest(index=index, bind=bind), self.assertRaises(ValueError):
                        bind(f"cuda:{index}")
                for item in (index, f"cuda:{index}"):
                    with self.subTest(item=item), self.assertRaises(ValueError):
                        RNGState(cuda_devices=[item])
            self.assertEqual(prepare_rng("cuda:3").device.index, 3)
            self.assertEqual(RNGState(cuda_devices=[2]).descriptor().as_dict()["layout"]["cuda_devices"],
                             ["cuda:2"])

    def test_execution_checks_visible_devices_before_allocating_streams(self):
        from tierweave.runtime.backends.torch import TorchBackend

        cuda = self.torch.cuda
        with patch.object(cuda, "is_available", return_value=True), patch.object(cuda, "device_count", return_value=2):
            with self.assertRaisesRegex(ValueError, "out of range"):
                TorchBackend("cuda:2")

    def test_default_generator_alias_lookup_tracks_later_initialization(self):
        torch = self.torch
        device, generator = torch.device("cuda:0"), object()
        with patch.object(torch.cuda, "default_generators", ()):
            self.assertEqual(selected_default_generators((device,)), ())
        with patch.object(torch.cuda, "default_generators", (generator,)):
            self.assertEqual(selected_default_generators((device,)), (generator,))

    def test_cuda_replay_restores_both_callers_streams_on_exception_when_available(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        rng = prepare_rng(torch.device("cuda", torch.cuda.current_device()))
        initial_cpu, initial_device = rng.get_cpu_state(), rng.get_device_state()
        self.addCleanup(rng.set_cpu_state, initial_cpu)
        self.addCleanup(rng.set_device_state, initial_device)
        expected_cpu, expected_device = torch.rand(4), torch.rand(4, device=rng.device)
        current_cpu, current_device = rng.get_cpu_state(), rng.get_device_state()
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            with rng.fork():
                rng.set_cpu_state(initial_cpu)
                rng.set_device_state(initial_device)
                torch.testing.assert_close(torch.rand(4), expected_cpu, rtol=0, atol=0)
                torch.testing.assert_close(torch.rand(4, device=rng.device), expected_device, rtol=0, atol=0)
                raise RuntimeError("replay failed")
        torch.testing.assert_close(rng.get_cpu_state(), current_cpu, rtol=0, atol=0)
        torch.testing.assert_close(rng.get_device_state(), current_device, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
