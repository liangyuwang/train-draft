"""Generic application and RNG checkpoint participants preserve their owners."""
from copy import deepcopy
import importlib.util
import io
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.training.checkpointing.states import MappingState, RNGState, StatefulState


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class CheckpointStateTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        cpu_state, python_state = torch.get_rng_state(), random.getstate()
        self.addCleanup(torch.set_rng_state, cpu_state)
        self.addCleanup(random.setstate, python_state)

    def test_mapping_snapshot_is_independent_and_restore_preserves_mapping(self):
        torch = self.torch
        mapping = {"epoch": 2, "nested": {"indices": [1, 3], "tensor": torch.arange(4.)}}
        provider = MappingState(mapping, schema="data.cursor")
        descriptor = provider.descriptor().as_dict()
        snapshot = provider.state_dict()
        mapping["epoch"] = 7
        mapping["nested"]["indices"].append(9)
        mapping["nested"]["tensor"].add_(10)
        self.assertEqual(snapshot["epoch"], 2)
        self.assertEqual(snapshot["nested"]["indices"], [1, 3])
        torch.testing.assert_close(snapshot["nested"]["tensor"], torch.arange(4.))
        self.assertEqual(provider.descriptor().as_dict(), descriptor)
        provider.load_state_dict(snapshot)
        self.assertIs(provider.mapping, mapping)
        self.assertEqual(mapping["epoch"], 2)
        snapshot["nested"]["tensor"].zero_()
        torch.testing.assert_close(mapping["nested"]["tensor"], torch.arange(4.))

    def test_mapping_keys_and_semantics_validate_before_mutation(self):
        mapping = {"consumed_tokens": 32}

        def validate(state):
            if type(state["consumed_tokens"]) is not int or state["consumed_tokens"] < 0:
                raise ValueError("tokens must be a nonnegative integer")

        provider = MappingState(mapping, validator=validate)
        for invalid in ({"tokens": 32}, {"consumed_tokens": -1}, {"consumed_tokens": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                provider.load_state_dict(invalid)
            self.assertEqual(mapping, {"consumed_tokens": 32})
        mapping["new_key"] = 1
        with self.assertRaisesRegex(ValueError, "keys"):
            provider.state_dict()
        with self.assertRaisesRegex(ValueError, "keys"):
            provider.load_state_dict({"consumed_tokens": 1})
        self.assertEqual(mapping, {"consumed_tokens": 32, "new_key": 1})

    def test_step_validator_receives_saved_state_without_changing_live_progress(self):
        mapping = {"step": 3}

        def validate_step(step, state):
            if state["step"] != step:
                raise ValueError("progress step differs")

        provider = MappingState(mapping, step_validator=validate_step)
        provider.validate_checkpoint_step(3, {"step": 3})
        with self.assertRaisesRegex(ValueError, "progress step"):
            provider.validate_checkpoint_step(4, {"step": 3})
        with self.assertRaises(ValueError):
            provider.validate_checkpoint_step(True, {"step": 1})
        self.assertEqual(mapping, {"step": 3})

    def test_stateful_adapter_requires_explicit_validation_and_isolates_payload(self):
        torch = self.torch
        state = {"count": 2, "history": torch.arange(3.)}
        loaded = []
        wrapped = SimpleNamespace(state_dict=lambda: state, load_state_dict=loaded.append)

        def validate(value):
            if set(value) != {"count", "history"} or type(value["count"]) is not int or value["count"] < 0:
                raise ValueError("invalid scheduler state")

        provider = StatefulState(wrapped, kind="scheduler", validator=validate,
                                 logical={"recipe": "cosine.v1"}, layout={"state_device": "cpu"})
        snapshot = provider.state_dict()
        state["history"].fill_(9)
        torch.testing.assert_close(snapshot["history"], torch.arange(3.))
        with self.assertRaisesRegex(ValueError, "scheduler"):
            provider.load_state_dict({"count": -1, "history": torch.ones(3)})
        self.assertEqual(loaded, [])
        provider.load_state_dict(snapshot)
        snapshot["history"].zero_()
        torch.testing.assert_close(loaded[0]["history"], torch.arange(3.))
        with self.assertRaisesRegex(TypeError, "validator"):
            StatefulState(wrapped, kind="scheduler", validator=None)
        with self.assertRaises(TypeError):
            StatefulState(object(), kind="scheduler", validator=validate)

    def test_stateful_step_validation_is_explicit(self):
        callback = Mock()
        provider = StatefulState(SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda _: None),
            kind="extra", validator=lambda _: None, step_validator=callback)
        value = {"updates": 7}
        provider.validate_checkpoint_step(9, value)
        callback.assert_called_once_with(9, value)

    def test_mapping_rejects_nonserializable_payload(self):
        for value in (object(), float("nan"), {2: "bad"}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                MappingState({"value": value}).state_dict()

    def test_rng_roundtrip_restores_cpu_python_and_arbitrary_named_streams(self):
        torch = self.torch
        torch.manual_seed(3)
        random.seed(5)
        generators = {"data": torch.Generator().manual_seed(7), "augmentation": torch.Generator().manual_seed(11)}
        provider = RNGState(generators)
        self.assertEqual(provider.restore_priority, 100)
        snapshot = provider.state_dict()
        expected = (torch.rand(4), random.random(),
                    {name: torch.rand(4, generator=generator) for name, generator in generators.items()})
        provider.load_state_dict(snapshot)
        torch.testing.assert_close(torch.rand(4), expected[0], rtol=0, atol=0)
        self.assertEqual(random.random(), expected[1])
        for name, generator in generators.items():
            torch.testing.assert_close(torch.rand(4, generator=generator), expected[2][name], rtol=0, atol=0)
        self.assertEqual(set(snapshot["generators"]), {"data", "augmentation"})

    def test_rng_validation_never_changes_live_streams_even_on_late_failure(self):
        torch = self.torch
        generator = torch.Generator().manual_seed(19)
        provider = RNGState({"sampler": generator})
        snapshot = provider.state_dict()
        before = (torch.get_rng_state(), generator.get_state(), random.getstate())
        provider.validate_state_dict(snapshot)
        invalid = deepcopy(snapshot)
        invalid["python"] = (3, (1,), None)
        with self.assertRaises((TypeError, ValueError)):
            provider.load_state_dict(invalid)
        torch.testing.assert_close(torch.get_rng_state(), before[0], rtol=0, atol=0)
        torch.testing.assert_close(generator.get_state(), before[1], rtol=0, atol=0)
        self.assertEqual(random.getstate(), before[2])

    def test_rng_cpu_only_does_not_query_or_initialize_cuda(self):
        torch = self.torch
        with patch.object(torch.cuda, "current_device", side_effect=AssertionError("unexpected CUDA")), \
             patch.object(torch.cuda, "device_count", side_effect=AssertionError("unexpected CUDA")), \
             patch.object(torch.cuda, "get_rng_state", side_effect=AssertionError("unexpected CUDA")), \
             patch.object(torch.cuda, "set_rng_state", side_effect=AssertionError("unexpected CUDA")):
            provider = RNGState({"stream": torch.Generator().manual_seed(9)})
            saved = provider.state_dict()
            provider.validate_state_dict(saved)
            provider.load_state_dict(saved)

    def test_rng_declared_streams_and_byte_formats_are_strict(self):
        torch = self.torch
        provider = RNGState({"sample": torch.Generator()})
        original = provider.state_dict()
        for field, replacement in (("torch_cpu", torch.ones(3)), ("torch_cpu", torch.ones(1, dtype=torch.uint8)),
                                   ("generators", {}), ("torch_cuda", {"0": original["torch_cpu"]})):
            value = deepcopy(original)
            value[field] = replacement
            with self.subTest(field=field), self.assertRaises((TypeError, ValueError, RuntimeError)):
                provider.validate_state_dict(value)
        with self.assertRaises(ValueError):
            RNGState({"a": torch.default_generator})
        generator = torch.Generator()
        with self.assertRaises(ValueError):
            RNGState({"a": generator, "b": generator})
        for devices in (("cpu",), ("cuda:0", "cuda:0")):
            with self.assertRaises(ValueError):
                RNGState(cuda_devices=devices)

    def test_rng_python_is_optional_and_state_is_weights_only_serializable(self):
        torch = self.torch
        provider = RNGState(include_python=False)
        saved = provider.state_dict()
        before = random.getstate()
        with io.BytesIO() as stream:
            torch.save(saved, stream)
            stream.seek(0)
            restored = torch.load(stream, weights_only=True)
        provider.load_state_dict(restored)
        self.assertEqual(random.getstate(), before)
        self.assertIsNone(restored["python"])
        invalid = dict(restored, python=before)
        with self.assertRaises(ValueError):
            provider.load_state_dict(invalid)

    def test_rng_device_indexes_are_physical_not_logical_identity(self):
        first = RNGState(cuda_devices=("cuda:0",)).descriptor().as_dict()
        second = RNGState(cuda_devices=("cuda:2",)).descriptor().as_dict()
        self.assertEqual(first["logical"], second["logical"])
        self.assertNotEqual(first["layout"], second["layout"])

    def test_cuda_rng_roundtrip_when_available(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        device = torch.device("cuda", torch.cuda.current_device())
        initial = torch.cuda.get_rng_state(device)
        self.addCleanup(torch.cuda.set_rng_state, initial, device)
        generator = torch.Generator(device=device).manual_seed(17)
        provider = RNGState({"sampling": generator}, cuda_devices=(device,))
        snapshot = provider.state_dict()
        expected_default = torch.rand(4, device=device)
        expected_named = torch.rand(4, device=device, generator=generator)
        provider.load_state_dict(snapshot)
        torch.testing.assert_close(torch.rand(4, device=device), expected_default, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4, device=device, generator=generator), expected_named, rtol=0, atol=0)
        alias = RNGState({"default": torch.cuda.default_generators[device.index]}, cuda_devices=(device,))
        with self.assertRaisesRegex(ValueError, "distinct"):
            alias.state_dict()


if __name__ == "__main__":
    unittest.main()
