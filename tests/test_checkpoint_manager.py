"""Durable publication and write-free admission for generic training state."""
import importlib.util
from copy import deepcopy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from tierweave.training.checkpointing import (
    CheckpointError, CheckpointManager, MappingState, RNGState, StateDescriptor, StatefulState,
)
from tierweave.training.checkpointing import dcp_backend, filesystem
from tierweave.training.checkpointing.contracts import clone_state, validate_state_tree
from tests.checkpoint_fixtures import read_payload


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class CheckpointManagerTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-checkpoint-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manager = CheckpointManager(self.root)
        self.values = {"step": 0, "momentum": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
        self.provider = MappingState(self.values)
        self.states = {"app": self.provider}
        self.compatibility = {"model": "test", "schedule": {"lr": .02}}

    def save(self, step=0, **kwargs):
        return self.manager.save(step=step, states=self.states, compatibility=self.compatibility, **kwargs)

    def load(self, **kwargs):
        return self.manager.load(states=self.states, expected_compatibility=self.compatibility, **kwargs)

    def save_changed_payload(self, update):
        """Inject validly persisted damage after the manager's save validation."""
        original = dcp_backend.save

        def changed(directory, payload, **kwargs):
            payload = deepcopy(payload)
            update(payload)
            return original(directory, payload, **kwargs)

        with patch.object(dcp_backend, "save", changed):
            return self.save()

    def test_named_states_roundtrip_metadata_and_original_mapping_identity(self):
        from torch.distributed.checkpoint import FileSystemReader
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata

        saved = self.save(metadata={"tokens": 120, "labels": ["reference"]})
        tensor = self.values["momentum"].clone()
        self.values["momentum"].zero_()
        self.values["step"] = 99
        info = self.load()
        self.assertEqual((info.step, info.path), (0, saved))
        self.assertEqual(info.metadata["tokens"], 120)
        with self.assertRaises(TypeError):
            info.metadata["tokens"] = 0
        self.assertIs(self.provider.mapping, self.values)
        self.torch.testing.assert_close(self.values["momentum"], tensor, rtol=0, atol=0)
        self.assertEqual(self.values["step"], 0)
        payload = read_payload(saved)
        self.assertEqual(set(payload["states"]["app"]["descriptor"]), {"kind", "version", "logical", "layout"})
        self.assertNotIn("rank", payload["states"]["app"]["descriptor"]["logical"])
        self.assertTrue((saved / "data/.metadata").is_file())
        self.assertTrue(list((saved / "data").glob("*.distcp")))
        self.assertFalse(list(saved.glob("rank_*.pt")))
        storage = FileSystemReader(saved / "data").read_metadata().state_dict_metadata
        self.assertTrue(any(isinstance(item, TensorStorageMetadata) and tuple(item.size) == (2, 3)
                            for item in storage.values()))

    def test_partial_dcp_write_preserves_latest_and_allows_retry(self):
        from torch.distributed.checkpoint import FileSystemWriter

        self.save()
        previous = (self.root / "latest.json").read_bytes()

        def fail(writer, plan, planner):
            directory = self.root / "step_00000001/data"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "interrupted.distcp").write_bytes(b"partial data")
            raise OSError("injected write failure")

        with patch.object(FileSystemWriter, "write_data", fail), self.assertRaisesRegex(CheckpointError, "injected write"):
            self.save(1)
        self.assertEqual((self.root / "latest.json").read_bytes(), previous)
        self.assertFalse((self.root / "step_00000001/manifest.json").exists())
        self.assertEqual(self.load().step, 0)
        self.save(1)
        self.assertEqual(self.load().step, 1)

    def test_latest_publication_failure_keeps_previous_generation_loadable(self):
        self.save()
        previous = (self.root / "latest.json").read_bytes()
        original = filesystem.os.replace

        def fail(source, destination):
            if Path(destination).name == "latest.json":
                raise OSError("latest publication failed")
            original(source, destination)

        with patch.object(filesystem.os, "replace", side_effect=fail), self.assertRaisesRegex(CheckpointError, "latest publication"):
            self.save(1)
        self.assertEqual((self.root / "latest.json").read_bytes(), previous)
        self.assertEqual(self.load().step, 0)
        self.assertEqual(self.load(path=self.root / "step_00000001").step, 1)

    def test_published_generation_is_never_overwritten(self):
        self.save()
        directory = self.root / "step_00000000"
        before = {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(CheckpointError, "already published"):
            self.save()
        after = {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*") if path.is_file()}
        self.assertEqual(after, before)

    def test_linked_retry_destinations_cannot_change_a_published_step(self):
        self.addCleanup(self.manager.close)
        saved = self.save()
        expected = self.values["momentum"].clone()
        previous = (self.root / "latest.json").read_bytes()
        source = next((saved / "data").glob("*.distcp"))
        missing = self.root / "missing"
        links = ((".", saved / "data", "directory"), ("data", saved / "data", "directory"),
                 ("data", missing, "directory"), ("manifest.json", missing, "file"),
                 (f"data/{source.name}", source, "file"), (f"data/{source.name}", source, "hardlink"))
        for step, (name, destination, kind) in enumerate(links, 1):
            with self.subTest(name=name, destination=destination, kind=kind):
                target = self.root / filesystem.step_name(step) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if kind == "hardlink":
                    target.hardlink_to(destination)
                else:
                    target.symlink_to(destination, target_is_directory=kind == "directory")
                self.values["momentum"].fill_(99)
                for save in (self.manager.save, self.manager.async_save):
                    with self.assertRaisesRegex(CheckpointError, "link"):
                        save(step=step, states=self.states, compatibility=self.compatibility)
                self.assertEqual((self.root / "latest.json").read_bytes(), previous)
                self.assertEqual(self.load().step, 0)
                self.torch.testing.assert_close(self.values["momentum"], expected, rtol=0, atol=0)

    def test_checksum_compatibility_registry_and_pointer_reject_before_apply(self):
        self.save()
        with patch.object(self.provider, "load_state_dict", side_effect=AssertionError("unexpected write")):
            with self.assertRaisesRegex(CheckpointError, "compatibility"):
                self.manager.load(states=self.states, expected_compatibility={"wrong": True})
            with self.assertRaisesRegex(CheckpointError, "registry"):
                self.manager.load(states={"renamed": self.provider}, expected_compatibility=self.compatibility)
            data_directory = self.root / "step_00000000/data"
            for path in (next(data_directory.glob("*.distcp")), data_directory / ".metadata"):
                original = path.read_bytes()
                path.write_bytes(original[:len(original) // 2])
                with self.subTest(file=path.name), self.assertRaisesRegex(CheckpointError, "checksum"):
                    self.load()
                path.write_bytes(original)
            latest = filesystem.read_json(self.root / "latest.json")
            latest["checkpoint"] = "../other"
            filesystem.write_json(self.root / "latest.json", latest)
            with self.assertRaisesRegex(CheckpointError, "pointer"):
                self.load()

    def test_logical_and_physical_contracts_are_checked_independently(self):
        self.save()
        original = self.provider.descriptor()
        for changed, message in ((StateDescriptor(original.kind, 1, {"schema": "different"}, {}), "logical state"),
                                 (StateDescriptor(original.kind, 1, original.logical, {"placement": "different"}), "physical layout")):
            with self.subTest(message=message), patch.object(self.provider, "descriptor", return_value=changed), \
                 patch.object(self.provider, "load_state_dict", side_effect=AssertionError("unexpected write")), \
                 self.assertRaisesRegex(CheckpointError, message):
                self.load()

    def test_late_provider_validation_failure_does_not_restore_earlier_provider(self):
        other = {"counter": 1}
        second = MappingState(other)
        self.states["z_late"] = second
        self.save_changed_payload(lambda payload: payload["states"]["z_late"]["state"].update(unexpected=1))
        self.values["step"], other["counter"] = 99, 99
        with self.assertRaisesRegex(CheckpointError, "mapping keys"):
            self.load()
        self.assertEqual((self.values["step"], other["counter"]), (99, 99))

    def test_step_validation_and_distributed_validation_precede_all_writes(self):
        def validate_step(step, state):
            if state["step"] != step:
                raise ValueError("step mismatch")

        provider = MappingState(self.values, step_validator=validate_step)
        self.states = {"app": provider}
        with self.assertRaisesRegex(CheckpointError, "step mismatch"):
            self.save(1)
        provider.validate_distributed_state_dict = lambda state: None
        self.save()
        self.values["step"] = 99
        with patch.object(provider, "validate_distributed_state_dict", side_effect=ValueError("replica mismatch")), \
             patch.object(provider, "load_state_dict", side_effect=AssertionError("unexpected write")), \
             self.assertRaisesRegex(CheckpointError, "replica mismatch"):
            self.load()

    def test_rng_restores_after_other_participants_even_if_its_name_sorts_first(self):
        torch = self.torch
        cpu_state, python_state = torch.get_rng_state(), random.getstate()
        self.addCleanup(torch.set_rng_state, cpu_state)
        self.addCleanup(random.setstate, python_state)

        class Consumer:
            def state_dict(self):
                return {"value": 1}

            def load_state_dict(self, state):
                torch.rand(20)
                random.random()

        self.states = {"a_rng": RNGState(), "z_consumer": StatefulState(
            Consumer(), kind="consumer", validator=lambda state: None)}
        self.save()
        expected = torch.rand(6), random.random()
        self.load()
        torch.testing.assert_close(torch.rand(6), expected[0], rtol=0, atol=0)
        self.assertEqual(random.random(), expected[1])

    def test_invalid_state_and_metadata_are_rejected_before_filesystem_writes(self):
        for value in (object(), {1: "bad-key"}, float("nan")):
            with self.subTest(value=type(value)), patch.object(dcp_backend, "save", side_effect=AssertionError("write")):
                self.values["step"] = value
                with self.assertRaises(CheckpointError):
                    self.save()
        self.values["step"] = 0
        with self.assertRaisesRegex(CheckpointError, "finite"):
            self.save(metadata={"loss": float("nan")})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_dcp_read_failure_does_not_apply_any_provider(self):
        from torch.distributed.checkpoint import FileSystemReader

        self.save()
        self.values["step"] = 99
        before = self.values["momentum"].clone()
        with patch.object(FileSystemReader, "read_data", side_effect=OSError("injected read failure")), \
             patch.object(self.provider, "load_state_dict", side_effect=AssertionError("unexpected write")), \
             self.assertRaisesRegex(CheckpointError, "injected read"):
            self.load()
        self.assertEqual(self.values["step"], 99)
        self.torch.testing.assert_close(self.values["momentum"], before, rtol=0, atol=0)
        self.assertEqual(self.load().step, 0)

    def test_dcp_preserves_container_structure_and_literal_tensor_keys(self):
        values = {"empty_dict": {}, "empty_list": [], "empty_tuple": (),
                  "mixed": (None, [True, 2, 3.5, {"a.b": self.torch.arange(3)}]),
                  "a": {"b": self.torch.arange(4)}, "a.b": self.torch.arange(10).reshape(2, 5).T}
        expected = deepcopy(values)
        self.states = {"structured": MappingState(values)}
        self.save()
        for key in values:
            values[key] = "overwritten"
        self.load()
        self.assertEqual(values["empty_dict"], {})
        self.assertEqual(values["empty_list"], [])
        self.assertEqual(values["empty_tuple"], ())
        self.assertIsInstance(values["mixed"], tuple)
        self.assertIsInstance(values["mixed"][1], list)
        self.assertEqual(values["mixed"][0], None)
        self.assertEqual(values["mixed"][1][:3], [True, 2, 3.5])
        for actual, wanted in ((values["mixed"][1][3]["a.b"], expected["mixed"][1][3]["a.b"]),
                               (values["a"]["b"], expected["a"]["b"]),
                               (values["a.b"], expected["a.b"])):
            self.torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    def test_state_tree_snapshots_do_not_alias_tensors_and_reject_cycles(self):
        tensor = self.torch.ones(3, requires_grad=True)
        saved = clone_state({"values": [tensor]})
        self.assertNotEqual(saved["values"][0].data_ptr(), tensor.data_ptr())
        self.assertFalse(saved["values"][0].requires_grad)
        validate_state_tree(saved)
        cycle = []
        cycle.append(cycle)
        with self.assertRaisesRegex(ValueError, "cycles"):
            validate_state_tree(cycle)


if __name__ == "__main__":
    unittest.main()
