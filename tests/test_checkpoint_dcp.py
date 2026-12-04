"""DCP-native tensor persistence with lossless rank-local state-tree staging."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tierweave.training.checkpointing.contracts import CheckpointError
from tierweave.training.checkpointing import dcp_backend


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class DCPBackendTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-dcp-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def assert_tree_equal(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        if isinstance(expected, self.torch.Tensor):
            self.torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_tree_equal(actual[key], expected[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_tree_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def write_raw(self, record):
        import torch.distributed.checkpoint as dcp

        dcp.save({"rank_state": {"rank_00000": record}}, checkpoint_id=self.root)

    def test_native_tensor_slots_preserve_container_types_and_unusual_keys(self):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata

        torch = self.torch
        payload = {"a.b": {"empty": {}, "array": torch.arange(12).reshape(3, 4).T},
                   "tuple": (torch.tensor(4.), (), []), "list": [{}, [1, True, None]],
                   "": {"0": "scalar"}, "empty_tensor": torch.empty(0, 2)}
        dcp_backend.save(self.root, payload, rank=0)
        metadata = dcp.FileSystemReader(self.root).read_metadata()
        native = [item for item in metadata.state_dict_metadata.values()
                  if isinstance(item, TensorStorageMetadata)]
        self.assertEqual(len(native), 3)
        self.assertTrue(all(key.startswith("rank_state.rank_00000.") for key in metadata.state_dict_metadata))
        staging = dcp_backend.prepare_load(self.root, rank=0)
        restored = dcp_backend.load(staging)
        self.assert_tree_equal(restored, payload)
        self.assertNotEqual(restored["a.b"]["array"].data_ptr(), payload["a.b"]["array"].data_ptr())

    def test_saved_metadata_controls_shapes_and_retains_extra_saved_keys(self):
        payload = {"unexpected_saved_key": self.torch.ones(9, 7), "empty": {}, "tuple": (3, 4)}
        dcp_backend.save(self.root, payload, rank=0)
        staged = dcp_backend.prepare_load(self.root, rank=0)
        self.assertEqual(staged.state["rank_state"]["rank_00000"]["tensors"]["00000000"].shape, (9, 7))
        self.assert_tree_equal(dcp_backend.load(staged), payload)

    def test_scalar_only_empty_containers_and_root_tensor_roundtrip(self):
        for index, payload in enumerate(({}, {"tuple": (), "list": [], "value": 7}, self.torch.arange(3))):
            directory = self.root / str(index)
            dcp_backend.save(directory, payload, rank=0)
            self.assert_tree_equal(dcp_backend.load(dcp_backend.prepare_load(directory, rank=0)), payload)

    def test_missing_rank_and_unexpected_metadata_fields_rejected_during_preparation(self):
        dcp_backend.save(self.root, {"value": 2}, rank=0)
        with self.assertRaisesRegex(ValueError, "rank state"):
            dcp_backend.prepare_load(self.root, rank=1)
        self.write_raw({"structure": json.dumps(["scalar", 1]), "unexpected": self.torch.ones(2)})
        with self.assertRaisesRegex(ValueError, "unexpected rank-state"):
            dcp_backend.prepare_load(self.root, rank=0)

    def test_unreferenced_slots_and_invalid_structure_rejected_after_staged_load(self):
        self.write_raw({"structure": json.dumps(["dict", []]),
                        "tensors": {"00000000": self.torch.ones(2)}})
        with self.assertRaisesRegex(CheckpointError, "unreferenced"):
            dcp_backend.load(dcp_backend.prepare_load(self.root, rank=0))
        self.write_raw({"structure": json.dumps(["dict", [["x", ["scalar", 1]], ["x", ["scalar", 2]]]])})
        with self.assertRaisesRegex(CheckpointError, "dictionary entry"):
            dcp_backend.load(dcp_backend.prepare_load(self.root, rank=0))

    def test_sparse_tensor_rejected_by_coordinated_save_planner(self):
        with self.assertRaisesRegex(CheckpointError, "dense strided"):
            dcp_backend.save(self.root, {"value": self.torch.ones(2, 3).to_sparse()}, rank=0)

    def test_dcp_base_exception_is_normalized_but_keyboard_interrupt_propagates(self):
        import torch.distributed.checkpoint as dcp

        with patch.object(dcp, "save", side_effect=dcp.CheckpointException("test failure", {})):
            with self.assertRaisesRegex(CheckpointError, "DCP save failed"):
                dcp_backend.save(self.root, {}, rank=0)
        with patch.object(dcp, "save", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                dcp_backend.save(self.root, {}, rank=0)


if __name__ == "__main__":
    unittest.main()
