"""Rank-local kernel selections cannot silently change a distributed protocol."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.engine.communication import _CommunicationOperations


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CommunicationSelectionAgreementTests(unittest.TestCase):
    def test_different_implementation_choices_reject_before_certification(self):
        engine = _CommunicationOperations()
        engine._mesh = SimpleNamespace(world_size=2)
        engine.store = SimpleNamespace(rank=0)
        engine.version = 0
        engine.communicator = SimpleNamespace(selection_signature=(("world", "torch_all_reduce"),))
        engine._communication_offer_snapshot = None
        engine._communication_concurrency = None
        engine._communication_offer = lambda: (False, "test")
        engine._coalescing_offer = lambda settings: (False, "disabled", ())
        cached = SimpleNamespace(certified_version=None, coalescing_resolved=False,
                                 template=SimpleNamespace(coalescing_settings=("off", 8, 1048576)))

        def gather(output, packet, group):
            self.assertEqual(packet[12], expected)
            other = list(packet)
            other[0] = 1
            other[12] = (("world", "another_all_reduce"),)
            output[:] = [packet, tuple(other)]

        with patch("torch.distributed.get_backend", return_value="gloo"), \
             patch("torch.distributed.get_world_size", return_value=2), \
             patch("torch.distributed.all_gather_object", side_effect=gather), \
             patch.object(engine, "_certify_pipeline", side_effect=AssertionError("late agreement")):
            for digest in (None, bytes(32)):
                engine.communicator.selection_digest = digest
                expected = digest if digest is not None else engine.communicator.selection_signature
                with self.assertRaisesRegex(ValueError, "communication implementation selections"):
                    engine._select_distributed_plan(cached, "default", 1, object(), None)


if __name__ == "__main__":
    unittest.main()
