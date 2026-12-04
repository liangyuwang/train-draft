"""Observed group-local ranks cannot be overridden by declared global ranks."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from tierweave.communication import bind_communication
from tierweave.core.communication import GroupSpec


def _provider(rank=0):
    return SimpleNamespace(
        get_backend=lambda group: "gloo",
        get_process_group_ranks=lambda group: [2, 5],
        get_rank=Mock(return_value=rank),
        ReduceOp=SimpleNamespace(SUM="sum"), all_reduce=Mock(),
    )


class CommunicationBindingRankTests(unittest.TestCase):
    def test_explicit_global_rank_must_match_observed_group_local_rank(self):
        group = object()
        for local_rank, global_rank in enumerate((2, 5)):
            provider = _provider(local_rank)
            for declared_members in (None, GroupSpec("tp", "tp", (2, 5))):
                with self.subTest(local_rank=local_rank, group_spec=declared_members):
                    bound = bind_communication(group, dist_module=provider, group_spec=declared_members,
                                               global_rank=global_rank, operations=())
                    self.assertEqual((bound.local_rank, bound.global_rank), (local_rank, global_rank))
                    provider.get_rank.assert_called_with(group)
                    with self.assertRaisesRegex(ValueError, "global_rank.*observed"):
                        bind_communication(group, dist_module=provider, group_spec=declared_members,
                                           global_rank=7 - global_rank, operations=())
            provider.all_reduce.assert_not_called()

    def test_invalid_observations_cannot_be_replaced_with_zero_or_explicit_rank(self):
        for rank in (-1, 2, 5, True, False, 0.0, "0", None, object()):
            for global_rank in (None, 2, 5):
                with self.subTest(rank=rank, global_rank=global_rank):
                    provider = _provider(rank)
                    with self.assertRaisesRegex(ValueError, "observed.*local rank"):
                        bind_communication(object(), dist_module=provider,
                                           global_rank=global_rank, operations=())
                    provider.all_reduce.assert_not_called()

    def test_missing_observer_requires_explicit_valid_global_rank(self):
        provider = _provider()
        del provider.get_rank
        with self.assertRaisesRegex(ValueError, "global_rank.*required"):
            bind_communication(object(), dist_module=provider, operations=())
        bound = bind_communication(object(), dist_module=provider, global_rank=5, operations=())
        self.assertEqual((bound.local_rank, bound.global_rank), (1, 5))
        for global_rank in (-1, 0, 1, True, False, 2.0, "2"):
            with self.subTest(global_rank=global_rank), self.assertRaisesRegex(ValueError, "global_rank.*belong"):
                bind_communication(object(), dist_module=provider, global_rank=global_rank, operations=())

    def test_rank_query_failure_is_not_hidden_by_explicit_metadata(self):
        provider = _provider()
        provider.get_rank.side_effect = RuntimeError("rank query failed")
        for global_rank in (None, 2):
            with self.subTest(global_rank=global_rank), self.assertRaisesRegex(RuntimeError, "rank query failed"):
                bind_communication(object(), dist_module=provider, global_rank=global_rank, operations=())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
    def test_reference_reduce_scatter_uses_observed_rank_for_noncontiguous_members(self):
        import torch

        for local_rank, global_rank in enumerate((2, 5)):
            for explicit in (None, global_rank):
                with self.subTest(local_rank=local_rank, explicit=explicit):
                    provider = _provider(local_rank)
                    provider.all_reduce.side_effect = lambda tensor, **kwargs: tensor.mul_(2)
                    bound = bind_communication(object(), dist_module=provider, global_rank=explicit,
                        operations=("reduce_scatter",),
                        implementations={"reduce_scatter": "torch_all_reduce_slice"})
                    values = torch.arange(12, dtype=torch.float32).reshape(4, 3)
                    original = values.clone()
                    output = torch.empty(2, 3)
                    bound.reduce_scatter_tensor(output, values)
                    torch.testing.assert_close(output, original[local_rank * 2:(local_rank + 1) * 2] * 2)
                    torch.testing.assert_close(values, original)
                    provider.all_reduce.assert_called_once()


if __name__ == "__main__":
    unittest.main()
