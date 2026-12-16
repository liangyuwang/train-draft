"""Borrowed routing selections preserve stream flags and first-order adjoints.

CPU test providers exercise the adapter contract; they do not execute DeepEP.
"""
from contextlib import ExitStack
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.communication.backends.deep_ep import combine, dispatch
from tierweave.communication.collectives.moe_routing import bind_deep_ep
from tierweave.communication.contracts import CommunicationConditions, CommunicationImplementation
from tierweave.communication.registry import register_communication_implementation


for _operation, _execute in (("dispatch", dispatch), ("combine", combine)):
    register_communication_implementation(CommunicationImplementation(
        name=f"test.routing.{_operation}", operation=_operation, provider="test.cpu",
        conditions=(CommunicationConditions("nccl", ("cpu",), ("float32",), async_modes=(False,)),),
        semantics=f"tierweave.routing.expanded_{_operation}.v1", differentiable=True,
        completion="calling_stream_joined"), _execute)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CommunicationRoutingTests(unittest.TestCase):
    def bind(self, *, world=None, backend="nccl", ranks=(0, 1), rank=0):
        group = object() if world is None else None
        runtime, calls = object(), []

        def dispatch(tensor, indices=None, gates=None, **kwargs):
            calls.append(("dispatch", kwargs))
            handle = kwargs.get("handle", SimpleNamespace(num_sms=4))
            return tensor.clone(), None, None if gates is None else gates.clone(), handle, None

        def combine(tensor, handle, **kwargs):
            calls.append(("combine", kwargs))
            return tensor.clone(), kwargs.get("topk_weights"), None

        buffer = SimpleNamespace(group=group, runtime=runtime, dispatch=dispatch, combine=combine)
        with ExitStack() as stack:
            if world is not None:
                stack.enter_context(patch("torch.distributed.group", SimpleNamespace(WORLD=world)))
            stack.enter_context(patch("torch.distributed.get_backend", return_value=backend))
            stack.enter_context(patch("torch.distributed.get_process_group_ranks", return_value=ranks))
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
            bound = bind_deep_ep(buffer, group_spec=GroupSpec("ep", "module", (0, 1)),
                num_experts=4, max_tokens_per_rank=8, expert_alignment=16,
                implementations={name: f"test.routing.{name}" for name in ("dispatch", "combine")})
        return bound, calls

    def test_binding_rejects_incompatible_transport_rank_order_and_nonmember(self):
        for case in (dict(backend="gloo"), dict(ranks=(1, 0)), dict(rank=2)):
            with self.subTest(**case), self.assertRaisesRegex(ValueError, "declared NCCL process group"):
                self.bind(**case)

    def test_world_alias_lease_rejects_group_replacement_before_backward(self):
        import torch
        world = object()
        bound, calls = self.bind(world=world)
        self.assertIs(bound.group, world)
        self.assertIsNone(bound.buffer.group)
        received, _, _ = bound.dispatch(torch.randn(3, 4, requires_grad=True),
                                        torch.zeros(3, 2, dtype=torch.int64), torch.ones(3, 2))
        bound.buffer.group = world
        with self.assertRaisesRegex(RuntimeError, "destroyed or rebound"):
            received.sum().backward()
        self.assertEqual([name for name, _ in calls], ["dispatch"])

    def test_dispatch_combine_adjoints_and_synchronous_flags_are_preserved(self):
        import torch
        bound, calls = self.bind()
        x = torch.randn(3, 4, requires_grad=True)
        gates = torch.randn(3, 2, requires_grad=True)
        ids = torch.zeros(3, 2, dtype=torch.int64)
        original_signature = bound.signature
        from tierweave.communication import registry
        with patch.object(registry, "resolve_communication_implementation", side_effect=AssertionError("warm resolution")):
            received, weights, handle = bound.dispatch(x, ids, gates)
            output = bound.combine(received * 2, handle)
            (output.sum() + weights.square().sum()).backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 2))
        torch.testing.assert_close(gates.grad, gates.detach() * 2)
        self.assertEqual(bound.signature, original_signature)
        self.assertEqual([name for name, _ in calls], ["dispatch", "combine", "dispatch", "combine"])
        for _, kwargs in calls:
            self.assertFalse(kwargs["async_with_compute_stream"])
            self.assertFalse(kwargs["allocate_on_comm_stream"])
            self.assertFalse(kwargs["defer_epilogue"])
        self.assertTrue(calls[0][1]["do_cpu_sync"])
        self.assertEqual(calls[2][1]["num_sms"], 4)
        self.assertEqual(bound.describe()["ownership"], "borrowed")

    def test_rebound_buffer_and_invalid_payloads_are_rejected_before_dispatch(self):
        import torch
        bound, calls = self.bind()
        x, indices, gates = torch.randn(3, 4), torch.zeros(3, 2, dtype=torch.int64), torch.ones(3, 2)
        with self.assertRaises(ValueError):
            bound.dispatch(x, indices, gates.to(torch.bfloat16))
        with self.assertRaises(ValueError):
            bound.dispatch(torch.randn(9, 4), torch.zeros(9, 2, dtype=torch.int64), torch.ones(9, 2))
        bound.buffer.runtime = object()
        with self.assertRaisesRegex(RuntimeError, "destroyed or rebound"):
            bound.dispatch(x, indices, gates)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
