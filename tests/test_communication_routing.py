"""Borrowed routing selections preserve stream flags and first-order adjoints.

CPU test providers exercise the adapter contract; they do not execute DeepEP.
"""
from contextlib import ExitStack
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.communication.contracts import CommunicationConditions, CommunicationImplementation
from tierweave.communication.registry import register_communication_implementation


def _dispatch(bound, tensor, indices=None, gates=None, *, handle=None):
    from tierweave.communication.collectives.moe_routing import _dispatch as execute
    return execute(bound, tensor, indices, gates, handle=handle)


def _combine(bound, tensor, handle, *, gates=None):
    from tierweave.communication.collectives.moe_routing import _combine as execute
    return execute(bound, tensor, handle, gates=gates)


for _operation, _execute in (("dispatch", _dispatch), ("combine", _combine)):
    register_communication_implementation(CommunicationImplementation(
        name=f"test.routing.{_operation}", operation=_operation, provider="test.cpu",
        conditions=(CommunicationConditions("nccl", ("cpu",), ("float32",), async_modes=(False,)),),
        semantics=f"tierweave.routing.expanded_{_operation}.v1", differentiable=True,
        completion="calling_stream_joined"), _execute)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CommunicationRoutingTests(unittest.TestCase):
    def bind(self):
        from tierweave.communication.collectives.moe_routing import bind_deep_ep
        group, runtime, calls = object(), object(), []

        def dispatch(tensor, indices=None, gates=None, **kwargs):
            calls.append(("dispatch", kwargs))
            handle = kwargs.get("handle", SimpleNamespace(num_sms=4))
            return tensor.clone(), None, None if gates is None else gates.clone(), handle, None

        def combine(tensor, handle, **kwargs):
            calls.append(("combine", kwargs))
            return tensor.clone(), kwargs.get("topk_weights"), None

        buffer = SimpleNamespace(group=group, runtime=runtime, dispatch=dispatch, combine=combine)
        with ExitStack() as stack:
            stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))
            stack.enter_context(patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]))
            stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
            bound = bind_deep_ep(buffer, group_spec=GroupSpec("ep", "module", (0, 1)),
                num_experts=4, max_tokens_per_rank=8, expert_alignment=16,
                implementations={name: f"test.routing.{name}" for name in ("dispatch", "combine")})
        return bound, calls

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
