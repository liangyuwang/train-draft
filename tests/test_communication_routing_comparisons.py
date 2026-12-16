"""Expanded routing references and CPU adapter checks. No native DeepEP kernels run here."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tierweave import communication
from tierweave.benchmarking import get_benchmark
from tierweave.communication import catalog
from tierweave.communication.collectives.moe_routing import _routing_inputs
from tierweave.communication.group_inputs import _Inputs
from tierweave.core.communication import GroupSpec


def _cpu_case(op, buffer=None):
    import torch

    plan = _routing_inputs(op, rows=3, columns=128, dtype="bfloat16",
                           experts_per_rank=3, top_k=2, expert_alignment=4)
    ctx = _Inputs("test_cpu.deep_ep." + op, None, torch.device("cpu"), 0, 1, None, 0, "bfloat16", False, buffer)
    ctx.spec = GroupSpec("ep", "ep", (0,))
    ctx.gather = lambda value: [value]
    return plan, ctx


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
@patch.dict(catalog._implementations)
class RoutingComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load builtins before isolating the substitute registrations.
        communication.list_communication_implementations()

    def test_dispatch_labels_identify_each_source_token_slot_and_adjoint(self):
        import torch

        dispatch = get_benchmark(communication, "communication.dispatch")
        settings = dict(rows=3, columns=128, experts_per_rank=2, top_k=3, expert_alignment=4, size=2)
        outputs = [dispatch.reference_outputs(rank=rank, **settings) for rank in range(2)]
        labels = torch.cat([item["gate_gradient"] for item in outputs]).flatten()
        gradients = torch.cat([item["input_gradient"] for item in outputs])
        self.assertEqual(labels.unique().numel(), 18)
        self.assertEqual(labels.dtype, torch.float64)
        for rank, item in enumerate(outputs):
            selected = [(token, slot) for expert in range(rank * 2, rank * 2 + 2)
                        for token in range(6) for slot in range(3) if (token + slot) % 4 == expert]
            torch.testing.assert_close(item["weights"], torch.stack([labels[t * 3 + s] for t, s in selected]))
            torch.testing.assert_close(item["output"] * 3, torch.stack([gradients[t] for t, _ in selected]))
        combine = get_benchmark(communication, "communication.combine")
        combined = [combine.reference_outputs(rank=rank, **settings) for rank in range(2)]
        for item, result in zip(outputs, combined, strict=True):
            self.assertEqual(result["output"].shape, (3, 128))
            self.assertEqual(result["input_gradient"].shape, item["output"].shape)
        with self.assertRaises(ValueError):
            dispatch.reference_outputs(rank=0, **dict(settings, top_k=5))

    def test_buffer_admission_checks_world_identity_liveness_and_capacity_before_dispatch(self):
        import torch.distributed as dist
        from tests.test_deep_ep_moe import _Buffer, _substitutes

        buffer = _Buffer()
        plan, ctx = _cpu_case("dispatch", buffer)
        world = object()
        with (_substitutes(buffer), patch.object(dist, "group", SimpleNamespace(WORLD=world)),
              patch.object(buffer, "get_buffer_size_hint", return_value=101) as hint):
            ctx.group = object()
            self.assertIn("process group", plan.prepare(ctx))
            ctx.group = world
            runtime, buffer.runtime = buffer.runtime, None
            self.assertIn("live", plan.prepare(ctx))
            hint.assert_not_called()
            buffer.runtime = runtime
            self.assertIn("capacity", plan.prepare(ctx))
            hint.assert_called_once_with(world, 3, 128, num_topk=2, use_fp8_dispatch=False,
                                         allow_hybrid_mode=True, allow_multiple_reduction=True)
            for invalid in (None, -1, float("nan"), True):
                hint.return_value = invalid
                with self.assertRaisesRegex(RuntimeError, "invalid BF16 buffer capacity"):
                    plan.prepare(ctx)
            hint.side_effect = TypeError("unexpected native API")
            with self.assertRaisesRegex(RuntimeError, "failed to determine"):
                plan.prepare(ctx)
            self.assertEqual(buffer.calls, [])

    def test_borrowed_buffer_handles_padding_and_separates_combine_setup(self):
        import torch
        from tests.test_deep_ep_moe import _Buffer, _substitutes

        for op in ("dispatch", "combine"):
            plan, ctx = _cpu_case(op)
            buffer = _Buffer()
            with (self.subTest(op=op), _substitutes(buffer),
                  patch.object(buffer, "combine", wraps=buffer.combine) as combine):
                self.assertIn("caller-owned", plan.prepare(ctx))
                ctx.buffer = buffer
                trial = plan.prepare(ctx)
                self.assertEqual(buffer.calls, [])
                trial.start()
                self.assertEqual(buffer.calls, [] if op == "dispatch" else ["dispatch"])
                expected = plan.reference(ctx)
                torch.testing.assert_close(plan.functional(ctx).run(), expected)
                for _ in range(2):
                    with torch.no_grad():
                        ctx.restore()
                        trial.reset()
                    torch.testing.assert_close(trial.observe(trial.run()), expected)
                    ctx.check_inputs()
                if op == "dispatch":
                    # The substitute deliberately returns NaN gates in the two padding rows per expert.
                    gradient = combine.call_args.kwargs["topk_weights"].view(3, 4)
                    self.assertEqual(gradient[:, 2:].count_nonzero().item(), 0)
                trial.close()
                self.assertIsNotNone(buffer.runtime)
                pair = ["dispatch", "combine"] if op == "dispatch" else ["combine", "dispatch"]
                self.assertEqual(buffer.calls[-4:], pair * 2)

    def test_derived_inputs_are_checked_and_restored_between_calls(self):
        import torch
        from tests.test_deep_ep_moe import _Buffer, _substitutes

        for op, index in (("dispatch", 1), ("dispatch", 2), ("combine", 0)):
            buffer = _Buffer()
            plan, ctx = _cpu_case(op, buffer)
            original = getattr(buffer, op)

            def overwrite(*args, **kwargs):
                result = original(*args, **kwargs)
                args[index].zero_()
                return result

            with self.subTest(op=op, index=index), _substitutes(buffer):
                trial = plan.prepare(ctx)
                trial.start()
                expected = plan.reference(ctx)
                with patch.object(buffer, op, overwrite):
                    torch.testing.assert_close(trial.observe(trial.run()), expected)
                    with self.assertRaisesRegex(ValueError, "read-only input"):
                        ctx.check_inputs()
                with torch.no_grad():
                    ctx.restore()
                ctx.check_inputs()
                torch.testing.assert_close(trial.observe(trial.run()), expected)
                trial.close()
