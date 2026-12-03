"""CPU integration coverage for packed compute views and logical optimizer units.

The fixture uses ordinary linear projections, independently of MoE backends.
It exercises planned storage, both activation policies, both gradient paths,
and checkpoint restoration while keeping every optimizer parameter two-dimensional.
"""
from copy import deepcopy
import importlib.util
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _projection_module():
    import torch
    from tierweave.core.parameter_layout import ParameterPack, get_parameter_view

    class ParallelProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(3, 3, bias=False)
            self.second = torch.nn.Linear(3, 3, bias=False)
            self.output = torch.nn.Linear(3, 3, bias=False)

        def parameter_layouts(self):
            return (ParameterPack.from_shapes(
                "projections", (("first.weight", (3, 3)), ("second.weight", (3, 3))),
                (2, 3, 3), permutation=(1, 2, 0), alignment_bytes=16,
            ),)

        def _fallback_pack(self):
            return torch.cat((self.first.weight, self.second.weight), dim=0)

        def forward(self, value):
            packed = get_parameter_view(self, "projections")
            weight = (self._fallback_pack() if packed is None
                      else packed.permute(2, 0, 1).reshape(6, 3))
            first, second = torch.nn.functional.linear(value, weight).chunk(2, dim=-1)
            return self.output(torch.tanh(first) * torch.sigmoid(second))

        def reference(self, value):
            return self.output(torch.tanh(self.first(value)) * torch.sigmoid(self.second(value)))

    return ParallelProjection()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class ParameterLayoutTrainingTests(unittest.TestCase):
    @staticmethod
    def _bound_block(module, policy):
        """Construct one actual packed lease, including shared module aliases."""
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock

        identities, names, tensors = {}, {}, {}
        for name, parameter in module.named_parameters(remove_duplicate=False):
            key = identities.setdefault(id(parameter), f"block.{name}")
            names[name] = key
            tensors.setdefault(key, parameter.detach().clone())
        block = FunctionalBlock(module, names, activation_policy=policy)
        for layout in block.parameter_layouts:
            physical = torch.cat([tensors[key].reshape(-1) for key in layout.keys])
            for member in layout.members:
                tensors[member.key] = physical.narrow(
                    0, member.offset_elements, member.numel,
                ).view(member.shape)
        lease = SimpleNamespace(tensors=tensors, version=0, released=False,
                                parameter_layouts=block.parameter_layouts)
        return block, lease

    def test_direct_execution_keeps_the_unplanned_fallback(self):
        import torch
        from tierweave.core.parameter_layout import get_parameter_view

        torch.manual_seed(901)
        module = _projection_module()
        value = torch.randn(4, 3)
        with patch.object(module, "_fallback_pack", wraps=module._fallback_pack) as packing:
            actual = module(value)
        self.assertEqual(packing.call_count, 1)
        self.assertIsNone(get_parameter_view(module, "projections"))
        torch.testing.assert_close(actual, module.reference(value))

    def test_functional_lease_without_layout_metadata_keeps_fallback_gradients(self):
        import torch
        from tierweave.core.parameter_layout import get_parameter_view

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                module = _projection_module()
                reference = deepcopy(module)
                block, lease = self._bound_block(module, policy)
                lease.parameter_layouts = ()
                value = torch.randn(4, 3)
                expected = reference.reference(value)
                expected_gradients = torch.autograd.grad(expected.sum(), tuple(reference.parameters()))
                gradients = {}
                sink = SimpleNamespace(parameter_version=lambda _: 0,
                                       accumulate=lambda key, gradient: gradients.__setitem__(key, gradient))
                with patch.object(module, "_fallback_pack", wraps=module._fallback_pack) as packing:
                    record = block.forward(value, lease, 0)
                    block.backward(record, torch.ones_like(record.output), lease, sink)
                self.assertEqual(packing.call_count, 1 if policy == "retain" else 2)
                torch.testing.assert_close(record.output, expected)
                for (name, _), expected_gradient in zip(reference.named_parameters(), expected_gradients):
                    torch.testing.assert_close(gradients[f"block.{name}"], expected_gradient)
                self.assertIsNone(get_parameter_view(module, "projections"))
                record.release()

    def test_shared_child_uses_one_pack_and_legacy_sink_receives_each_logical_gradient(self):
        import torch
        from tierweave.core.parameter_layout import get_parameter_view

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                torch.manual_seed(903)
                child = _projection_module()
                module = torch.nn.Sequential(child, child)
                reference = deepcopy(child)
                block, lease = self._bound_block(module, policy)
                self.assertEqual(len(block.parameter_layouts), 1)
                self.assertEqual(len(block.parameter_keys), 3)
                value = torch.randn(4, 3)
                reference_input = value.clone().requires_grad_()
                expected = reference.reference(reference.reference(reference_input))
                expected_gradients = torch.autograd.grad(
                    expected.sum(), (reference_input, *reference.parameters()),
                )
                contributions = {}

                def accumulate(key, gradient):
                    self.assertNotIn(key, contributions)
                    contributions[key] = gradient.detach().clone()

                sink = SimpleNamespace(parameter_version=lambda _: 0, accumulate=accumulate)
                with patch.object(child, "_fallback_pack", side_effect=AssertionError("Unexpected packing")):
                    record = block.forward(value, lease, 0)
                    input_gradient = block.backward(record, torch.ones_like(record.output), lease, sink)
                torch.testing.assert_close(record.output, expected)
                torch.testing.assert_close(input_gradient, expected_gradients[0])
                self.assertEqual(set(contributions), set(block.parameter_keys))
                for (name, _), gradient in zip(reference.named_parameters(), expected_gradients[1:]):
                    torch.testing.assert_close(contributions[f"block.0.{name}"], gradient)
                self.assertIs(module[0], module[1])
                self.assertIsNone(get_parameter_view(child, "projections"))
                record.release()

    def test_changed_declaration_rejected_and_failed_forward_clears_context(self):
        import torch
        from tierweave.core.parameter_layout import get_parameter_view

        module = _projection_module()
        block, lease = self._bound_block(module, "retain")
        value = torch.randn(4, 3)
        original_parameters = dict(module.named_parameters())

        def fail_inside_call(_):
            self.assertIsNotNone(get_parameter_view(module, "projections"))
            raise RuntimeError("fixture forward failure")

        with patch.object(module, "forward", side_effect=fail_inside_call):
            with self.assertRaisesRegex(RuntimeError, "fixture forward failure"):
                block.forward(value, lease, 0)
        self.assertIsNone(get_parameter_view(module, "projections"))
        for name, parameter in module.named_parameters():
            self.assertIs(parameter, original_parameters[name])

        record = block.forward(value, lease, 0)
        with patch.object(module, "parameter_layouts", return_value=()):
            with self.assertRaisesRegex(RuntimeError, "declarations changed"):
                block.backward(record, torch.ones_like(record.output), lease,
                               SimpleNamespace(parameter_version=lambda _: 0))
        self.assertFalse(record.consumed)
        self.assertIsNone(get_parameter_view(module, "projections"))

    def test_planned_training_preserves_logical_updates_without_forward_packing(self):
        for residency, policy, gradient_where, algorithm in product(
            ("resident", "streamed"), ("retain", "recompute"),
            ("device", "cpu"), ("adamw", "muon"),
        ):
            with self.subTest(residency=residency, policy=policy,
                              gradients=gradient_where, optimizer=algorithm):
                self._training_case(residency, policy, gradient_where, algorithm)

    def test_streamed_alignment_is_independent_of_parameter_registration_order(self):
        factory = _projection_module

        def ungrouped_first():
            module = factory()
            # The planner can place the physical pack first, even when a
            # module's ordinary parameter iteration visits a 36-byte matrix
            # first. Every transfer slot must still honor its 16-byte alignment.
            module._modules = {"output": module.output, "first": module.first, "second": module.second}
            return module

        with patch(f"{__name__}._projection_module", side_effect=ungrouped_first):
            for policy, gradients in product(("retain", "recompute"), ("device", "cpu")):
                with self.subTest(policy=policy, gradients=gradients):
                    self._training_case("streamed", policy, gradients, "adamw")

    def test_phase_registration_rejects_partial_changed_and_mutated_layouts(self):
        import torch
        from tierweave.core import GroupSpec
        from tierweave.core.parameter_layout import ParameterPack
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.planning.buckets import plan_bucket_layout
        from tierweave.training.state.layout import ParameterLayoutSpec

        module = _projection_module()
        block, lease = self._bound_block(module, "recompute")
        settings = OptimizerConfig(kind="adamw", lr=0.01)
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.RESIDENT, optimizer=settings)
                 for key in lease.tensors}
        declarations = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "world", dtype="float32", residency="resident",
            state_names=("first_moment", "second_moment"),
        ) for key, value in lease.tensors.items())
        plan = plan_bucket_layout(
            declarations, (GroupSpec("world", "world", (0,)),), rank_stages={0: 0},
            bucket_target_bytes=128, parameter_layouts=block.parameter_layouts,
        )
        store = ParameterStore.from_plan(plan, specs, lease.tensors, device="cpu", max_pinned_bytes=1 << 20)
        try:
            with TorchBackend("cpu", cpu_workers=2) as backend:
                call = Invocation("projection", block)
                engine = TrainingEngine(store, (call,), Executor(backend))
                partial = tuple(Invocation(name, FunctionalBlock(
                    getattr(module, name), {"weight": f"block.{name}.weight"},
                )) for name in ("first", "second", "output"))
                with self.assertRaisesRegex(ValueError, "whole and unchanged"):
                    engine.register_phase("partial", partial)

                other = deepcopy(module)
                changed = ParameterPack.from_shapes(
                    "projections", (("first.weight", (3, 3)), ("second.weight", (3, 3))),
                    (2, 3, 3), alignment_bytes=16,
                )
                with patch.object(other, "parameter_layouts", return_value=(changed,)):
                    changed_block = FunctionalBlock(other, block.parameter_names)
                    with self.assertRaisesRegex(ValueError, "whole and unchanged"):
                        engine.register_phase("changed", (Invocation("projection", changed_block),))

                with patch.object(module, "parameter_layouts", return_value=()):
                    with self.assertRaisesRegex(RuntimeError, "declarations changed"):
                        engine.register_phase("mutated", (call,))
                for target in (store, store.weights):
                    with self.subTest(target=type(target).__name__):
                        with patch.object(target, "parameter_layouts", ()):
                            with self.assertRaisesRegex(ValueError, "setup changed"):
                                engine.register_phase("metadata_changed", (call,))

                # Rejections neither reserve a phase name nor damage the
                # original plan's physical views or training admission.
                engine.register_phase("partial", (call,))
                with patch.object(module, "_fallback_pack", side_effect=AssertionError("Unexpected packing")):
                    result = engine.train_step(
                        (Microbatch(torch.randn(2, 3), torch.randn(2, 3)),),
                        lambda output, target: (output - target).square().sum(), phase="partial",
                    )
                self.assertEqual(result.version, 1)
        finally:
            store.close()

    def _training_case(self, residency, policy, gradient_where, algorithm):
        import torch
        from tierweave.core import GroupSpec
        from tierweave.core.parameter_layout import get_parameter_view
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import (
            EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine,
        )
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.optimizers import get_optimizer
        from tierweave.training.planning.buckets import plan_bucket_layout
        from tierweave.training.state.layout import ParameterLayoutSpec

        torch.manual_seed(902)
        module = _projection_module()
        reference = deepcopy(module)
        names = {name: f"block.{name}" for name, _ in module.named_parameters()}
        initial = {names[name]: parameter.detach().clone()
                   for name, parameter in module.named_parameters()}
        settings = OptimizerConfig(kind=algorithm, lr=0.012, weight_decay=0.03,
                                   orthogonal_dtype="float32")
        implementation = get_optimizer(settings)
        module.to("meta")
        block = FunctionalBlock(module, names, activation_policy=policy)
        declarations = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "world", dtype="float32", residency=residency,
            state_names=implementation.plan(value.shape, settings).state_names,
            gradient_residency=gradient_where,
        ) for key, value in initial.items())
        plan = plan_bucket_layout(
            declarations, (GroupSpec("world", "world", (0,)),), rank_stages={0: 0},
            bucket_target_bytes=128, parameter_layouts=block.parameter_layouts,
        )
        specs = {key: ParameterSpec(
            key, dtype="float32", residency=Residency(residency), optimizer=settings,
            gradient_residency=gradient_where,
        ) for key in initial}
        store = ParameterStore.from_plan(plan, specs, initial, device="cpu", max_pinned_bytes=1 << 20)
        optimizer = (torch.optim.AdamW(
            reference.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
            betas=(settings.beta1, settings.beta2), eps=settings.eps, foreach=False,
        ) if algorithm == "adamw" else None)
        reference_states = ({name: implementation.initial_state(parameter, settings)
                             for name, parameter in reference.named_parameters()}
                            if algorithm == "muon" else {})

        def loss(output, target):
            return (output - target).square().sum()

        try:
            self.assertEqual(set(store.entries), set(initial))
            self.assertEqual(tuple(block.parameter_layouts[0].keys),
                             ("block.first.weight", "block.second.weight"))
            with TorchBackend("cpu", cpu_workers=2) as backend:
                engine = TrainingEngine(
                    store, (Invocation("projection", block, activation_bytes=4096),), Executor(backend),
                    config=EngineConfig(prefetch_depth=1, optimizer_window=1, max_retained_bytes=1 << 16),
                )
                expected_retained = 0
                if residency == "streamed" and policy == "retain":
                    # Retained keys follow the plan's global order, where this
                    # pack is first; transient invocation slots use module order.
                    expected_retained = 108
                self.assertEqual(engine.retained_memory(2)["retained_weight_bytes"], expected_retained)
                addresses = {name: tensor.data_ptr() for name, tensor in store.arenas.items()}
                for step in (1, 2):
                    batches = [Microbatch(torch.randn(4, 3), torch.randn(4, 3)) for _ in range(2)]
                    reference.zero_grad(set_to_none=True)
                    expected_loss = 0.0
                    for batch in batches:
                        objective = loss(reference.reference(batch.input), batch.target) / 24
                        expected_loss += objective.detach().item()
                        objective.backward()
                    expected_gradients = {name: parameter.grad.detach().clone()
                                          for name, parameter in reference.named_parameters()}
                    if optimizer is not None:
                        optimizer.step()
                        expected_states = {
                            name: {"first_moment": optimizer.state[parameter]["exp_avg"],
                                   "second_moment": optimizer.state[parameter]["exp_avg_sq"]}
                            for name, parameter in reference.named_parameters()
                        }
                    else:
                        for name, parameter in reference.named_parameters():
                            direction, reference_states[name] = implementation.update_direction(
                                parameter.grad, reference_states[name], settings, step,
                            )
                            implementation.apply_master_(parameter, direction, settings)
                        expected_states = reference_states

                    # An accidentally missing context or stale lease cannot silently
                    # pass through the numerically correct, allocation-heavy fallback.
                    with patch.object(module, "_fallback_pack", side_effect=AssertionError(
                        "Planned execution must use its packed parameter view"
                    )):
                        result = engine.train_step(batches, loss, loss_scale=1 / 24)
                    self.assertEqual(result.version, step)
                    self.assertAlmostEqual(result.local_loss, expected_loss, places=5)
                    self.assertIsNone(get_parameter_view(module, "projections"))
                    for name, parameter in reference.named_parameters():
                        entry = store.entries[names[name]]
                        self.assertEqual(tuple(entry.master.shape), (3, 3))
                        self.assertEqual(tuple(entry.backing.shape), (3, 3))
                        torch.testing.assert_close(entry.master, parameter, rtol=3e-5, atol=3e-6)
                        torch.testing.assert_close(entry.backing, parameter, rtol=3e-5, atol=3e-6)
                        torch.testing.assert_close(entry.gradient, expected_gradients[name],
                                                   rtol=3e-5, atol=3e-6)
                        for state_name, expected in expected_states[name].items():
                            self.assertEqual(tuple(entry.optimizer_state[state_name].shape), (3, 3))
                            torch.testing.assert_close(entry.optimizer_state[state_name], expected,
                                                       rtol=3e-5, atol=3e-6)
                        self.assertEqual(entry.version, step)
                        self.assertEqual(entry.active_leases, 0)
                    store.weights.require_drained()
                    self.assertEqual(store.pool.active_leases, 0)
                    self.assertEqual(store.weights.device_pool.active_leases, 0)
                    self.assertEqual(addresses, {name: tensor.data_ptr() for name, tensor in store.arenas.items()})

                    if step == 1:
                        snapshot = store.state_dict()
                        self.assertEqual(set(snapshot["parameters"]), set(initial))
                        for entry in store.entries.values():
                            entry.master.add_(10)
                            entry.backing.zero_()
                            if entry.gpu_weight is not None:
                                entry.gpu_weight.zero_()
                            for state in entry.optimizer_state.values():
                                state.add_(7)
                        store.load_state_dict(snapshot)
                        self.assertEqual(addresses, {name: tensor.data_ptr()
                                                     for name, tensor in store.arenas.items()})
                        for key, entry in store.entries.items():
                            torch.testing.assert_close(entry.master, snapshot["parameters"][key]["master"])
                            torch.testing.assert_close(entry.backing, snapshot["parameters"][key]["backing"])
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
