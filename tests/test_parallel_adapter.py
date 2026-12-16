"""Inert protocol binding checks; no distributed processes or kernels launched."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.core.graph import Lane, TaskContext
from tierweave.training.adapters import (
    FunctionalBlock, gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
)


class ModuleMetadata:
    def __init__(self, children=()):
        self.children = tuple(children)
        self.weight = SimpleNamespace(requires_grad=True)

    def named_modules(self):
        yield "", self
        for prefix, child in self.children:
            for name, module in child.named_modules():
                yield f"{prefix}.{name}" if name else prefix, module

    def modules(self):
        return (module for _, module in self.named_modules())

    def get_submodule(self, path):
        try:
            return dict(self.named_modules())[path]
        except KeyError as error:
            raise AttributeError(path) from error

    def named_parameters(self, remove_duplicate=True):
        if self.weight is not None:
            yield "weight", self.weight
        for prefix, child in self.children:
            for name, parameter in child.named_parameters(remove_duplicate=remove_duplicate):
                yield f"{prefix}.{name}", parameter

    def named_buffers(self):
        return iter(())


class ParallelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.handle = object()
        self.group = GroupSpec("module", "cp", (0, 1))
        self.members = {self.handle: self.group.ranks}
        torch = ModuleType("torch")
        distributed = ModuleType("torch.distributed")
        distributed.group = SimpleNamespace(WORLD=self.handle)
        distributed.GroupMember = SimpleNamespace(NON_GROUP_MEMBER=object())
        distributed.is_available = lambda: True
        distributed.is_initialized = lambda: True
        distributed.get_process_group_ranks = lambda handle: self.members[handle]
        distributed.get_rank = lambda: 0
        distributed.get_backend = lambda handle: "gloo"
        self.distributed = distributed
        torch.distributed = distributed
        self.modules = patch.dict(sys.modules, {"torch": torch, "torch.distributed": distributed})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def marked(self, *, signature="cp.v1;heads=2;layout=contiguous-sequence", group=None, process_group=None):
        module = ModuleMetadata()
        module.parallel_group = self.group if group is None else group
        module.parallel_process_group = process_group
        module.parallel_signature = signature
        return module

    def invocation(self, module=None, policy="recompute"):
        module = self.marked() if module is None else module
        return make_parallel_invocation_factory(self.group, self.handle)(
            "block0", module,
            {name: f"blocks.0.{name}" for name, _ in module.named_parameters()}, activation_policy=policy,
        )

    @staticmethod
    def context(call, phase):
        return TaskContext("step/phase", {}, None, lane=Lane.COMPUTE, communication_order=0,
                           fused=call.plan.contract(phase))

    def test_imports_remain_lazy_and_modeling_does_not_load_training(self):
        source = """
            import sys
            class NoTorch:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == 'torch' or fullname.startswith('torch.'):
                        raise AssertionError('Eager PyTorch import: ' + fullname)
            sys.meta_path.insert(0, NoTorch())
            import tierweave.modeling
            assert 'tierweave.training' not in sys.modules
            assert 'tierweave.runtime' not in sys.modules
            from tierweave.core import GroupSpec
            from tierweave.training.adapters import (
                make_parallel_invocation_factory, parallel_fused_implementations,
            )
            factory = make_parallel_invocation_factory(GroupSpec('module', 'cp', (0,)), None)
            assert callable(factory)
            class PureModule:
                def named_modules(self):
                    return (('', self),)
                def named_parameters(self, remove_duplicate=True):
                    return ()
                def named_buffers(self):
                    return ()
            for factory in (factory, make_parallel_invocation_factory()):
                call = factory('pure', PureModule(), {}, activation_policy='recompute')
                assert call.communication is None
            assert len(parallel_fused_implementations()) == 2
            assert 'torch' not in sys.modules
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_pure_modules_keep_the_existing_functional_path(self):
        call = self.invocation(ModuleMetadata(), policy="retain")
        self.assertIs(type(call.block), FunctionalBlock)
        self.assertIsNone(call.communication)
        self.assertEqual(call.block.parameter_names, {"weight": "blocks.0.weight"})
        self.assertEqual(call.activation_policy, "retain")

    def test_nested_parallel_modules_have_complete_stable_signatures(self):
        attention, mlp = self.marked(), self.marked(signature="ep.v1;experts=4;top_k=2")
        call = self.invocation(ModuleMetadata((("attention", attention), ("mlp", mlp))))
        self.assertEqual(call.communication.forward.signature, repr((
            ("attention", attention.parallel_signature), ("mlp", mlp.parallel_signature),
        )))
        self.assertEqual(call.communication.backward.signature, call.communication.forward.signature)
        for phase in ("forward", "backward"):
            contract = call.plan.contract(phase)
            self.assertEqual(contract.group, self.group.name)
            self.assertEqual(contract.ordering, "completion")
            self.assertIsNone(contract.launch_domain)
            self.assertIn("block0", contract.signature)

    def test_marker_and_native_binding_mismatches_fail_before_execution(self):
        different_group = GroupSpec("other", "cp", (0, 1))
        for group in (different_group, object()):
            with self.subTest(group=group), self.assertRaises((ValueError, TypeError)):
                self.invocation(self.marked(group=group))
        with self.assertRaises(ValueError):
            self.invocation(self.marked(signature=""))
        different_handle = object()
        self.members[different_handle] = self.group.ranks
        with self.assertRaisesRegex(ValueError, "handle differs"):
            self.invocation(self.marked(process_group=different_handle))
        # Explicit WORLD and the initialized default handle denote one binding.
        self.invocation(self.marked(process_group=None))
        self.invocation(self.marked(process_group=self.handle))

    def test_optional_group_resolves_distinct_execution_units_independently(self):
        other = GroupSpec("experts", "ep", (0, 1))
        other_handle = object()
        self.members[other_handle] = other.ranks
        cp = ModuleMetadata((("attention", self.marked()),))
        ep = ModuleMetadata((("mlp", self.marked(group=other, process_group=other_handle,
                                               signature="ep.v1;experts=4")),))
        plain = ModuleMetadata()
        model = ModuleMetadata((("cp", cp), ("ep", ep), ("plain", plain)))
        model.weight = None
        model.execution_blocks = lambda: model.children
        calls = gpt_invocations(model, invocation_factory=make_parallel_invocation_factory())
        self.assertEqual(tuple(call.id for call in calls), ("cp", "ep", "plain"))
        self.assertEqual(calls[0].communication.forward.group, "module")
        self.assertEqual(calls[1].communication.forward.group, "experts")
        self.assertIsNone(calls[2].communication)
        self.assertEqual({key for call in calls for key in call.block.parameter_keys},
                         {name for name, _ in model.named_parameters()})
        # A request to bind all communicating units to one group still rejects
        # a different explicit declaration instead of overriding it.
        with self.assertRaises(ValueError):
            gpt_invocations(model, invocation_factory=make_parallel_invocation_factory(self.group))

    def test_omitted_and_explicit_world_handle_constraints_are_distinct(self):
        other_handle = object()
        self.members[other_handle] = self.group.ranks
        module = self.marked(process_group=other_handle)
        for factory in (make_parallel_invocation_factory(),
                        make_parallel_invocation_factory(self.group),
                        make_parallel_invocation_factory(process_group=other_handle),
                        make_parallel_invocation_factory(self.group, other_handle)):
            call = factory("block", module, {"weight": "weight"}, activation_policy="recompute")
            self.assertIs(call.block._process_group, other_handle)
        for factory in (make_parallel_invocation_factory(process_group=None),
                        make_parallel_invocation_factory(self.group, None)):
            with self.assertRaisesRegex(ValueError, "handle differs"):
                factory("block", module, {"weight": "weight"}, activation_policy="recompute")
        module.parallel_process_group = None
        call = make_parallel_invocation_factory(self.group, None)(
            "block", module, {"weight": "weight"}, activation_policy="recompute",
        )
        self.assertIs(call.block._process_group, self.handle)

    def test_membership_order_and_initialization_are_checked_before_execution(self):
        for method, result in (("is_initialized", False), ("is_available", False),
                               ("get_process_group_ranks", (1, 0)),
                               ("get_process_group_ranks", (0, 2)),
                               ("get_rank", 2), ("get_backend", "unsupported")):
            with self.subTest(method=method, result=result), patch.object(self.distributed, method, return_value=result):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.invocation()
        module = self.marked(process_group=self.distributed.GroupMember.NON_GROUP_MEMBER)
        with self.assertRaisesRegex(ValueError, "not a member"):
            self.invocation(module)

    def test_native_group_checks_live_world_and_local_rank_without_membership_scans(self):
        class NativeGroup:
            pass

        dist = self.distributed
        dist.ProcessGroup = NativeGroup
        self.handle = NativeGroup()
        self.members[self.handle] = self.group.ranks
        dist.get_rank = lambda group=None: 0
        call = self.invocation(self.marked(process_group=self.handle))
        context = self.context(call, "forward")
        with patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member scan")), \
                patch.object(FunctionalBlock, "forward") as operation:
            call.block.forward(None, None, 0, context=context)
            with patch.object(dist.group, "WORLD", object()), self.assertRaisesRegex(RuntimeError, "lifecycle"):
                call.block.forward(None, None, 0, context=context)
            with patch.object(dist, "get_rank", return_value=1), self.assertRaisesRegex(ValueError, "no longer"):
                call.block.forward(None, None, 0, context=context)
            operation.assert_called_once()

    def test_native_binding_and_membership_cannot_drift_after_construction(self):
        other_handle = object()
        self.members[other_handle] = self.group.ranks
        module = self.marked()
        call = self.invocation(module)
        module.parallel_process_group = other_handle
        for phase in ("forward", "backward"):
            with patch.object(FunctionalBlock, phase) as operation, self.assertRaisesRegex(ValueError, "handle differs"):
                if phase == "forward":
                    call.block.forward(None, None, 0, context=self.context(call, phase))
                else:
                    call.block.backward(None, None, None, None, context=self.context(call, phase))
            operation.assert_not_called()
        # None and the same WORLD object remain equivalent declarations.
        module.parallel_process_group = self.handle
        with patch.object(FunctionalBlock, "forward"):
            call.block.forward(None, None, 0, context=self.context(call, "forward"))
        self.members[self.handle] = (1, 0)
        with patch.object(FunctionalBlock, "forward") as operation, self.assertRaisesRegex(ValueError, "membership/order"):
            call.block.forward(None, None, 0, context=self.context(call, "forward"))
        operation.assert_not_called()

    def test_one_atomic_group_cannot_use_distinct_handles_with_equal_members(self):
        other_handle = object()
        self.members[other_handle] = self.group.ranks
        module = ModuleMetadata((("a", self.marked()), ("b", self.marked(process_group=other_handle))))
        with self.assertRaisesRegex(ValueError, "handle differs"):
            make_parallel_invocation_factory()("block", module, {}, activation_policy="recompute")

    def test_mixed_groups_inside_one_atomic_unit_require_custom_adapter(self):
        other = GroupSpec("experts", "ep", (0, 1))
        module = ModuleMetadata((("attention", self.marked()), ("mlp", self.marked(group=other))))
        with self.assertRaisesRegex(ValueError, "atomic invocation"):
            make_parallel_invocation_factory()("mixed", module, {}, activation_policy="recompute")

    def test_incomplete_or_none_markers_are_not_silently_treated_as_pure(self):
        marker_pairs = (
            {"parallel_group": self.group},
            {"parallel_process_group": None},
            {"parallel_signature": "cp.v1"},
            {"parallel_group": self.group, "parallel_signature": "cp.v1"},
            {"parallel_group": None, "parallel_signature": None},
            {"parallel_group": self.group, "parallel_process_group": None, "parallel_signature": 12},
        )
        factory = make_parallel_invocation_factory()
        for markers in marker_pairs:
            module = ModuleMetadata()
            for name, value in markers.items():
                setattr(module, name, value)
            with self.subTest(markers=markers), self.assertRaises((TypeError, ValueError)):
                factory("malformed", module, {"weight": "weight"}, activation_policy="recompute")

    def test_default_gpt_adapter_rejects_nested_communication_declarations(self):
        child = self.marked()
        model = ModuleMetadata((("container", ModuleMetadata((("attention", child),))),))
        with self.assertRaisesRegex(ValueError, "invocation_factory"):
            gpt_invocations(model)
        for marker in ("parallel_process_group", "parallel_adapter"):
            child = ModuleMetadata()
            setattr(child, marker, None)
            model = ModuleMetadata((("attention", child),))
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "invocation_factory"):
                gpt_invocations(model)
        child.parallel_group = None
        child.parallel_signature = None
        with self.assertRaisesRegex(ValueError, "invocation_factory"):
            gpt_invocations(model)
        pure = ModuleMetadata()
        call, = gpt_invocations(pure)
        self.assertIs(type(call.block), FunctionalBlock)
        self.assertIsNone(call.communication)

    def test_context_checked_before_delegation_and_references_retained(self):
        call = self.invocation()
        sentinel, value, lease = object(), object(), object()
        for phase in ("forward", "backward"):
            context = self.context(call, phase)
            with patch.object(FunctionalBlock, phase, return_value=sentinel) as operation:
                if phase == "forward":
                    result = call.block.forward(value, lease, 0, context=context)
                    operation.assert_called_once_with(value, lease, 0)
                else:
                    result = call.block.backward(value, sentinel, lease, sentinel, context=context)
                    operation.assert_called_once_with(value, sentinel, lease, sentinel)
            self.assertIs(result, sentinel)
            self.assertIn(call.block.module, context.retained)
            self.assertIn(self.group, context.retained)
            self.assertIn(self.handle, context.retained)

        context = self.context(call, "forward")
        cases = (
            replace(context, fused=None),
            replace(context, lane=Lane.COMM),
            replace(context, communication_order=None),
            replace(context, fused=call.plan.contract("backward")),
            replace(context, fused=replace(context.fused, group="other")),
            replace(context, fused=replace(context.fused, signature="wrong")),
            replace(context, fused=replace(context.fused, signature=repr(("other", "forward", None, "layout")))),
        )
        for context in cases:
            with self.subTest(context=context), patch.object(FunctionalBlock, "forward") as operation:
                with self.assertRaises(ValueError):
                    call.block.forward(value, lease, 0, context=context)
                operation.assert_not_called()

    def test_module_protocol_cannot_change_after_binding(self):
        module = self.marked()
        call = self.invocation(module)
        module.parallel_signature = "changed"
        with self.assertRaises(RuntimeError), patch.object(FunctionalBlock, "forward") as operation:
            call.block.forward(object(), object(), 0, context=self.context(call, "forward"))
        operation.assert_not_called()

    def test_backend_registrations_claim_only_current_stream_completion(self):
        implementations = parallel_fused_implementations()
        call = self.invocation()
        self.assertEqual({item.protocol for item in implementations},
                         {call.communication.forward.protocol, call.communication.backward.protocol})
        for implementation in implementations:
            self.assertEqual(implementation.lanes, (Lane.COMPUTE,))
            self.assertIsNone(implementation.launch_domain)
            context = self.context(call, "forward")
            work, tensor = object(), object()
            context.track_work(work)
            context.retain(tensor)
            self.assertIsNone(implementation.finalize(context))
            self.assertEqual(context.works, [work])
            self.assertEqual(context.retained, [tensor])


if __name__ == "__main__":
    unittest.main()
