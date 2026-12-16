"""DeepEP lifecycle/completion binding without importing kernels or starting CUDA."""
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.core.graph import Lane, Task, TaskContext
from tierweave.runtime.backends.torch import _run_action
from tierweave.training.adapters.deep_ep import (
    deep_ep_fused_implementations, make_deep_ep_invocation_factory,
)
from tierweave.training.adapters.functional import FunctionalBlock
from tierweave.training.adapters.parallel import make_parallel_invocation_factory
from tests.test_parallel_adapter import ModuleMetadata


class DeepEPAdapterTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.device = SimpleNamespace(type="cuda", index=0)
        self.handle = object()
        self.group = GroupSpec("experts", "ep", (0, 1))
        torch = ModuleType("torch")
        distributed = ModuleType("torch.distributed")
        distributed.group = SimpleNamespace(WORLD=self.handle)
        distributed.GroupMember = SimpleNamespace(NON_GROUP_MEMBER=object())
        distributed.is_available = lambda: True
        distributed.is_initialized = lambda: True
        distributed.get_process_group_ranks = lambda handle: self.group.ranks
        distributed.get_rank = lambda: 0
        distributed.get_backend = lambda handle: "nccl"
        torch.distributed = distributed
        torch.device = lambda kind, index: SimpleNamespace(type=kind, index=index)
        torch.cuda = SimpleNamespace(current_device=lambda: 0,
                                     synchronize=lambda device: self.events.append(("drain", device.index)))
        self.torch = torch
        modules = patch.dict(sys.modules, {"torch": torch, "torch.distributed": distributed})
        modules.start()
        self.addCleanup(modules.stop)

    def marked(self, buffer=None, adapter="deep_ep"):
        module = ModuleMetadata()
        module.parallel_group = self.group
        module.parallel_process_group = self.handle
        module.parallel_signature = "deep-ep.v2;bf16;expanded;sync-current-stream"
        if adapter is not None:
            module.parallel_adapter = adapter
        if adapter == "deep_ep":
            module.parallel_buffer = buffer if buffer is not None else SimpleNamespace(
                dispatch=lambda *args: None, combine=lambda *args: None,
                group=self.handle, runtime=object(),
            )
        return module

    def invocation(self, module=None, policy="recompute"):
        module = self.marked() if module is None else module
        return make_deep_ep_invocation_factory()(
            "block", module, {name: name for name, _ in module.named_parameters()}, activation_policy=policy,
        )

    def context(self, call, phase):
        return TaskContext("block/phase", {}, SimpleNamespace(device=self.device),
                           lane=Lane.COMPUTE, communication_order=0, fused=call.plan.contract(phase))

    @staticmethod
    def execute(call, phase, context):
        if phase == "forward":
            return call.block.forward("input", "lease", 0, context=context)
        return call.block.backward("record", "gradient", "lease", "sink", context=context)

    @staticmethod
    def implementation(phase):
        return deep_ep_fused_implementations()[0 if phase == "forward" else 1]

    def test_import_and_pure_factory_do_not_load_dependencies(self):
        source = """
            import sys
            class NoDependencies:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'torch', 'deep_ep', 'deep_gemm'}:
                        raise AssertionError('Eager optional dependency: ' + fullname)
            sys.meta_path.insert(0, NoDependencies())
            from tierweave.training.adapters.deep_ep import (
                make_deep_ep_invocation_factory, deep_ep_fused_implementations,
            )
            class Pure:
                def named_modules(self): return (('', self),)
                def named_parameters(self, remove_duplicate=True): return ()
                def named_buffers(self): return ()
            call = make_deep_ep_invocation_factory()('pure', Pure(), {}, activation_policy='retain')
            assert call.communication is None
            assert len(deep_ep_fused_implementations()) == 2
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_factory_rejects_deep_ep_and_adapter_rejects_other_backends(self):
        with self.assertRaisesRegex(ValueError, "dedicated adapter"):
            make_parallel_invocation_factory()("ep", self.marked(), {"weight": "weight"},
                                               activation_policy="recompute")
        with self.assertRaises(ValueError):
            self.invocation(self.marked(adapter="transformer_engine"))

    def test_pure_and_native_paths_preserve_cpu_support(self):
        pure = self.invocation(ModuleMetadata(), policy="retain")
        self.assertIs(type(pure.block), FunctionalBlock)
        self.assertIsNone(pure.communication)
        native = self.invocation(self.marked(adapter=None))
        context = self.context(native, "forward")
        context.backend.device = SimpleNamespace(type="cpu", index=None)
        with patch.object(FunctionalBlock, "forward", return_value="output"):
            self.assertEqual(self.execute(native, "forward", context), "output")
        self.implementation("forward").finalize(context)
        self.assertEqual(self.events, [])

    def test_buffers_retained_without_success_path_device_synchronization(self):
        first = self.marked()
        second = self.marked(buffer=first.parallel_buffer)
        parent = ModuleMetadata((("first", first), ("second", second)))
        for policy in ("recompute", "retain"):
            call = self.invocation(parent, policy)
            self.assertIn("deep_ep", call.communication.forward.signature)
            for phase in ("forward", "backward"):
                context = self.context(call, phase)
                implementation = self.implementation(phase)
                self.assertEqual(implementation.protocol, context.fused.protocol)
                self.assertEqual(implementation.lanes, (Lane.COMPUTE,))
                self.assertIsNone(implementation.launch_domain)
                with patch.object(FunctionalBlock, phase, return_value="output"):
                    self.assertEqual(self.execute(call, phase, context), "output")
                implementation.finalize(context)
                completion = context.retained[-1]
                self.assertEqual(completion.buffers, (first.parallel_buffer,))
                self.assertEqual(completion.runtimes, (first.parallel_buffer.runtime,))
                self.assertIn(parent, context.retained)
                self.assertEqual(self.events, [])

    def test_exception_drains_communication_without_replacing_original_failure(self):
        call = self.invocation()
        for phase in ("forward", "backward"):
            for cleanup_fails in (False, True):
                self.events.clear()
                context = self.context(call, phase)
                original = RuntimeError("communication launched before failure")

                def drain(device):
                    self.events.append(("drain", device.index))
                    if cleanup_fails:
                        raise RuntimeError("cleanup failure")

                task = Task("phase", Lane.COMPUTE, lambda ctx: self.execute(call, phase, ctx),
                            communication_order=0, fused=context.fused)
                with patch.object(FunctionalBlock, phase, side_effect=original), \
                        patch.object(self.torch.cuda, "synchronize", side_effect=drain):
                    result, error = _run_action(task, context, self.implementation(phase))
                self.assertIsNone(result)
                self.assertIs(error, original)
                self.assertEqual(self.events, [("drain", 0)])
                self.assertIs(context.retained[-1].buffers[0], call.block.module.parallel_buffer)

    def test_buffer_runtime_group_device_and_protocol_drift_rejected_before_launch(self):
        changes = (
            lambda module, context: setattr(module, "parallel_buffer", self.marked().parallel_buffer),
            lambda module, context: setattr(module.parallel_buffer, "runtime", None),
            lambda module, context: setattr(module.parallel_buffer, "runtime", object()),
            lambda module, context: setattr(module.parallel_buffer, "group", object()),
            lambda module, context: setattr(module, "parallel_adapter", "native"),
            lambda module, context: setattr(module, "parallel_signature", "changed"),
            lambda module, context: setattr(context.backend, "device", SimpleNamespace(type="cpu", index=None)),
            lambda module, context: setattr(context.backend, "device", SimpleNamespace(type="cuda", index=1)),
            lambda module, context: setattr(context, "fused", None),
        )
        for change in changes:
            module = self.marked()
            call = self.invocation(module)
            context = self.context(call, "forward")
            change(module, context)
            with patch.object(FunctionalBlock, "forward") as operation:
                with self.assertRaises((ValueError, RuntimeError)):
                    self.execute(call, "forward", context)
                operation.assert_not_called()

    def test_uninitialized_incompatible_and_gloo_buffers_rejected(self):
        for change, error in (
            (lambda module: delattr(module, "parallel_buffer"), TypeError),
            (lambda module: setattr(module.parallel_buffer, "combine", None), TypeError),
            (lambda module: setattr(module.parallel_buffer, "runtime", None), RuntimeError),
            (lambda module: setattr(module.parallel_buffer, "group", object()), ValueError),
        ):
            module = self.marked()
            change(module)
            with self.assertRaises(error):
                self.invocation(module)
        with patch.object(self.torch.distributed, "get_backend", return_value="gloo"):
            with self.assertRaisesRegex(ValueError, "NCCL"):
                self.invocation()

    def test_explicit_world_none_binding_remains_supported(self):
        module = self.marked()
        module.parallel_process_group = None
        call = self.invocation(module)
        self.assertIs(call.block._process_group, self.handle)
        with patch.object(FunctionalBlock, "forward", return_value="output"):
            self.execute(call, "forward", self.context(call, "forward"))

    def test_invocation_rejects_group_bound_to_another_cuda_device(self):
        self.handle = SimpleNamespace(bound_device_id=SimpleNamespace(type="cuda", index=1))
        with self.assertRaisesRegex(ValueError, "bound device"):
            self.invocation()


if __name__ == "__main__":
    unittest.main()
