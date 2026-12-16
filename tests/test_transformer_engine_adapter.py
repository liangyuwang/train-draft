"""TE completion contracts tested without importing TE or launching CUDA."""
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
from tierweave.training.adapters.functional import FunctionalBlock
from tierweave.training.adapters.parallel import make_parallel_invocation_factory
from tierweave.training.adapters.transformer_engine import (
    make_transformer_engine_invocation_factory, transformer_engine_fused_implementations,
)
from tests.test_parallel_adapter import ModuleMetadata


class TransformerEngineAdapterTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.device = SimpleNamespace(type="cuda", index=0)
        self.handle = object()
        self.group = GroupSpec("module", "cp", (0, 1))
        events, device = self.events, self.device

        class Stream:
            def __init__(self, name):
                self.name = name
                self.device = device

            def wait_stream(self, stream):
                events.append(("join", self.name, stream.name))

        self.Stream = Stream
        self.current = Stream("task")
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
        torch.cuda = SimpleNamespace(
            Stream=Stream, current_stream=lambda device: self.current,
            synchronize=lambda device: events.append(("synchronize", device.index)),
        )
        self.torch = torch
        patches = (
            patch.dict(sys.modules, {"torch": torch, "torch.distributed": distributed}),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def marked(self, adapter="transformer_engine", stream=None):
        module = ModuleMetadata()
        module.parallel_group = self.group
        module.parallel_process_group = self.handle
        module.parallel_signature = "te.cp.v1;bshd;dual_chunk_swap;p2p"
        if adapter is not None:
            module.parallel_adapter = adapter
        if adapter == "transformer_engine":
            module.parallel_stream = self.Stream("cp") if stream is None else stream
        return module

    def invocation(self, module=None, policy="recompute"):
        module = self.marked() if module is None else module
        return make_transformer_engine_invocation_factory()(
            "block", module, {name: name for name, _ in module.named_parameters()},
            activation_policy=policy,
        )

    def context(self, call, phase):
        return TaskContext("block/phase", {}, SimpleNamespace(device=self.device),
                           lane=Lane.COMPUTE, communication_order=0, fused=call.plan.contract(phase))

    def execute(self, call, phase, context):
        if phase == "forward":
            return call.block.forward("input", "lease", 0, context=context)
        return call.block.backward("record", "gradient", "lease", "sink", context=context)

    @staticmethod
    def implementation(phase):
        return transformer_engine_fused_implementations()[0 if phase == "forward" else 1]

    def test_import_and_pure_factory_are_lazy(self):
        source = """
            import sys
            class NoDependencies:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'torch', 'transformer_engine'}:
                        raise AssertionError('Eager optional dependency: ' + fullname)
            sys.meta_path.insert(0, NoDependencies())
            from tierweave.training.adapters.transformer_engine import (
                make_transformer_engine_invocation_factory, transformer_engine_fused_implementations,
            )
            class Pure:
                def named_modules(self): return (('', self),)
                def named_parameters(self, remove_duplicate=True): return ()
                def named_buffers(self): return ()
            call = make_transformer_engine_invocation_factory()('pure', Pure(), {}, activation_policy='retain')
            assert call.communication is None
            assert len(transformer_engine_fused_implementations()) == 2
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_factory_rejects_external_capability_and_unknown_markers(self):
        native = make_parallel_invocation_factory()
        with self.assertRaisesRegex(ValueError, "make_transformer_engine_invocation_factory"):
            native("te", self.marked(), {"weight": "weight"}, activation_policy="recompute")
        for adapter in ("external_async", "", 3):
            with self.subTest(adapter=adapter), self.assertRaises(ValueError):
                self.invocation(self.marked(adapter))
        only_adapter = ModuleMetadata()
        only_adapter.parallel_adapter = "transformer_engine"
        with self.assertRaises(TypeError):
            self.invocation(only_adapter)

    def test_pure_and_native_units_preserve_their_paths(self):
        pure = self.invocation(ModuleMetadata(), policy="retain")
        self.assertIs(type(pure.block), FunctionalBlock)
        self.assertIsNone(pure.communication)
        native = self.invocation(self.marked(None))
        context = self.context(native, "forward")
        context.backend.device = SimpleNamespace(type="cpu", index=None)
        with patch.object(FunctionalBlock, "forward", return_value="result"):
            self.assertEqual(self.execute(native, "forward", context), "result")
        self.implementation("forward").finalize(context)
        self.assertEqual(self.events, [])

    def test_explicit_native_binding_is_preserved_and_cannot_drift(self):
        module = self.marked()
        factory = make_transformer_engine_invocation_factory(self.group, None)
        call = factory("block", module, {"weight": "weight"}, activation_policy="retain")
        self.assertIs(call.block._process_group, self.handle)
        module.parallel_process_group = object()
        with self.assertRaisesRegex(ValueError, "handle differs"):
            factory("block", module, {"weight": "weight"}, activation_policy="retain")
        with patch.object(FunctionalBlock, "forward") as operation:
            with self.assertRaisesRegex(ValueError, "handle differs"):
                self.execute(call, "forward", self.context(call, "forward"))
            operation.assert_not_called()

    def test_nested_streams_join_after_each_phase_and_remain_retained(self):
        shared = self.Stream("shared")
        module = ModuleMetadata((("a", self.marked(stream=shared)),
                                 ("b", self.marked(stream=shared)),
                                 ("c", self.marked(stream=self.Stream("other"))),
                                 ("native", self.marked(None))))
        for policy in ("retain", "recompute"):
            call = self.invocation(module, policy)
            self.assertIn("transformer_engine", call.communication.forward.signature)
            for phase in ("forward", "backward"):
                self.events.clear()
                context = self.context(call, phase)
                implementation = self.implementation(phase)
                self.assertEqual(implementation.protocol, context.fused.protocol)
                self.assertIsNone(implementation.launch_domain)
                self.assertEqual(implementation.lanes, (Lane.COMPUTE,))
                with patch.object(FunctionalBlock, phase, side_effect=lambda *args: self.events.append("action") or "result") as operation:
                    self.assertEqual(self.execute(call, phase, context), "result")
                self.assertEqual(self.events, ["action"])
                implementation.finalize(context)
                self.assertEqual(self.events, ["action", ("join", "task", "shared"),
                                               ("join", "task", "other")])
                self.assertIn(module, context.retained)
                self.assertIn(self.group, context.retained)
                self.assertIn(self.handle, context.retained)
                self.assertEqual(len(context.retained), 4)
                if phase == "forward":
                    operation.assert_called_once_with(call.block, "input", "lease", 0)
                else:
                    operation.assert_called_once_with(call.block, "record", "gradient", "lease", "sink")

    def test_failed_forward_and_backward_drain_device_and_preserve_original_error(self):
        call = self.invocation()
        for phase in ("forward", "backward"):
            for cleanup_fails in (False, True):
                self.events.clear()
                context = self.context(call, phase)
                original = RuntimeError("kernel failed after starting communication")

                def fail(*args):
                    self.events.append("partial launch")
                    raise original

                def synchronize(device):
                    self.events.append(("synchronize", device.index))
                    if cleanup_fails:
                        raise RuntimeError("cleanup failed")

                task = Task("phase", Lane.COMPUTE, lambda ctx: self.execute(call, phase, ctx),
                            communication_order=0, fused=context.fused)
                with patch.object(FunctionalBlock, phase, side_effect=fail), patch.object(self.torch.cuda, "synchronize", synchronize):
                    result, error = _run_action(task, context, self.implementation(phase))
                self.assertIsNone(result)
                self.assertIs(error, original)
                self.assertEqual(self.events, ["partial launch", ("synchronize", 0)])
                self.assertIn(call.block.module, context.retained)

    def test_stream_capability_and_context_drift_fail_before_launch(self):
        changes = (
            lambda module, context: setattr(module, "parallel_stream", self.Stream("replacement")),
            lambda module, context: setattr(module.parallel_stream, "device", SimpleNamespace(type="cuda", index=1)),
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
        module = self.marked()
        del module.parallel_stream
        with self.assertRaisesRegex(TypeError, "parallel_stream"):
            self.invocation(module)


if __name__ == "__main__":
    unittest.main()
