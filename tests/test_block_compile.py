"""Compiled block math uses current leases and preserves training ownership."""
from copy import deepcopy
import gc
import importlib.util
from pathlib import Path
import shutil
import sysconfig
import unittest
from unittest.mock import patch
import weakref


class _Sink:
    def __init__(self, version=0):
        self.version = version
        self.gradients = {}

    def parameter_version(self, key):
        return self.version

    def accumulate(self, key, value):
        self.gradients[key] = value


class _CountingBackend:
    """Count captured graphs without retaining example tensors or modules."""

    def __init__(self):
        self.graphs = []

    def __call__(self, graph, inputs):
        self.graphs.append(tuple(node.op for node in graph.graph.nodes))
        return graph.forward


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class BlockCompileTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock

        if not hasattr(torch, "compile"):
            self.skipTest("Requires torch.compile")
        self.torch, self.Lease, self.Block = torch, WeightLease, FunctionalBlock
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        torch.manual_seed(904)

    def block(self, module, policy="retain", *, options=None, names=None):
        names = names or {name: name for name, _ in module.named_parameters(remove_duplicate=False)}
        return self.Block(module, names, activation_policy=policy,
                          compile_options={"backend": "aot_eager"} if options is None else options)

    def lease(self, module, version=0):
        values = {name: parameter.detach().clone() for name, parameter in module.named_parameters()}
        return self.Lease(values, tuple(values), version)

    def compare(self, block, reference, lease, input, *, names=None):
        torch = self.torch
        x = input.detach().clone().requires_grad_()
        weights = {key: tensor.detach().clone().requires_grad_() for key, tensor in lease.tensors.items()}
        names = names or {name: name for name, _ in reference.named_parameters(remove_duplicate=False)}
        expected = torch.func.functional_call(reference, {name: weights[key] for name, key in names.items()}, (x,))
        dy = torch.randn_like(expected)
        expected_gradients = torch.autograd.grad(expected, (*weights.values(), x), dy)
        sink = _Sink(lease.version)
        record = block.forward(input, lease, lease.version)
        actual_dx = block.backward(record, dy, lease, sink)
        torch.testing.assert_close(record.output, expected)
        torch.testing.assert_close(actual_dx, expected_gradients[-1])
        self.assertEqual(set(sink.gradients), set(weights))
        for key, expected_gradient in zip(weights, expected_gradients):
            torch.testing.assert_close(sink.gradients[key], expected_gradient)
        record.release()
        return sink

    def test_default_path_does_not_prepare_a_compiler(self):
        torch = self.torch
        module = torch.nn.Linear(3, 2)
        lease = self.lease(module)
        with patch("torch.compile", side_effect=AssertionError("unexpected compile")):
            block = self.Block(module, {name: name for name, _ in module.named_parameters()})
            self.compare(block, deepcopy(module), lease, torch.randn(4, 3))

    def test_inductor_preparation_preserves_rng_and_dynamic_storage_contract(self):
        torch = self.torch
        module = torch.nn.Linear(3, 2)
        options = {"options": {"max_autotune": False}}
        with patch("torch.compile", wraps=torch.compile) as compile_call:
            self.block(module, options=options)
        settings = compile_call.call_args.kwargs
        self.assertIs(settings["fullgraph"], True)
        self.assertEqual(settings["options"], {
            "max_autotune": False, "fallback_random": True,
            "freezing": False, "triton.cudagraphs": False,
        })
        self.assertEqual(options, {"options": {"max_autotune": False}})

    def test_invalid_or_unsafe_compile_options_fail_at_preparation(self):
        torch = self.torch
        for options in (False, [], {"fullgraph": 1}, {"dynamic": 1}, {"backend": object()},
                        {"options": []}, {"mode": "reduce-overhead"}, {"disable": True},
                        {"backend": "cudagraphs"}, {"options": {"freezing": True}},
                        {"options": {"triton.cudagraphs": True}},
                        {"options": {"fallback_random": False}}):
            with self.subTest(options=options), patch("torch.compile") as compile_call:
                with self.assertRaises((TypeError, ValueError)):
                    self.block(torch.nn.Linear(3, 2), options=options)
                compile_call.assert_not_called()

    def test_custom_attribute_schema_requires_an_explicitly_supported_adapter(self):
        torch = self.torch

        class Custom(torch.nn.Linear):
            def __getattr__(self, name):
                return super().__getattr__(name)

        module = Custom(3, 2)
        with self.assertRaisesRegex(ValueError, "registered tensor slots"):
            self.block(module)
        eager = self.Block(module, {name: name for name, _ in module.named_parameters()}, activation_policy="retain")
        self.compare(eager, deepcopy(module), self.lease(module), torch.randn(4, 3))

    def test_successive_versions_use_fresh_weights_and_autograd_leaves(self):
        torch = self.torch
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                module = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.SiLU(), torch.nn.Linear(5, 3))
                reference = deepcopy(module)
                initial = self.lease(module)
                block = self.block(module, policy)
                module.to("meta")
                values = dict(initial.tensors)
                for version in range(3):
                    lease = self.Lease(values, tuple(values), version)
                    sink = self.compare(block, reference, lease, torch.randn(4, 3))
                    updated = {key: tensor - 0.02 * sink.gradients[key] for key, tensor in values.items()}
                    lease.released = True
                    for tensor in values.values():
                        tensor.fill_(float("nan"))
                    values = updated
                self.assertTrue(all(parameter.device.type == "meta" for parameter in module.parameters()))

    def test_tied_aliases_and_hooks_keep_their_mathematics(self):
        torch = self.torch

        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.left = torch.nn.Linear(3, 3, bias=False)
                self.right = self.left

            def forward(self, value):
                return self.left(value) + self.right(value)

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                module = Tied()
                module.register_forward_pre_hook(lambda child, args: (args[0] + 1,))
                module.register_forward_hook(lambda child, args, result: result * 2)
                reference = deepcopy(module)
                original = module.left.weight
                names = {"left.weight": "shared", "right.weight": "shared"}
                block = self.block(module, policy, names=names)
                lease = self.Lease({"shared": original.detach().clone()}, ("shared",), 0)
                self.compare(block, reference, lease, torch.randn(2, 3), names=names)
                self.assertIs(module.left.weight, original)
                self.assertIs(module.right.weight, original)

    def test_packed_logical_views_preserve_physical_gradient_ownership(self):
        torch = self.torch
        from tierweave.core.parameter_layout import ParameterPack, declare_parameter_layout
        from tierweave.runtime.parameter_layout import split_packed

        class Packed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.randn(3, 3))
                self.b = torch.nn.Parameter(torch.randn(3, 3))

            def forward(self, value):
                return value @ (self.a + self.b)

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                module = Packed()
                pack = ParameterPack.from_shapes("weights", (("a", (3, 3)), ("b", (3, 3))), (2, 3, 3))
                declare_parameter_layout(module, "test.compile.packed.v1", packs=(pack,))
                block = self.block(module, policy)
                bound, = block.parameter_layouts
                for version in range(2):
                    storage = torch.randn(2, 3, 3)
                    lease = self.Lease(split_packed(storage, bound), bound.keys, version, parameter_layouts=(bound,))
                    x = torch.randn(4, 3, requires_grad=True)
                    expected_weights = storage.clone().requires_grad_()
                    expected = x @ expected_weights.sum(0)
                    dw, dx = torch.autograd.grad(expected.sum(), (expected_weights, x))
                    sink = _Sink(version)
                    sink.accumulate_packed = lambda layout, gradient: sink.gradients.update({layout.name: gradient})
                    record = block.forward(x.detach(), lease, version)
                    actual_dx = block.backward(record, torch.ones_like(expected), lease, sink)
                    torch.testing.assert_close(record.output, expected)
                    torch.testing.assert_close(actual_dx, dx)
                    self.assertEqual(tuple(sink.gradients), (bound.name,))
                    torch.testing.assert_close(sink.gradients[bound.name], dw)
                    record.release()

    def test_warm_weight_updates_reuse_graphs_and_shape_changes_specialize(self):
        torch = self.torch
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                backend = _CountingBackend()
                module = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.SiLU(), torch.nn.Linear(5, 3))
                block = self.block(module, policy, options={"backend": backend, "dynamic": False})
                reference = deepcopy(module)
                self.compare(block, reference, self.lease(module), torch.randn(4, 3))
                warm_count = len(backend.graphs)
                self.assertGreater(warm_count, 0)
                with patch("tierweave.training.adapters.functional.module_layout_state",
                           side_effect=AssertionError("layout rediscovery")), \
                     patch("tierweave.training.adapters.functional.ModuleSchema",
                           side_effect=AssertionError("schema rediscovery")):
                    for version in (1, 2):
                        lease = self.lease(module, version)
                        for tensor in lease.tensors.values():
                            tensor.add_(version)
                        self.compare(block, reference, lease, torch.randn(4, 3))
                self.assertEqual(len(backend.graphs), warm_count)
                self.compare(block, reference, self.lease(module, 3), torch.randn(6, 3))
                specialized = len(backend.graphs)
                self.assertGreater(specialized, warm_count)
                self.compare(block, reference, self.lease(module, 4), torch.randn(6, 3))
                self.assertEqual(len(backend.graphs), specialized)

    def _compare_dropout(self, backend):
        torch = self.torch
        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy, backend=backend):
                module = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.25),
                                             torch.nn.SiLU(), torch.nn.Linear(5, 3))
                reference = deepcopy(module)
                block = self.block(module, policy, options={"backend": backend})
                for version in range(2):
                    lease = self.lease(module, version)
                    x = torch.randn(4, 3, requires_grad=True)
                    dy = torch.randn(4, 3)
                    state = torch.get_rng_state()
                    expected = reference(x)
                    expected_after = torch.get_rng_state()
                    gradients = torch.autograd.grad(expected, (*reference.parameters(), x), dy)
                    torch.set_rng_state(state)
                    record = block.forward(x.detach(), lease, version)
                    torch.testing.assert_close(record.output, expected)
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_after))
                    # Recompute must replay the forward mask without consuming
                    # the caller's subsequently advanced RNG stream.
                    torch.rand(7)
                    before_backward = torch.get_rng_state()
                    sink = _Sink(version)
                    dx = block.backward(record, dy, lease, sink)
                    self.assertTrue(torch.equal(torch.get_rng_state(), before_backward))
                    torch.testing.assert_close(dx, gradients[-1])
                    for key, gradient in zip(lease.keys, gradients):
                        torch.testing.assert_close(sink.gradients[key], gradient)
                    record.release()

    def test_aot_autograd_preserves_dropout_replay_and_rng_progress(self):
        self._compare_dropout("aot_eager")

    @unittest.skipUnless(Path(sysconfig.get_path("include"), "Python.h").exists() and shutil.which("c++"),
                         "Inductor requires existing Python development headers and a C++ compiler")
    def test_inductor_preserves_dropout_replay_and_rng_progress(self):
        self._compare_dropout("inductor")

    def test_compiled_runtime_failure_restores_parameters_and_context(self):
        torch = self.torch
        from tierweave.core.parameter_execution import get_parameter_checks

        failing = [False]

        def backend(graph, inputs):
            def run(*args):
                if failing[0]:
                    raise RuntimeError("planned compiled execution failure")
                return graph.forward(*args)
            return run

        module = torch.nn.Linear(3, 2)
        originals = dict(module.named_parameters())
        block = self.block(module, options={"backend": backend})
        lease = self.lease(module)
        self.compare(block, deepcopy(module), lease, torch.randn(4, 3))
        failing[0] = True
        with self.assertRaisesRegex(RuntimeError, "planned compiled execution failure"):
            block.forward(torch.randn(4, 3), lease, 0)
        self.assertIsNone(get_parameter_checks(module))
        for name, parameter in module.named_parameters():
            self.assertIs(parameter, originals[name])
        self.assertFalse(lease.released)
        failing[0] = False
        self.compare(block, deepcopy(module), lease, torch.randn(4, 3))

    def test_fullgraph_error_is_visible_and_restores_parameters(self):
        torch = self.torch

        class Break(torch.nn.Linear):
            def forward(self, value):
                value = torch.nn.functional.linear(value, self.weight, self.bias)
                torch._dynamo.graph_break()
                return value.sin()

        module = Break(3, 2)
        original = dict(module.named_parameters())
        backend = _CountingBackend()
        block = self.block(module, options={"backend": backend})
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            block.forward(torch.randn(4, 3), self.lease(module), 0)
        self.assertFalse(backend.graphs)
        for name, parameter in module.named_parameters():
            self.assertIs(parameter, original[name])
        partial_backend = _CountingBackend()
        partial = self.block(module, options={"backend": partial_backend, "fullgraph": False})
        self.compare(partial, deepcopy(module), self.lease(module), torch.randn(4, 3))
        self.assertGreaterEqual(len(partial_backend.graphs), 2)

    def test_step_controls_are_live_or_fullgraph_capture_fails_explicitly(self):
        torch = self.torch
        from tierweave.core.step_context import StepContext, bind_step_context, current_step_context

        class Controlled(torch.nn.Linear):
            def forward(self, value):
                return torch.nn.functional.linear(value, self.weight, self.bias) * current_step_context().values["scale"]

        for policy in ("retain", "recompute"):
            for fullgraph in (True, False):
                with self.subTest(policy=policy, fullgraph=fullgraph):
                    module = Controlled(3, 2)
                    originals = dict(module.named_parameters())
                    block = self.block(module, policy, options={"backend": "aot_eager", "fullgraph": fullgraph})
                    ambient = StepContext(20, "train", {"scale": 9.0})
                    for version, scale in enumerate((2.0, 3.0)):
                        lease = self.lease(module, version)
                        x = torch.randn(4, 3, requires_grad=True)
                        expected = torch.nn.functional.linear(x, module.weight, module.bias) * scale
                        gradients = torch.autograd.grad(expected.sum(), (*module.parameters(), x))
                        try:
                            with bind_step_context(StepContext(version, "train", {"scale": scale})):
                                record = block.forward(x.detach(), lease, version)
                        except torch._dynamo.exc.Unsupported:
                            # Some Torch versions cannot trace ContextVar.get.
                            # A fullgraph error is valid; silent stale capture is not.
                            if not fullgraph:
                                raise
                            for name, parameter in module.named_parameters():
                                self.assertIs(parameter, originals[name])
                            self.assertIsNone(current_step_context())
                            break
                        with bind_step_context(ambient):
                            sink = _Sink(version)
                            dx = block.backward(record, torch.ones_like(expected), lease, sink)
                            self.assertIs(current_step_context(), ambient)
                        torch.testing.assert_close(record.output, expected)
                        torch.testing.assert_close(dx, gradients[-1])
                        for key, gradient in zip(lease.keys, gradients):
                            torch.testing.assert_close(sink.gradients[key], gradient)
                        record.release()

    def test_retired_invocations_are_not_owned_by_compiler_cache(self):
        torch = self.torch
        module = torch.nn.Linear(3, 2)
        backend = _CountingBackend()
        block = self.block(module, options={"backend": backend})

        def invoke():
            lease = self.lease(module)
            value = torch.randn(4, 3)
            record = block.forward(value, lease, 0)
            refs = [weakref.ref(lease), weakref.ref(value), weakref.ref(record),
                    *(weakref.ref(tensor) for tensor in record.parameters.values())]
            block.backward(record, torch.ones_like(record.output), lease, _Sink())
            record.release()
            lease.released = True
            return refs

        refs = invoke()
        gc.collect()
        self.assertTrue(backend.graphs)
        self.assertTrue(all(ref() is None for ref in refs))

    def test_prepared_compile_rejects_hook_and_forward_mutation(self):
        torch = self.torch
        for change in (lambda module: module.register_forward_hook(lambda child, args, output: output * 2),
                       lambda module: setattr(module, "forward", lambda value: value[:, :2])):
            with self.subTest(change=change):
                module = torch.nn.Linear(3, 2)
                block = self.block(module)
                lease = self.lease(module)
                self.compare(block, deepcopy(module), lease, torch.randn(4, 3))
                change(module)
                with self.assertRaisesRegex(RuntimeError, "changed.*rebuild"):
                    block.forward(torch.randn(4, 3), lease, 0)

    def test_compiled_call_implementation_changes_require_rebuild(self):
        torch = self.torch
        changes = (
            lambda module: setattr(type(module), "__call__", lambda self, x: self.forward(x) + 1),
            lambda module: setattr(module, "_call_impl", lambda x: module.forward(x) + 1),
            lambda module: setattr(module, "_compiled_call_impl", lambda x: module.forward(x) + 1),
        )
        for change in changes:
            with self.subTest(change=change):
                class Projection(torch.nn.Linear):
                    pass

                module = Projection(3, 2)
                block, lease = self.block(module), self.lease(module)
                self.compare(block, deepcopy(module), lease, torch.randn(4, 3))
                change(module)
                with self.assertRaisesRegex(RuntimeError, "call implementation changed.*rebuild"):
                    block.forward(torch.randn(4, 3), lease, 0)


if __name__ == "__main__":
    unittest.main()
