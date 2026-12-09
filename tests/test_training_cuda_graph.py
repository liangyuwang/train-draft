"""Training graph preparation preserves current weights and invocation state."""
import importlib.util
import unittest
from unittest.mock import Mock, patch


class _Sink:
    def __init__(self, version=0):
        self.version = version
        self.gradients = {}
        self.submissions = []

    def parameter_version(self, key):
        return self.version

    def accumulate(self, key, value):
        self.submissions.append(key)
        if value is not None:
            if key in self.gradients:
                self.gradients[key] += value
            else:
                self.gradients[key] = value.detach().clone()


class _CPUReplay:
    """Numerical stand-in; checks geometry/context and exposes detached outputs.

    This exercises adapter selection and state ownership, not CUDA capture.
    Native capture is covered by the separately gated test below.
    """

    def __init__(self, call, samples, *, warmup):
        import torch

        self.call = call
        self.specs = self._specs(samples)
        self.grad_enabled = torch.is_grad_enabled()
        self.inference_mode = torch.is_inference_mode_enabled()
        self.closed = False
        self.calls = 0
        self.nbytes = sum(value.numel() * value.element_size() for value in samples)
        self.call(*(value.detach().clone() for value in samples))

    @staticmethod
    def _specs(values):
        import torch

        if type(values) is not tuple or any(not isinstance(value, torch.Tensor) for value in values):
            return None
        return tuple((tuple(value.shape), tuple(value.stride()), value.dtype, value.device,
                      value.requires_grad) for value in values)

    def matches(self, args):
        import torch

        if self.closed:
            raise RuntimeError("closed graph")
        return (self._specs(args) == self.specs and torch.is_grad_enabled() == self.grad_enabled
                and torch.is_inference_mode_enabled() == self.inference_mode)

    def __call__(self, *args):
        import torch

        if not self.matches(args):
            raise ValueError("graph geometry/context changed")
        self.calls += 1
        result = self.call(*(value.detach().clone() for value in args))
        if isinstance(result, torch.Tensor):
            return result.detach().clone()
        return tuple(None if value is None else value.detach().clone() for value in result)

    def close(self):
        self.closed = True
        self.nbytes = 0


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class TrainingCUDAGraphTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock

        self.torch, self.Lease, self.Block = torch, WeightLease, FunctionalBlock
        torch.manual_seed(457)

    def component(self, kind="mlp", name="gelu", device="cpu"):
        from tierweave.modeling.gpt import GPTComponents, GPTConfig
        from tierweave.modeling.gpt.composition import GPTBuilder
        from tierweave.modeling.gpt.model import build_transformer_block
        from tierweave.modeling.gpt.components import bind_component_contract

        builder = GPTBuilder(GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, intermediate_size=12),
                             GPTComponents(**{kind: name}), build_transformer_block)
        module = builder.component(kind).to(device)
        bind_component_contract(module, "float32", mode="training")
        return module

    def lease(self, module, version=0):
        values = {name: value.detach().clone() for name, value in module.named_parameters()}
        return self.Lease(values, tuple(values), version)

    def block(self, module, policy="recompute"):
        return self.Block(module, {name: name for name, _ in module.named_parameters(remove_duplicate=False)},
                          activation_policy=policy)

    def prepare(self, block, x, lease):
        graphs = []

        def factory(*args, **kwargs):
            graph = _CPUReplay(*args, **kwargs)
            graphs.append(graph)
            return graph

        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=factory):
            block.prepare_graph(x, lease, warmup=1)
        self.addCleanup(block.close_graph)
        self.assertEqual(len(graphs), 2)
        self.assertTrue(all(not graph.grad_enabled for graph in graphs))
        return graphs

    def reference(self, module, lease, x, dy):
        torch = self.torch
        leaf = x.detach().clone().requires_grad_()
        weights = {name: value.detach().clone().requires_grad_() for name, value in lease.tensors.items()}
        output = torch.func.functional_call(module, weights, (leaf,))
        gradients = torch.autograd.grad(output, (*weights.values(), leaf), dy)
        return output.detach(), dict(zip(weights, gradients[:-1])), gradients[-1]

    def test_current_weights_and_detached_results_survive_multiple_forwards(self):
        torch = self.torch
        for kind, name in (("mlp", "gelu"), ("mlp", "swiglu"), ("norm", "rms_norm")):
            with self.subTest(kind=kind, name=name):
                module = self.component(kind, name)
                block, lease = self.block(module), self.lease(module)
                first, second = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
                initial_input = first.clone()
                initial_weights = {key: value.clone() for key, value in lease.tensors.items()}
                graphs = self.prepare(block, first, lease)
                torch.testing.assert_close(first, initial_input)
                for key, value in initial_weights.items():
                    torch.testing.assert_close(lease.tensors[key], value)
                records = [block.forward(x, lease, 0) for x in (first, second)]
                saved = records[0].output.clone()
                sink, expected_sums = _Sink(), {}
                for x, record in zip((first, second), records):
                    dy = torch.randn_like(record.output)
                    expected, gradients, dx = self.reference(module, lease, x, dy)
                    actual_dx = block.backward(record, dy, lease, sink)
                    torch.testing.assert_close(record.output, expected)
                    torch.testing.assert_close(actual_dx, dx)
                    self.assertFalse(record.output.requires_grad)
                    self.assertFalse(actual_dx.requires_grad)
                    self.assertIsNone(record.graph_output)
                    for key, gradient in gradients.items():
                        expected_sums[key] = expected_sums.get(key, 0) + gradient
                    with self.assertRaisesRegex(RuntimeError, "only once"):
                        block.backward(record, dy, lease, sink)
                torch.testing.assert_close(records[0].output, saved)
                for key, value in expected_sums.items():
                    torch.testing.assert_close(sink.gradients[key], value)
                self.assertEqual(len(sink.submissions), 2 * len(lease.tensors))
                for record in records:
                    record.release()
                updated = self.Lease({key: value + 0.03 for key, value in lease.tensors.items()},
                                     tuple(lease.tensors), 1)
                record = block.forward(first, updated, 1)
                dy = torch.ones_like(record.output)
                expected, gradients, dx = self.reference(module, updated, first, dy)
                next_sink = _Sink(1)
                torch.testing.assert_close(record.output, expected)
                torch.testing.assert_close(block.backward(record, dy, updated, next_sink), dx)
                for key, value in gradients.items():
                    torch.testing.assert_close(next_sink.gradients[key], value)
                self.assertEqual([graph.calls for graph in graphs], [4, 3])
                self.assertGreater(block.graph_nbytes, 0)
                block.close_graph()
                self.assertEqual(block.graph_nbytes, 0)

    def test_changed_shape_falls_back_without_preparing_on_hot_path(self):
        torch = self.torch
        module = self.component()
        block, lease = self.block(module), self.lease(module)
        graphs = self.prepare(block, torch.randn(2, 3, 8), lease)
        counts = [graph.calls for graph in graphs]
        x, dy = torch.randn(1, 4, 8), torch.randn(1, 4, 8)
        expected, gradients, dx = self.reference(module, lease, x, dy)
        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=AssertionError("hot capture")):
            record = block.forward(x, lease, 0)
            sink = _Sink()
            torch.testing.assert_close(block.backward(record, dy, lease, sink), dx)
        torch.testing.assert_close(record.output, expected)
        for key, value in gradients.items():
            torch.testing.assert_close(sink.gradients[key], value)
        self.assertEqual([graph.calls for graph in graphs], counts)

    def test_upstream_gradient_autograd_history_does_not_disable_replay(self):
        torch = self.torch
        module = self.component()
        block, lease = self.block(module), self.lease(module)
        x = torch.randn(2, 3, 8)
        graphs = self.prepare(block, x, lease)
        record = block.forward(x, lease, 0)
        seed = torch.randn_like(record.output, requires_grad=True)
        dy = seed * 2
        expected, gradients, dx = self.reference(module, lease, x, dy)
        saved, version = dy.detach().clone(), dy._version
        sink = _Sink()
        actual = block.backward(record, dy, lease, sink)
        self.assertEqual(graphs[1].calls, 1, "Upstream autograd history must not cause an eager miss")
        torch.testing.assert_close(record.output, expected)
        torch.testing.assert_close(actual, dx)
        for key, gradient in gradients.items():
            torch.testing.assert_close(sink.gradients[key], gradient)
        torch.testing.assert_close(dy, saved)
        self.assertEqual(dy._version, version)
        self.assertTrue(dy.requires_grad)
        self.assertIsNotNone(dy.grad_fn)
        self.assertIsNone(seed.grad)
        self.assertFalse(actual.requires_grad)
        record.release()

    def test_compiled_calls_reject_before_native_graph_preparation(self):
        torch = self.torch
        if not hasattr(torch, "compile"):
            self.skipTest("Requires torch.compile")
        for kind in ("options", "inplace_root", "inplace_child", "wrapped_root", "wrapped_child",
                     "compiled_forward", "compiled_child_forward"):
            with self.subTest(kind=kind):
                module = self.component()
                options = None
                if kind == "options":
                    options = {"backend": "eager"}
                elif kind == "inplace_root":
                    module.compile(backend="eager")
                elif kind == "inplace_child":
                    module.up.compile(backend="eager")
                elif kind == "wrapped_root":
                    module = torch.compile(torch.nn.Linear(8, 8), backend="eager")
                elif kind == "wrapped_child":
                    module = torch.nn.Sequential(torch.compile(torch.nn.Linear(8, 8), backend="eager"))
                elif kind == "compiled_forward":
                    module.forward = torch.compile(module.forward, backend="eager")
                else:
                    module.up.forward = torch.compile(module.up.forward, backend="eager")
                block = self.Block(module, {name: name for name, _ in module.named_parameters()},
                                   compile_options=options)
                with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph") as prepare:
                    with self.assertRaisesRegex(ValueError, "requires uncompiled"):
                        block.prepare_graph(torch.randn(2, 3, 8), self.lease(module))
                    prepare.assert_not_called()
                self.assertEqual(block.graph_nbytes, 0)

    def test_compile_after_graph_preparation_invalidates_the_adapter(self):
        torch = self.torch
        if not hasattr(torch, "compile"):
            self.skipTest("Requires torch.compile")
        module = self.component()
        block, lease = self.block(module), self.lease(module)
        x = torch.randn(2, 3, 8)
        graphs = self.prepare(block, x, lease)
        calls = [graph.calls for graph in graphs]
        module.up.compile(backend="eager")
        with self.assertRaisesRegex(RuntimeError, "call implementation changed"):
            block.forward(x, lease, 0)
        self.assertEqual([graph.calls for graph in graphs], calls)

    def test_retain_unknown_and_hooked_calls_reject_before_native_preparation(self):
        torch = self.torch
        local = self.component()
        hooked = self.component()
        hooked.register_forward_hook(lambda module, args, output: output)
        for module, policy, message in ((local, "retain", "recompute"),
                                        (torch.nn.Linear(8, 8), "recompute", "declared local"),
                                        (hooked, "recompute", "without hooks")):
            with self.subTest(policy=policy, message=message):
                block = self.block(module, policy)
                with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph") as native:
                    with self.assertRaisesRegex(ValueError, message):
                        block.prepare_graph(torch.randn(2, 3, 8), self.lease(module))
                    native.assert_not_called()

    def test_configuration_and_hooks_cannot_change_under_prepared_graphs(self):
        torch = self.torch
        for mutation in ("approximate", "hook", "mode", "mapping"):
            with self.subTest(mutation=mutation):
                module = self.component()
                block, lease = self.block(module), self.lease(module)
                x = torch.randn(2, 3, 8)
                graphs = self.prepare(block, x, lease)
                counts = [graph.calls for graph in graphs]
                if mutation == "approximate":
                    module.activation.approximate = "tanh"
                elif mutation == "hook":
                    module.register_forward_hook(lambda module, args, output: output)
                elif mutation == "mode":
                    module.eval()
                else:
                    block.parameter_names["up.weight"] = "down.weight"
                with self.assertRaises(RuntimeError):
                    block.forward(x, lease, 0)
                self.assertEqual([graph.calls for graph in graphs], counts)

    def test_step_context_remains_invocation_owned(self):
        torch = self.torch
        from tierweave.core.step_context import StepContext, bind_step_context, current_step_context

        module = self.component()
        block, lease = self.block(module), self.lease(module)
        x = torch.randn(2, 3, 8)
        preparation = StepContext(7, "prepare", {"rate": 0.8})
        forward_context = StepContext(8, "train", {"rate": 0.6})
        caller_context = StepContext(9, "next", {"rate": 0.3})
        with bind_step_context(preparation):
            self.prepare(block, x, lease)
            self.assertIs(current_step_context(), preparation)
        with bind_step_context(forward_context):
            record = block.forward(x, lease, 0)
        with bind_step_context(caller_context):
            block.backward(record, torch.ones_like(record.output), lease, _Sink())
            self.assertIs(current_step_context(), caller_context)
        self.assertIs(record.step_context, forward_context)

    def test_eval_training_head_does_not_capture_inference_kernel_bindings(self):
        torch = self.torch
        from tierweave.modeling.gpt.components.utils import bind_component_kernels

        module = self.component("head", "linear").eval()
        block, lease = self.block(module), self.lease(module)
        x, dy = torch.randn(2, 3, 8), torch.randn(2, 3, 17)
        expected, gradients, dx = self.reference(module, lease, x, dy)
        forbidden = Mock(side_effect=AssertionError("training used an inference kernel"))
        with bind_component_kernels({id(module): forbidden}):
            self.prepare(block, x, lease)
            record = block.forward(x, lease, 0)
            sink = _Sink()
            actual_dx = block.backward(record, dy, lease, sink)
        forbidden.assert_not_called()
        torch.testing.assert_close(record.output, expected)
        torch.testing.assert_close(actual_dx, dx)
        for key, value in gradients.items():
            torch.testing.assert_close(sink.gradients[key], value)

    def test_input_version_and_weight_lifetime_checks_precede_replay(self):
        torch = self.torch
        for change in ("input", "lease_version", "sink_version", "released"):
            with self.subTest(change=change):
                module = self.component()
                block, lease = self.block(module), self.lease(module)
                x = torch.randn(2, 3, 8)
                graphs = self.prepare(block, x, lease)
                record = block.forward(x, lease, 0)
                counts = [graph.calls for graph in graphs]
                sink = _Sink()
                if change == "input":
                    x.add_(1)
                elif change == "lease_version":
                    lease.version = 1
                elif change == "sink_version":
                    sink.version = 1
                else:
                    lease.released = True
                with self.assertRaises(RuntimeError):
                    block.backward(record, torch.ones_like(record.output), lease, sink)
                self.assertEqual([graph.calls for graph in graphs], counts)
                self.assertFalse(record.consumed)
                self.assertEqual(sink.submissions, [])

    def test_partial_preparation_drains_and_failed_close_preserves_owners(self):
        torch = self.torch
        module = self.component()
        block, lease = self.block(module), self.lease(module)
        x = torch.randn(2, 3, 8)
        graphs = []

        def fail_second(*args, **kwargs):
            if graphs:
                raise RuntimeError("backward preparation failed")
            graph = _CPUReplay(*args, **kwargs)
            graphs.append(graph)
            return graph

        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "backward preparation failed"):
                block.prepare_graph(x, lease)
        self.assertTrue(graphs[0].closed)
        self.assertEqual(block.graph_nbytes, 0)
        graphs.clear()
        with patch("tierweave.runtime.backends.graphs.prepare_cuda_graph", side_effect=fail_second), \
                patch.object(_CPUReplay, "close", side_effect=RuntimeError("drain incomplete")):
            with self.assertRaisesRegex(RuntimeError, "drain incomplete"):
                block.prepare_graph(x, lease)
        with self.assertRaisesRegex(RuntimeError, "preparation did not complete"):
            block.forward(x, lease, 0)
        self.assertGreater(block.graph_nbytes, 0)
        block.close_graph()
        graphs = self.prepare(block, x, lease)
        with patch.object(graphs[0], "close", side_effect=RuntimeError("drain incomplete")):
            with self.assertRaisesRegex(RuntimeError, "drain incomplete"):
                block.close_graph()
        self.assertGreater(block.graph_nbytes, 0)
        self.assertFalse(any(graph.closed for graph in graphs))
        block.close_graph()
        self.assertTrue(all(graph.closed for graph in graphs))
        self.assertEqual(block.graph_nbytes, 0)

    def test_native_cuda_forward_and_backward_match_eager(self):
        torch = self.torch
        from tierweave.runtime.backends.graphs import PreparedCUDAGraph

        if not torch.cuda.is_available():
            self.skipTest("Requires NVIDIA GPU")
        module = self.component(device="cuda")
        block, lease = self.block(module), self.lease(module)
        self.addCleanup(block.close_graph)
        x = torch.randn(2, 3, 8, device="cuda")
        dy = torch.randn(2, 3, 8, device="cuda", requires_grad=True) * 2
        block.prepare_graph(x, lease, warmup=2)
        replays = []
        native_call = PreparedCUDAGraph.__call__

        def replay(graph, *arguments):
            replays.append(graph)
            return native_call(graph, *arguments)

        for version in range(2):
            current = self.Lease({key: value + 0.03 * version for key, value in lease.tensors.items()},
                                 tuple(lease.tensors), version)
            expected, gradients, dx = self.reference(module, current, x, dy)
            with patch.object(PreparedCUDAGraph, "__call__", replay):
                record = block.forward(x, current, version)
                sink = _Sink(version)
                actual_dx = block.backward(record, dy, current, sink)
            torch.cuda.synchronize()
            torch.testing.assert_close(record.output, expected)
            torch.testing.assert_close(actual_dx, dx)
            for key, value in gradients.items():
                torch.testing.assert_close(sink.gradients[key], value)
            record.release()
        self.assertEqual(replays, [*block._graphs, *block._graphs])


if __name__ == "__main__":
    unittest.main()
