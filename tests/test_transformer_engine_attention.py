"""TE CP wiring and DCS math; real kernels require two NVIDIA CUDA devices."""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec
from tierweave.modeling.backends import transformer_engine as te_backend
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.attention import softmax as attention


ROOT = Path(__file__).resolve().parents[1]


def _dcs_indices(length, rank, size, device=None):
    import torch

    chunks = torch.arange(length, device=device).chunk(2 * size)
    return torch.cat((chunks[rank], chunks[2 * size - rank - 1]))


@contextmanager
def _cpu_te_spy():
    """Replace TE's public kernel and CUDA boundary, retaining real autograd."""
    import torch
    import torch.distributed as dist

    calls, joins = [], []
    state = SimpleNamespace(enabled=False, calibration=False, parameters=False)
    manager = SimpleNamespace(is_fp8_enabled=lambda: state.enabled,
                              is_fp8_calibration=lambda: state.calibration,
                              with_fp8_parameters=lambda: state.parameters)
    stream = SimpleNamespace(device=torch.device("cuda", 0))

    class DotProductAttention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.options = kwargs
            calls.append(("construct", kwargs))

        def get_extra_state(self):
            # Real TE retains this checkpoint entry even outside FP8 mode.
            return torch.empty(0, dtype=torch.uint8)

        def set_extra_state(self, state):
            assert state.dtype == torch.uint8 and state.numel() == 0

        def forward(self, q, k, v, *, attn_mask_type):
            from torch.distributed.nn import functional as distributed

            calls.append(("forward", tuple(q.shape), attn_mask_type))
            group = self.options["cp_group"]
            size, rank = dist.get_world_size(group), dist.get_rank(group)
            packed = torch.stack((k, v))
            repeated = packed.unsqueeze(0).expand(size, *packed.shape).contiguous()
            gathered = distributed.all_to_all_single(
                torch.empty_like(repeated), repeated, group=group,
            ).unbind(0)
            # Rank r owns chunks r and 2P-r-1 of EACH sequence. Restore those
            # global positions before applying the causal mask to local Q.
            halves = [item.chunk(2, dim=2) for item in gathered]
            ordered = [item[0] for item in halves] + [item[1] for item in reversed(halves)]
            keys, values = torch.cat(ordered, dim=2).unbind(0)
            positions = _dcs_indices(size * q.shape[1], rank, size, q.device)
            visible = torch.arange(keys.shape[1], device=q.device)[None, :] <= positions[:, None]
            result = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
                attn_mask=visible, dropout_p=0.0,
            )
            return result.transpose(1, 2).flatten(2)

    package = ModuleType("transformer_engine")
    pytorch = ModuleType("transformer_engine.pytorch")
    quantization = ModuleType("transformer_engine.pytorch.quantization")
    pytorch.DotProductAttention = DotProductAttention
    quantization.FP8GlobalStateManager = manager
    package.pytorch = pytorch
    pytorch.quantization = quantization
    modules = {package.__name__: package, pytorch.__name__: pytorch,
               quantization.__name__: quantization}
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch("importlib.metadata.version", return_value="2.21.0"))
            stack.enter_context(patch.object(te_backend, "_check_qkv"))
            stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(
                wait_stream=lambda value: joins.append(value))))
            yield SimpleNamespace(calls=calls, joins=joins, state=state, stream=stream)
    finally:
        # Do not roll back all sys.modules: that can unload lazily imported
        # PyTorch Python modules while their native registrations remain alive.
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class TransformerEngineImportTests(unittest.TestCase):
    def test_catalog_and_configuration_validation_are_lazy(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if (fullname.split('.')[0] in ('torch', 'transformer_engine')
                            or fullname.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training'))):
                        raise AssertionError('Eager dependency import: ' + fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.modeling.backends.transformer_engine import TransformerEngineCPBackend
            from tierweave.core import GroupSpec
            from tierweave.modeling.gpt import GPTConfig, GPTComponents
            from tierweave.modeling.gpt.components import resolve_components
            factory = resolve_components(GPTComponents(attention='te_context_parallel'))['attention']
            group = GroupSpec('cp', 'module', (0, 1))
            for config, kwargs in (
                (GPTConfig(vocab_size=17, dropout=0.1), {}),
                (GPTConfig(vocab_size=17, hidden_size=10, num_heads=2), {}),
                (GPTConfig(vocab_size=17), {'cp_comm_type': 'inferred'}),
                (GPTConfig(vocab_size=17, hidden_size=24, num_heads=3), {'cp_comm_type': 'a2a'}),
            ):
                try:
                    factory(config, group, None, **kwargs)
                except ValueError:
                    pass
                else:
                    raise AssertionError((config, kwargs))
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class TransformerEngineWrapperTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=17, hidden_size=16, num_heads=2, num_layers=1)
        self.group = GroupSpec("cp", "module", (0, 1))
        self.process_group = object()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.spy = self.stack.enter_context(_cpu_te_spy())
        self.stack.enter_context(patch.object(attention, "_validate_process_group", return_value=self.process_group))
        self.stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))

    def build(self, **kwargs):
        return attention.build_transformer_engine_attention(
            self.config, self.group, self.process_group, cp_stream=self.spy.stream, **kwargs,
        )

    def test_parameter_initialization_rng_and_explicit_te_configuration(self):
        torch = self.torch
        for bias in (False, True):
            self.config = replace(self.config, bias=bias)
            for method in ("p2p", "all_gather", "a2a"):
                with self.subTest(bias=bias, method=method):
                    torch.manual_seed(83)
                    expected = attention.sdpa_attention(self.config)
                    after = torch.get_rng_state()
                    torch.manual_seed(83)
                    actual = self.build(cp_comm_type=method)
                    self.assertEqual(tuple(dict(actual.named_parameters())), tuple(dict(expected.named_parameters())))
                    for name, parameter in actual.named_parameters():
                        torch.testing.assert_close(parameter, dict(expected.named_parameters())[name], rtol=0, atol=0)
                        if name.endswith("weight"):
                            self.assertEqual(parameter.ndim, 2)
                    self.assertTrue(torch.equal(after, torch.get_rng_state()))
                    self.assertFalse(list(actual.named_buffers()))
                    self.assertIn("core_attention._extra_state", actual.state_dict())
                    extra_state = actual.state_dict()["core_attention._extra_state"]
                    self.assertEqual(extra_state.dtype, torch.uint8)
                    self.assertEqual(extra_state.numel(), 0)
                    options = actual.core_attention.options
                    self.assertEqual(options, dict(num_attention_heads=2, kv_channels=8,
                        attention_dropout=0.0, qkv_format="bshd", attn_mask_type="causal",
                        tp_size=1, sequence_parallel=False, cp_group=self.process_group,
                        cp_global_ranks=[0, 1], cp_stream=self.spy.stream, cp_comm_type=method))
                    self.assertIs(actual.parallel_group, self.group)
                    self.assertIs(actual.parallel_process_group, self.process_group)
                    self.assertIs(actual.parallel_stream, self.spy.stream)
                    self.assertEqual(actual.parallel_adapter, "transformer_engine")
                    self.assertIn("dual-chunk-swap", actual.parallel_signature)

    def test_version_and_process_backend_must_be_supported(self):
        with patch("torch.distributed.get_backend", return_value="gloo"), self.assertRaisesRegex(ValueError, "NCCL"):
            self.build()
        for version in ("2.20.0", "2.22.0", "3.0.0"):
            with self.subTest(version=version), patch("importlib.metadata.version", return_value=version):
                with self.assertRaisesRegex(ImportError, "2.21"):
                    self.build()
        self.assertEqual(self.spy.calls, [])

    def test_local_shape_and_tensor_subclasses_fail_before_projection(self):
        torch = self.torch
        model = self.build()

        class NonlocalTensor(torch.Tensor):
            pass

        invalid = (torch.empty(2, 0, 16), torch.empty(2, 3, 16), torch.empty(2, 4, 15),
                   torch.empty(2, 4, 16, dtype=torch.int64))
        with patch.object(model.qkv, "forward", side_effect=AssertionError("projection executed")):
            for hidden in invalid:
                with self.subTest(shape=hidden.shape), self.assertRaises(ValueError):
                    model(hidden)
            with self.assertRaises(TypeError):
                model(torch.empty(2, 4, 16).as_subclass(NonlocalTensor))
            model.qkv.weight = torch.nn.Parameter(model.qkv.weight.detach().as_subclass(NonlocalTensor))
            with self.assertRaises(TypeError):
                model(torch.empty(2, 4, 16))
        self.assertEqual(len(self.spy.calls), 1)

    def test_fp8_calibration_and_quantized_initialization_are_rejected(self):
        model = self.build()
        for flag in ("enabled", "calibration", "parameters"):
            with self.subTest(flag=flag):
                setattr(self.spy.state, flag, True)
                try:
                    with self.assertRaisesRegex(ValueError, "FP8"):
                        self.build()
                    with patch.object(model.qkv, "forward", side_effect=AssertionError("projection executed")):
                        with self.assertRaisesRegex(ValueError, "FP8"):
                            model(self.torch.empty(2, 4, 16))
                finally:
                    setattr(self.spy.state, flag, False)

    def test_forward_failure_still_joins_the_declared_cp_stream(self):
        model = self.build()
        error = RuntimeError("TE kernel failed")
        seen = []
        hook = model.core_attention.register_forward_pre_hook(lambda child, args: seen.append(child))
        self.addCleanup(hook.remove)
        with patch.object(model.core_attention, "forward", side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                model(self.torch.randn(2, 4, 16))
        self.assertIs(raised.exception, error)
        self.assertEqual(seen, [model.core_attention])
        self.assertEqual(self.spy.joins, [self.spy.stream])


def _exercise_training_adapter(rank, group, process_group, *, real, spy=None):
    import torch
    import torch.distributed as dist
    from tierweave.core.graph import Lane, Task, TaskContext
    from tierweave.modeling.gpt import build_gpt, use_components
    from tierweave.runtime.backends.torch import _run_action
    from tierweave.training.adapters.transformer_engine import (
        make_transformer_engine_invocation_factory, transformer_engine_fused_implementations,
    )

    device = torch.device("cuda", rank) if real else torch.device("cpu")
    backend_device = device if real else spy.stream.device
    config = GPTConfig(vocab_size=17, hidden_size=128 if real else 16, num_heads=2, num_layers=1)
    dtype = torch.bfloat16 if real else torch.float32
    length = 128 if real else 8
    indices = _dcs_indices(length, rank, group.size, device)
    torch.manual_seed(337)
    tokens = torch.randn(2, length, config.hidden_size, device=device, dtype=dtype)
    cotangent = torch.randn_like(tokens) / tokens.numel()
    reference = attention.eager_attention(config).to(device)
    tolerance = dict(rtol=5e-2, atol=2e-4) if real else dict(rtol=2e-4, atol=2e-6)
    finalizers = transformer_engine_fused_implementations()

    for method in ("p2p", "all_gather", "a2a"):
        for policy in ("retain", "recompute"):
            # Only the constructor's NCCL guard is replaced for the Gloo spy.
            construction = nullcontext() if real else patch("torch.distributed.get_backend", return_value="nccl")
            with construction:
                @use_components(attention=partial(
                    attention.build_transformer_engine_attention, group=group,
                    process_group=process_group, cp_comm_type=method,
                    cp_stream=None if real else spy.stream,
                ))
                def compose(builder):
                    return builder.component("attention")

                module = build_gpt(config, model_factory=compose).to("meta")
                assert module._tierweave_component_info.name == "te_context_parallel"
            call = make_transformer_engine_invocation_factory()(
                "attention", module, {name: name for name, _ in module.named_parameters()},
                activation_policy=policy,
            )
            for version in range(2):
                # Rebind each version into the SAME meta blueprint. A cached
                # projection weight, graph or numeric TE module would fail.
                weights = {name: parameter.detach().to(dtype=dtype).clone()
                           for name, parameter in reference.named_parameters()}
                reference.load_state_dict({name: value.float() for name, value in weights.items()})
                reference.zero_grad(set_to_none=True)
                expected_input = tokens.detach().float().requires_grad_()
                expected = reference(expected_input)
                expected.backward(cotangent.float())
                gradients = {}
                lease = SimpleNamespace(tensors=weights, released=False, version=version)
                sink = SimpleNamespace(parameter_version=lambda key: version,
                    accumulate=lambda key, value: gradients.__setitem__(key, value.clone()))
                local = tokens.index_select(1, indices).contiguous()
                local_gradient = cotangent.index_select(1, indices).contiguous()

                def run_phase(phase, action):
                    contract = call.plan.contract(phase)
                    context = TaskContext("attention/" + phase, {}, SimpleNamespace(device=backend_device),
                        lane=Lane.COMPUTE, communication_order=0, fused=contract)
                    task = Task(context.task_id, Lane.COMPUTE, action, communication_order=0, fused=contract)
                    value, error = _run_action(task, context, finalizers[0 if phase == "forward" else 1])
                    if error is not None:
                        raise error
                    return value

                count = len(spy.calls) if spy else 0
                record = run_phase("forward", lambda ctx: call.block.forward(local, lease, version, context=ctx))
                torch.testing.assert_close(record.output.float(), expected.index_select(1, indices),
                    **(dict(rtol=3e-2, atol=6e-3) if real else tolerance))
                grad_input = run_phase("backward", lambda ctx: call.block.backward(
                    record, local_gradient, lease, sink, context=ctx))
                torch.testing.assert_close(grad_input.float(), expected_input.grad.index_select(1, indices), **tolerance)
                for name, parameter in reference.named_parameters():
                    gradient = gradients[name].float()
                    dist.all_reduce(gradient, group=process_group)
                    torch.testing.assert_close(gradient, parameter.grad, **tolerance)
                assert all(parameter.is_meta for parameter in module.parameters())
                assert not list(module.named_buffers())
                if spy:
                    assert len(spy.calls) - count == (1 if policy == "retain" else 2)
                record.release()
                with torch.no_grad():
                    for parameter in reference.parameters():
                        parameter.add_(0.003)


def _worker(rank, rendezvous, real):
    import torch
    import torch.distributed as dist
    from tierweave.training.adapters import transformer_engine as adapter

    torch.set_num_threads(1)
    if real:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if real else "gloo", init_method=rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        group = GroupSpec("cp", "module", (0, 1))
        if real:
            _exercise_training_adapter(rank, group, None, real=True)
        else:
            with _cpu_te_spy() as spy, patch.object(adapter, "_streams", return_value=(("", None),)) as streams:
                streams.return_value = (("", spy.stream),)
                _exercise_training_adapter(rank, group, None, real=False, spy=spy)
                assert spy.joins and all(stream is spy.stream for stream in spy.joins)
    finally:
        dist.destroy_process_group()


def _launch_workers(test, *, real):
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="tierweave-te-cp-") as directory:
        rendezvous = (Path(directory) / "rendezvous").as_uri()
        workers = [subprocess.Popen(
            [sys.executable, "-B", "-m", "tests.test_transformer_engine_attention", "worker",
             str(rank), rendezvous, "real" if real else "spy"], cwd=ROOT, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) for rank in range(2)]
        try:
            results = [(worker.wait(timeout=120 if real else 60), worker.stdout.read()) for worker in workers]
            test.assertTrue(all(code == 0 for code, _ in results), "\n".join(output for _, output in results))
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.communicate(timeout=5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class TransformerEngineDistributedTests(unittest.TestCase):
    def test_two_rank_cpu_spy_dcs_gradients_meta_rebinding_and_training_policies(self):
        _launch_workers(self, real=False)

    def test_real_two_gpu_kernels_through_the_training_adapter(self):
        import torch
        from importlib.metadata import PackageNotFoundError, version

        if torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            self.skipTest("Real TE CP requires two NVIDIA CUDA devices")
        if not torch.distributed.is_nccl_available():
            self.skipTest("Real TE CP requires NCCL")
        if any(torch.cuda.get_device_capability(index)[0] < 8 for index in range(2)):
            self.skipTest("Real TE CP requires supported NVIDIA GPUs")
        try:
            installed = version("transformer-engine")
        except PackageNotFoundError:
            self.skipTest("Optional Transformer Engine is not installed")
        if installed.split(".")[:2] != ["2", "21"]:
            self.skipTest("This adapter targets Transformer Engine 2.21.x")
        _launch_workers(self, real=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4] == "real")
    else:
        unittest.main()
