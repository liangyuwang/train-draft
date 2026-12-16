"""DeepEP/DG adapter math and API wiring using explicit CPU substitutes.

These tests exercise real autograd and two-rank routing but not CUDA kernels.
"""
from contextlib import contextmanager
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.modeling.backends.deep_gemm import DeepGEMMGroupedLinear
from tierweave.modeling.gpt import GPTConfig
from tierweave.modeling.gpt.components.ffn import moe


class _Buffer:
    """Expanded stable routing with deliberately poisoned padding gates."""
    def __init__(self, group=None):
        self.group, self.runtime = group, object()
        self.allow_hybrid_mode = self.allow_multiple_reduction = True
        self.num_bytes = 100
        self.calls = []

    @staticmethod
    def get_buffer_size_hint(*args, **kwargs):
        return 1

    def gather(self, value):
        import torch.distributed as dist
        if self.group is None:
            return [value]
        gathered = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(gathered, value, group=self.group)
        return gathered

    def dispatch(self, x, topk_idx=None, topk_weights=None, **kwargs):
        import torch
        import torch.distributed as dist
        assert kwargs['async_with_compute_stream'] is False
        assert kwargs['allocate_on_comm_stream'] is False
        assert kwargs['defer_epilogue'] is False
        assert kwargs['do_expand'] and kwargs['do_zero_padding']
        self.calls.append('dispatch')
        cached = kwargs.get('handle')
        if cached is not None:
            assert topk_idx is None and topk_weights is None
            assert kwargs.get('do_cpu_sync') is not True
            gathered = self.gather(x.detach())
            received = x.new_zeros((len(cached.mapping), x.shape[1]))
            for row, route in enumerate(cached.mapping):
                if route is not None:
                    rank, token, _ = route
                    received[row] = gathered[rank][token]
            return received, None, None, cached, None
        assert kwargs['do_cpu_sync'] is True
        assert topk_weights.dtype == torch.float32 and topk_idx.dtype == torch.int64
        gathered = self.gather((x.detach(), topk_idx.detach(), topk_weights.detach()))
        rank = 0 if self.group is None else dist.get_rank(self.group)
        count = kwargs['num_experts'] // len(gathered)
        mapping, ends = [], []
        for expert in range(rank * count, (rank + 1) * count):
            for origin, (_, indices, _) in enumerate(gathered):
                for token, slot in (indices == expert).nonzero().tolist():
                    mapping.append((origin, token, slot))
            ends.append(len(mapping))
            while len(mapping) % kwargs['expert_alignment']:
                mapping.append(None)
        received = x.new_zeros((len(mapping), x.shape[1]))
        gates = torch.full((len(mapping),), float('nan'), dtype=torch.float32)
        for row, route in enumerate(mapping):
            if route is not None:
                origin, token, slot = route
                received[row] = gathered[origin][0][token]
                gates[row] = gathered[origin][2][token, slot]
        handle = SimpleNamespace(mapping=mapping, topk_idx=topk_idx, num_experts=kwargs['num_experts'],
                                 num_sms=2, psum_num_recv_tokens_per_expert=torch.tensor(ends, dtype=torch.int32))
        return received, None, gates, handle, None

    def combine(self, x, handle, topk_weights=None, **kwargs):
        import torch
        import torch.distributed as dist
        assert not kwargs['async_with_compute_stream'] and not kwargs['defer_epilogue']
        assert not kwargs['allocate_on_comm_stream']
        self.calls.append('combine')
        rank = 0 if self.group is None else dist.get_rank(self.group)
        gathered = self.gather((x.detach(), None if topk_weights is None else topk_weights.detach(), handle.mapping))
        output = x.new_zeros((handle.topk_idx.shape[0], x.shape[1]))
        gates = None if topk_weights is None else torch.zeros(handle.topk_idx.shape, dtype=torch.float32)
        for values, weights, mapping in gathered:
            for row, route in enumerate(mapping):
                if route is not None and route[0] == rank:
                    _, token, slot = route
                    output[token] += values[row]
                    if gates is not None:
                        gates[token, slot] += weights[row]
        return output, gates, None


@contextmanager
def _substitutes(buffer, distributed=False):
    import torch
    from tests.communication_substitutes import cpu_collectives, cpu_deep_ep
    ep, dg = ModuleType('deep_ep'), ModuleType('deep_gemm')
    ep.EPBuffer, ep.topk_idx_t = _Buffer, torch.int64
    dg.get_mk_alignment_for_contiguous_layout = lambda: 4
    calls = []
    real_tensor = torch.tensor

    def tensor(data, *args, **kwargs):
        # Stand in only for the explicitly bound CUDA control device.
        if kwargs.get('device') == torch.device('cuda', 0):
            kwargs['device'] = 'cpu'
        return real_tensor(data, *args, **kwargs)

    def gemm(a, b, out, layout, **kwargs):
        assert a.is_contiguous() and b.is_contiguous() and layout.dtype == torch.int32
        assert kwargs['ensure_zero_padding']
        calls.append((a.shape, b.shape))
        out.zero_()
        for expert in range(b.shape[0]):
            rows = layout == expert
            out[rows] = a[rows] @ b[expert].T

    def cpu_validate(x, parameters, width):
        if not isinstance(x, torch.Tensor) or x.ndim not in (2, 3) or x.shape[-1] != width:
            raise ValueError('invalid CPU substitute input')
        if any(p.device != x.device or p.dtype != x.dtype for p in parameters):
            raise ValueError('invalid CPU substitute parameters')

    dg.m_grouped_bf16_gemm_nt_contiguous = gemm
    with patch.dict(sys.modules, {'deep_ep': ep, 'deep_gemm': dg}), \
            patch.object(moe, '_validate_process_group', side_effect=lambda group, handle: handle), \
            patch.object(DeepGEMMGroupedLinear, 'validate_inputs', side_effect=cpu_validate), \
            patch.object(moe, 'bind_communication', side_effect=cpu_collectives), \
            patch('tierweave.communication.collectives.moe_routing.bind_deep_ep', side_effect=cpu_deep_ep), \
            patch('torch.distributed.get_backend', return_value='nccl'), \
            patch('torch.cuda.is_available', return_value=True), \
            patch('torch.cuda.get_device_capability', return_value=(9, 0)), \
            patch('torch.cuda.current_device', return_value=0), \
            patch('torch.tensor', side_effect=tensor):
        if distributed:
            yield calls, dg
        else:
            with patch('torch.distributed.get_rank', return_value=0), \
                    patch('torch.distributed.all_gather', side_effect=lambda out, x, **kw: out[0].copy_(x)):
                yield calls, dg


def _config():
    return GPTConfig(vocab_size=17, hidden_size=128, num_heads=2, intermediate_size=128, bias=False)


def _reference(config, experts=4, top_k=2):
    import torch
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, experts, bias=False)
            self.experts = torch.nn.ModuleDict({str(i): swiglu_mlp(config) for i in range(experts)})

        def forward(self, x):
            flat = x.reshape(-1, config.hidden_size)
            selected, ids = self.router(flat).float().topk(top_k, -1)
            gates = selected.softmax(-1).to(flat.dtype)
            out = flat * 0
            for index, expert in enumerate(self.experts.values()):
                for slot in range(top_k):
                    out = out + expert(flat) * ((ids[:, slot] == index) * gates[:, slot])[:, None]
            return out.reshape(x.shape)
    return Reference()


def _two_rank_worker(rank, init_file):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file, rank=rank, world_size=2)
    try:
        group = GroupSpec('experts', 'ep', (0, 1))
        buffer = _Buffer(dist.group.WORLD)
        torch.manual_seed(18)
        reference = _reference(_config()).float()
        # Rank 0 intentionally has no local tokens, but must participate in bwd.
        torch.manual_seed(31)
        all_x = torch.randn(5, 128) * .2
        expected = reference(all_x)
        expected.square().sum().backward()
        with _substitutes(buffer, distributed=True):
            actual = moe.build_deep_ep_deepgemm_moe(
                _config(), group, dist.group.WORLD, buffer=buffer,
                num_experts=4, max_tokens_per_rank=8,
            ).float()
            actual.load_state_dict({k: v for k, v in reference.state_dict().items() if k in actual.state_dict()})
            x = (all_x[:0] if rank == 0 else all_x).clone().requires_grad_()
            y = actual(x)
            torch.testing.assert_close(y, expected[:0] if rank == 0 else expected, atol=3e-7, rtol=2e-5)
            y.square().sum().backward()
            dist.all_reduce(actual.router.weight.grad)
            for name, value in actual.named_parameters():
                torch.testing.assert_close(value.grad, dict(reference.named_parameters())[name].grad,
                                           atol=3e-7, rtol=2e-4, msg=name)
            assert buffer.calls == ['dispatch', 'combine', 'dispatch', 'combine']
            # An invalid width on only one rank must reject on both ranks,
            # before entering the external dispatch protocol.
            invalid = all_x[:, :127] if rank == 0 else all_x
            try:
                actual(invalid)
            except ValueError as error:
                assert 'DeepEP ranks' in str(error)
            else:
                raise AssertionError('One-rank invalid input was not rejected collectively')
            assert buffer.calls == ['dispatch', 'combine', 'dispatch', 'combine']
    finally:
        dist.destroy_process_group()


class DeepGEMMImportTests(unittest.TestCase):
    def test_backend_import_is_inert_and_independent_of_engine_packages(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'deep_gemm', 'deep_ep', 'triton')
                or fullname.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training'))):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.modeling.backends.deep_gemm import DeepGEMMGroupedLinear
assert not any(name.startswith(('tierweave.inference', 'tierweave.runtime', 'tierweave.training')) for name in sys.modules)
"""
        result = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is not installed')
class DeepEPMoETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def build(self, buffer, **kwargs):
        return moe.build_deep_ep_deepgemm_moe(
            _config(), GroupSpec('ep', 'ep', (0,)), None, buffer=buffer,
            num_experts=4, max_tokens_per_rank=8, **kwargs,
        )

    def test_forward_backward_padding_empty_experts_and_top_one(self):
        import torch
        for top_k in (1, 2):
            with self.subTest(top_k=top_k), _substitutes(_Buffer()):
                torch.manual_seed(8)
                actual = self.build(_Buffer(), top_k=top_k).double()
                reference = _reference(_config(), top_k=top_k).double()
                reference.load_state_dict(actual.state_dict())
                x = (torch.randn(2, 2, 128, dtype=torch.float64) * .1).requires_grad_()
                xr = x.detach().clone().requires_grad_()
                y, yr = actual(x), reference(xr)
                torch.testing.assert_close(y, yr, atol=1e-12, rtol=1e-10)
                y.square().sum().backward()
                yr.square().sum().backward()
                torch.testing.assert_close(x.grad, xr.grad, atol=1e-12, rtol=1e-10)
                for name, value in actual.named_parameters():
                    # Wrapper intentionally accumulates weight gradients in FP32.
                    torch.testing.assert_close(value.grad, dict(reference.named_parameters())[name].grad,
                                               atol=3e-10, rtol=4e-5, msg=name)
                if top_k == 1:
                    self.assertEqual(torch.count_nonzero(actual.router.weight.grad).item(), 0)

    def test_empty_tokens_keep_all_backward_participants(self):
        import torch
        buffer = _Buffer()
        with _substitutes(buffer):
            module = self.build(buffer)
            x = torch.empty(0, 128, requires_grad=True)
            module(x).sum().backward()
            self.assertEqual(x.grad.shape, x.shape)
            for value in module.parameters():
                self.assertIsNotNone(value.grad)
                self.assertEqual(torch.count_nonzero(value.grad).item(), 0)
            self.assertEqual(buffer.calls, ['dispatch', 'combine', 'dispatch', 'combine'])

    def test_rebinding_repack_and_handles_survive_a_second_forward(self):
        import torch
        buffer = _Buffer()
        with _substitutes(buffer):
            module = self.build(buffer)
            x = torch.randn(3, 128) * .1
            original = dict(module.named_parameters())
            first = module(x)
            changed = {k: (v.detach() * .8).requires_grad_() for k, v in original.items()}
            second = torch.func.functional_call(module, changed, (x,), strict=True)
            reference = _reference(_config())
            reference.load_state_dict(changed)
            torch.testing.assert_close(second, reference(x), atol=2e-7, rtol=1e-5)
            first.sum().backward()
            second.sum().backward()
            self.assertTrue(all(v.grad is not None for v in changed.values()))
            self.assertEqual(list(module.named_buffers()), [])
            self.assertTrue(all(v.ndim == 2 for v in module.parameters()))

    def test_model_requires_exact_buffer_group_and_sufficient_capacity_at_construction(self):
        import torch.distributed as dist

        buffer, world = _Buffer(), object()
        with _substitutes(buffer), patch.object(dist, "group", SimpleNamespace(WORLD=world)):
            group = GroupSpec('ep', 'ep', (0,))
            options = dict(buffer=buffer, num_experts=4, max_tokens_per_rank=8)
            with self.assertRaisesRegex(ValueError, 'process group'):
                moe.build_deep_ep_deepgemm_moe(_config(), group, world, **options)
            buffer.group, buffer.num_bytes = world, 0
            with self.assertRaisesRegex(ValueError, 'capacity'):
                moe.build_deep_ep_deepgemm_moe(_config(), group, world, **options)
            self.assertEqual(buffer.calls, [])

    def test_invalid_capacity_binding_and_alignment_fail_before_dispatch(self):
        import torch
        buffer = _Buffer()
        with _substitutes(buffer) as (_, dg):
            module = self.build(buffer)
            with self.assertRaisesRegex(ValueError, 'Token count'):
                module(torch.randn(9, 128))
            dg.get_mk_alignment_for_contiguous_layout = lambda: 8
            with self.assertRaisesRegex(RuntimeError, 'alignment changed'):
                module(torch.randn(1, 128))
            dg.get_mk_alignment_for_contiguous_layout = lambda: 4
            buffer.runtime = None
            with self.assertRaisesRegex(RuntimeError, 'destroyed'):
                module(torch.randn(1, 128))
            self.assertEqual(buffer.calls, [])

    def test_retain_recompute_inject_fresh_complete_matrices(self):
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock

        for policy in ('retain', 'recompute'):
            buffer = _Buffer()
            with self.subTest(policy=policy), _substitutes(buffer):
                module = self.build(buffer)
                names = {name: name for name, _ in module.named_parameters()}
                block = FunctionalBlock(module, names, activation_policy=policy)
                module.to('meta')
                for version in (0, 1):
                    reference = _reference(_config())
                    x = (torch.randn(3, 128) * .1).requires_grad_()
                    expected = reference(x)
                    dy = torch.randn_like(expected)
                    expected.backward(dy)
                    lease = SimpleNamespace(version=version, released=False,
                                            tensors={k: v.detach().clone() for k, v in reference.named_parameters()})
                    record = block.forward(x.detach(), lease, version)
                    gradients = {}
                    sink = SimpleNamespace(parameter_version=lambda key: version,
                                           accumulate=lambda key, value: gradients.__setitem__(key, value.clone()))
                    dx = block.backward(record, dy, lease, sink)
                    torch.testing.assert_close(record.output, expected, atol=2e-7, rtol=2e-5)
                    torch.testing.assert_close(dx, x.grad, atol=2e-7, rtol=2e-5)
                    for name, value in reference.named_parameters():
                        torch.testing.assert_close(gradients[name], value.grad, atol=3e-7, rtol=2e-4, msg=name)
                    record.release()
                    self.assertTrue(all(value.is_meta for value in module.parameters()))

    def test_cpu_and_invalid_configuration_are_rejected(self):
        import torch
        with _substitutes(_Buffer()):
            backend = DeepGEMMGroupedLinear(device='cuda')
        with self.assertRaisesRegex(ValueError, 'BF16'):
            backend.validate_inputs(torch.randn(1, 128), (), 128)
        for config, kwargs in ((replace(_config(), bias=True), {}),
                               (_config(), {'top_k': True}), (_config(), {'max_tokens_per_rank': 0})):
            arguments = dict(buffer=None, num_experts=4, max_tokens_per_rank=8)
            arguments.update(kwargs)
            with self.assertRaises(ValueError):
                moe.build_deep_ep_deepgemm_moe(config, GroupSpec('ep', 'ep', (0,)), None, **arguments)

    def test_backend_preparation_rejects_unsupported_device_and_alignment(self):
        with _substitutes(_Buffer()) as (calls, dg):
            with self.assertRaisesRegex(ValueError, 'CUDA'):
                DeepGEMMGroupedLinear(device='cpu')
            dg.get_mk_alignment_for_contiguous_layout = lambda: 0
            with self.assertRaisesRegex(ValueError, 'alignment'):
                DeepGEMMGroupedLinear(device='cuda')
            self.assertEqual(calls, [])

    def test_bad_router_device_does_not_move_control_metadata(self):
        import torch
        buffer = _Buffer()
        with _substitutes(buffer):
            module = self.build(buffer)
            module.router.to('meta')
            with self.assertRaisesRegex(ValueError, 'DeepEP ranks'):
                module(torch.randn(2, 128))
            self.assertEqual(buffer.calls, [])

    def test_two_rank_backward_including_empty_origin(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_two_rank_worker, args=(str(Path(directory) / 'init'),), nprocs=2, join=True)


if __name__ == '__main__':
    unittest.main()
