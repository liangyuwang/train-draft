#!/usr/bin/env python3
"""Host-only FLA precision contract/dispatch checks, not GPU or numeric FLA tests."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from shared_gdn_cuda.torch import fla_reference as reference
from shared_gdn_cuda.torch import test_mixed_precision as mixed


class Tensor:
    def __init__(self, shape, dtype, device='cuda:0'):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.ndim, self.is_cuda = len(self.shape), device.startswith('cuda')

    def new_zeros(self, shape, dtype=None):
        return Tensor(shape, dtype or self.dtype, self.device)

    def contiguous(self):
        return self

    def unsqueeze(self, dim):
        shape = list(self.shape); shape.insert(dim, 1)
        return Tensor(shape, self.dtype, self.device)

    def squeeze(self, dim):
        assert self.shape[dim] == 1
        shape = list(self.shape); shape.pop(dim)
        return Tensor(shape, self.dtype, self.device)

    def __getitem__(self, indices):
        if not isinstance(indices, tuple):
            indices = (indices,)
        shape = [size for i, size in enumerate(self.shape)
                 if i >= len(indices) or not isinstance(indices[i], int)]
        return Tensor(shape, self.dtype, self.device)

    def split(self, size, dim):
        assert size == 1
        shape = list(self.shape); shape[dim] = 1
        return [Tensor(shape, self.dtype, self.device) for _ in range(self.shape[dim])]

    def sum(self):
        return 1

    def __add__(self, other):
        assert other == 0
        return self


class PrecisionContractTest(unittest.TestCase):
    def setUp(self):
        self.cfg = types.SimpleNamespace(dim=4, loops=2, heads=1, key_dim=2, value_dim=2, conv_size=2)
        self.calls = []
        self.grad_enabled = False
        self.torch = types.SimpleNamespace(float32='float32', bfloat16='bfloat16',
                                          is_grad_enabled=lambda: self.grad_enabled, cat=self.cat)
        self.chunk, self.recurrent = object(), object()

    @staticmethod
    def cat(values, dim):
        shape = list(values[0].shape)
        shape[dim] = sum(value.shape[dim] for value in values)
        return Tensor(shape, values[0].dtype)

    def execute(self, dtype, shape, mode='chunk', cache_dtype='float32', supplied_cache=True):
        x, p = Tensor(shape, dtype), Tensor((128,), dtype)
        cache_shape = (2, 10) if len(shape) == 2 else (2, shape[0], 10)
        initial = Tensor(cache_shape, cache_dtype) if supplied_cache else None

        def run(label):
            def execute(torch, functional, operator, value, weights, cfg, state, chunk_size, decode):
                self.calls.append((label, operator, value.shape, state.shape, value.dtype, state.dtype, decode))
                return Tensor(value.shape, value.dtype), Tensor(state.shape, state.dtype)
            return execute

        with patch.object(reference, '_dependencies', return_value=(self.torch, None, None, None, None, self.chunk, self.recurrent)), \
             patch.object(reference, 'unpack_parameters', return_value={}), \
             patch.object(reference, '_loop', side_effect=run('legacy')), \
             patch.object(reference, '_batch_loop', side_effect=run('batch')), \
             patch.object(reference, '_mixed_loop', side_effect=run('mixed')):
            return reference.fla_loop(x, p, self.cfg, initial=initial, mode=mode)

    def test_metadata_discloses_distinct_rounding(self):
        contract = reference.fla_precision_contract('torch.bfloat16')
        self.assertEqual(contract['operator_qkv_dtype'], 'bfloat16')
        self.assertEqual(contract['recurrent_and_conv_cache_dtype'], 'float32')
        self.assertGreaterEqual(len(contract['native_rounding_differences']), 3)
        self.assertFalse(contract['upstream_state_precision']['public_global_dot_precision_control'])
        self.assertFalse(contract['upstream_state_precision']['torch_tf32_flag_controls_triton'])
        self.assertEqual(reference.fla_precision_contract()['native_rounding_differences'], [])
        with self.assertRaises(ValueError): reference.fla_precision_contract('float16')

    def test_legacy_bf16_is_explicit_batch_in_core(self):
        y, state = self.execute('bfloat16', (7, 4))
        self.assertEqual((y.shape, state.shape), ((7, 4), (2, 10)))
        self.assertEqual(self.calls[0][2:6], ((1, 7, 4), (2, 1, 10), 'bfloat16', 'float32'))

    def test_native_batch_dispatch_and_default_fp32_cache(self):
        y, state = self.execute('bfloat16', (16, 7, 4), supplied_cache=False)
        self.assertEqual((y.dtype, state.dtype), ('bfloat16', 'float32'))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][0], 'mixed')
        self.assertEqual(self.calls[0][2], (16, 7, 4))

    def test_bf16_decode_slices_time_axis(self):
        y, state = self.execute('bfloat16', (3, 5, 4), mode='decode')
        self.assertEqual((y.shape, state.shape), ((3, 5, 4), (2, 3, 10)))
        self.assertEqual(len(self.calls), 5)
        self.assertTrue(all(row[1] is self.recurrent and row[2] == (3, 1, 4) and row[-1] for row in self.calls))

    def test_fp32_preserves_existing_dispatch(self):
        for shape, label in (((7, 4), 'legacy'), ((1, 7, 4), 'legacy'), ((3, 7, 4), 'batch')):
            self.calls.clear()
            y, _ = self.execute('float32', shape)
            self.assertEqual(y.shape, shape)
            self.assertEqual(self.calls[0][0], label)

    def test_fp32_decode_preserves_existing_dispatch(self):
        for shape,label in (((5,4),'legacy'),((1,5,4),'legacy'),((3,5,4),'batch')):
            self.calls.clear()
            y,state=self.execute('float32',shape,mode='decode')
            self.assertEqual(y.shape,shape)
            self.assertEqual(len(self.calls),5)
            self.assertTrue(all(row[0]==label and row[1] is self.recurrent and row[-1]
                                for row in self.calls))

    def test_empty_inputs_do_not_call_operator(self):
        for shape in ((0, 4), (3, 0, 4), (0, 7, 4)):
            y, state = self.execute('bfloat16', shape)
            self.assertEqual(y.shape, shape)
            self.assertEqual(state.dtype, 'float32')
        self.assertFalse(self.calls)

    def test_bf16_cache_and_training_decode_rejected(self):
        with self.assertRaises(ValueError): self.execute('bfloat16', (3, 7, 4), cache_dtype='bfloat16')
        self.grad_enabled = True
        with self.assertRaises(RuntimeError): self.execute('bfloat16', (3, 7, 4), mode='decode')

    def test_operator_checks_output_and_state_dtype_separately(self):
        q, v, gate, state = Tensor((2, 3, 1, 2), 'bfloat16'), Tensor((2, 3, 1, 2), 'bfloat16'), Tensor((2, 3, 1), 'float32'), Tensor((2, 1, 2, 2), 'float32')
        def operator(**kwargs): return v, state
        with patch.object(reference, '_operator_flags', return_value={}):
            self.assertEqual(reference._operator_call(operator, q, q, v, gate, gate, state, self.cfg, 64, False), (v, state))
            with self.assertRaises(RuntimeError):
                reference._operator_call(lambda **kwargs: (v, Tensor(state.shape, 'bfloat16')),
                                         q, q, v, gate, gate, state, self.cfg, 64, False)

    def test_gpu_suite_budgets_explicit_and_validated(self):
        args = mixed.parse_args([])
        self.assertEqual((args.bf16_atol, args.bf16_rtol), (.02, .03))
        self.assertEqual((args.bf16_grad_atol, args.bf16_grad_rtol), (.05, .08))
        for option in ('--bf16-atol', '--bf16-rtol', '--fla-atol', '--fla-grad-rtol', '--schedule-atol'):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mixed.parse_args([option+'=nan'])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): mixed.parse_args(['--long-length=-1'])


if __name__ == '__main__':
    print('HOST-ONLY FLA dtype/dispatch metadata; no torch/FLA numerical or GPU execution.', flush=True)
    unittest.main()
