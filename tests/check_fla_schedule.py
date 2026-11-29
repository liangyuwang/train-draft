#!/usr/bin/env python3
"""Host-only tests of the actual FLA scheduling and graph wiring code.

A tiny tensor adapter around the project's scalar AD engine replaces torch and a
causal toy module replaces FLA. These tests prove ordering, shared parameter,
state/gradient connectivity and checkpoint argument contracts only. They DO NOT
validate official FLA numerics, CUDA speed, or PyTorch checkpoint recomputation.
Those require the separate GPU experiment with the installed official packages.
"""
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
from math import prod
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared_gdn.autodiff import Value, backward, value
from shared_gdn.core import Config
from shared_gdn_cuda.torch import fla_schedule as scheduling
from shared_gdn_cuda.torch.fla_reference import parameter_count, state_size


def coordinates(shape):
    return product(*(range(size) for size in shape))


def offset(index, shape):
    out = 0
    for i, size in zip(index, shape):
        out = out * size + i
    return out


class Tensor:
    """Only the operations used by the real scheduler; views share AD leaves."""
    def __init__(self, data, shape, dtype="bf16", device="cuda:fake"):
        self.data, self.shape = list(data), tuple(shape)
        self.dtype, self.device = dtype, device
        assert len(self.data) == prod(self.shape)
    @property
    def ndim(self): return len(self.shape)
    @property
    def is_cuda(self): return self.device.startswith("cuda:")
    def numel(self): return len(self.data)
    def contiguous(self): return self
    def __getitem__(self, index):
        if not isinstance(index, int): raise TypeError("host fixture supports first-axis indexing")
        size = prod(self.shape[1:])
        return Tensor(self.data[index*size:(index+1)*size], self.shape[1:], self.dtype, self.device)
    def narrow(self, axis, start, size):
        shape = list(self.shape); shape[axis] = size
        indices = [tuple(i + start if k == axis else i for k, i in enumerate(coord))
                   for coord in coordinates(shape)]
        return Tensor([self.data[offset(coord, self.shape)] for coord in indices], shape, self.dtype, self.device)
    def unsqueeze(self, axis):
        shape = list(self.shape); shape.insert(axis, 1)
        return Tensor(self.data, shape, self.dtype, self.device)
    def new_zeros(self, shape, dtype=None):
        return Tensor([0.] * prod(shape), shape, dtype or self.dtype, self.device)
    def sum(self): return sum(self.data)
    def __add__(self, number):
        return Tensor([a + number for a in self.data], self.shape, self.dtype, self.device)


class Runtime:
    float32 = "fp32"
    bfloat16 = "bf16"
    def __init__(self, grad_enabled=True): self.grad_enabled = grad_enabled
    def is_grad_enabled(self): return self.grad_enabled
    @staticmethod
    def cat(tensors, dim=0):
        shape = list(tensors[0].shape)
        shape[dim] = sum(t.shape[dim] for t in tensors)
        data = []
        for coord in coordinates(shape):
            local = list(coord)
            for tensor in tensors:
                if local[dim] < tensor.shape[dim]:
                    data.append(tensor.data[offset(local, tensor.shape)]); break
                local[dim] -= tensor.shape[dim]
        return Tensor(data, shape, tensors[0].dtype, tensors[0].device)
    @classmethod
    def stack(cls, tensors, dim=0):
        return cls.cat([t.unsqueeze(dim) for t in tensors], dim)


class ToyModule:
    def __init__(self): self.calls = []
    def __call__(self, x, params, cfg, initial, *, mode, chunk_size):
        assert cfg.loops == 1 and mode == "chunk"
        assert initial.dtype == "fp32"
        batch = x.shape[0] if x.ndim == 3 else 1
        length = x.shape[-2]
        dim, size = cfg.dim, state_size(cfg)
        self.calls.append((params, x.shape, initial, cfg, chunk_size))
        out, last = [], []
        for b in range(batch):
            state = list(initial.data[b*size:(b+1)*size])
            for token in range(length):
                row = x.data[(b*length+token)*dim:(b*length+token+1)*dim]
                # A causal nonlinear test module whose final output depends on
                # every earlier token, the initial cache and the shared weights.
                state = [.7*s + row[j % dim]*params.data[j] + .03*row[j % dim]**2
                         for j, s in enumerate(state)]
                out.extend(row[d] + state[d]*params.data[(d+1) % size] + .02*state[-1]
                           for d in range(dim))
            last.extend(state)
        return Tensor(out, x.shape, x.dtype), Tensor(last, initial.shape, "fp32")


class CheckpointRecorder:
    def __init__(self): self.early_stop = None; self.calls = []
    @contextmanager
    def context(self, enabled):
        previous = self.early_stop
        self.early_stop = enabled
        try: yield
        finally: self.early_stop = previous
    def checkpoint(self, function, *args, **kwargs):
        assert self.early_stop is False
        assert kwargs == {"use_reentrant": False}
        output = function(*args)
        self.calls.append((function, args, output))
        return output


def inputs(cfg, length=7, batch=2, batched=True):
    shape = (batch, length, cfg.dim) if batched else (length, cfg.dim)
    x = Tensor([Value(.03*(i % 11 - 4)) for i in range(prod(shape))], shape)
    params = Tensor([Value(.1+.002*(i % 7)) for i in range(parameter_count(cfg))],
                    (parameter_count(cfg),))
    state_shape = ((cfg.loops, batch, state_size(cfg)) if batched
                   else (cfg.loops, state_size(cfg)))
    initial = Tensor([Value(.02*(i % 13 - 4)) for i in range(prod(state_shape))], state_shape, "fp32")
    return x, params, initial


class ScheduleContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(dim=3, heads=1, key_dim=2, value_dim=2, conv_size=3, loops=3)

    def run_schedule(self, cfg, *, schedule, checkpoint_mode="none", length=7,
                     batch=2, batched=True, initial_none=False, grad_enabled=True):
        x, p, s = inputs(cfg, length, batch, batched)
        module, record = ToyModule(), CheckpointRecorder()
        with patch.object(scheduling, "_runtime", return_value=Runtime(grad_enabled)), \
             patch.object(scheduling, "fla_loop", module), \
             patch.object(scheduling, "_checkpoint_api", return_value=(record.checkpoint, record.context)) as api:
            y, last = scheduling.fla_schedule(x, p, cfg, None if initial_none else s,
                schedule=schedule, window_size=3, checkpoint_mode=checkpoint_mode)
            api_calls = api.call_count
        return x, p, s, y, last, module, record, api_calls

    def test_output_cache_and_all_vjps_equal_across_schedules(self):
        for batched in (False, True):
            for conv_size in (1, 3):
                for loops in (1, 4, 16):
                    cfg = replace(self.cfg, conv_size=conv_size, loops=loops)
                    reference = None
                    for schedule in scheduling.SCHEDULES:
                        result = self.run_schedule(cfg, schedule=schedule, batched=batched)
                        x, p, s, y, last, module, _, _ = result
                        roots = y.data + last.data
                        backward(roots, [.3 + .001*i for i in range(len(roots))])
                        observed = ([value(v) for v in roots], [v.grad for v in x.data+p.data+s.data])
                        if reference is None: reference = observed
                        else:
                            for actuals, expecteds in zip(observed, reference):
                                for actual, expected in zip(actuals, expecteds):
                                    self.assertAlmostEqual(actual, expected, delta=1e-9)
                        self.assertTrue(all(call[0] is p for call in module.calls))
                        self.assertTrue(all(call[3].loops == 1 for call in module.calls))
                        self.assertEqual(last.shape, s.shape)
                        self.assertEqual(last.dtype, "fp32")

    def test_last_token_vjp_reaches_first_token_and_every_loop_initial(self):
        x, p, s, y, last, *_ = self.run_schedule(self.cfg, schedule="window_major", batch=1)
        backward(y.data[-1])
        self.assertNotEqual(x.data[0].grad, 0.)
        self.assertNotEqual(p.data[0].grad, 0.)
        size = state_size(self.cfg)
        for loop in range(self.cfg.loops):
            self.assertTrue(any(v.grad != 0 for v in s.data[loop*size:(loop+1)*size]))

    def test_window_order_and_cache_identity(self):
        for schedule in scheduling.SCHEDULES:
            _, _, s, _, _, module, _, _ = self.run_schedule(self.cfg, schedule=schedule, batch=1)
            seen = []
            # Cache leaf identity identifies each logical loop's first unit.
            state_first_nodes = {id(s.data[loop*state_size(self.cfg)]): loop for loop in range(self.cfg.loops)}
            counters = [0]*self.cfg.loops
            for _, shape, entry, _, _ in module.calls:
                first = entry.data[0]
                loop = state_first_nodes.get(id(first))
                # Find the loop through graph ancestry for successor caches.
                if loop is None:
                    ancestry = [first]; ids = set()
                    while ancestry:
                        node = ancestry.pop()
                        if id(node) in ids: continue
                        ids.add(id(node))
                        ancestry.extend(parent for parent, _ in getattr(node, "parents", ()))
                    candidates = [number for leaf, number in state_first_nodes.items() if leaf in ids]
                    # Higher loop outputs also depend on lower loop histories:
                    # the greatest initial-loop index is this unit's own state.
                    loop = max(candidates)
                seen.append((loop, counters[loop], shape[-2]))
                counters[loop] += 1
            expected = ([(loop, 0, 7) for loop in range(3)] if schedule == "loop_major" else
                        [(loop, w, n) for loop in range(3) for w, n in enumerate((3, 3, 1))]
                        if schedule == "loop_major_windowed" else
                        [(loop, w, n) for w, n in enumerate((3, 3, 1)) for loop in range(3)])
            self.assertEqual(seen, expected)

    def test_checkpoint_contract_and_replay_closure_does_not_read_latest_cache(self):
        for schedule in scheduling.SCHEDULES:
            x, p, s, y, last, module, record, api_calls = self.run_schedule(
                self.cfg, schedule=schedule, checkpoint_mode="module")
            self.assertEqual(api_calls, 1)
            self.assertEqual(len(record.calls), 3 if schedule == "loop_major" else 9)
            for function, arguments, original in record.calls:
                self.assertIs(arguments[1], p)
                with patch.object(scheduling, "fla_loop", module):
                    replayed = function(*arguments)
                self.assertEqual([[value(v) for v in t.data] for t in replayed],
                                 [[value(v) for v in t.data] for t in original])
            backward(y.data + last.data)
            self.assertNotEqual(p.data[0].grad, 0.)
            self.assertNotEqual(x.data[0].grad, 0.)
            self.assertNotEqual(s.data[0].grad, 0.)

    def test_fp32_gradient_policy_reuses_storage_and_rejects_stale_checkpoint_replay(self):
        x,p,initial=inputs(self.cfg)
        p.dtype='fp32'
        storage=Tensor(p.data,p.shape,'bf16')
        storage.requires_grad=False
        storage._version=0
        module,recorder=ToyModule(),CheckpointRecorder()
        def projected(*args,**kwargs):
            self.assertEqual(kwargs.pop('gradient_policy'),'fp32')
            self.assertIs(kwargs.pop('weight_storage'),storage)
            self.assertIs(args[1],p)
            return module(*args,**kwargs)
        with patch.object(scheduling,'_runtime',return_value=Runtime()), \
             patch.object(scheduling,'fla_loop',side_effect=projected), \
             patch.object(scheduling,'_checkpoint_api',return_value=(recorder.checkpoint,recorder.context)):
            scheduling.fla_schedule(x,p,self.cfg,initial,schedule='window_major',window_size=3,
                checkpoint_mode='module',gradient_policy='fp32',weight_storage=storage)
            self.assertEqual(len(recorder.calls),self.cfg.loops*3)
            function,args,_=recorder.calls[0]
            function(*args)
            storage._version+=1
            with self.assertRaisesRegex(RuntimeError,'storage changed'):
                function(*args)

    def test_no_grad_bypasses_checkpoint_import(self):
        *_, record, api_calls = self.run_schedule(self.cfg, schedule="window_major",
            checkpoint_mode="module", grad_enabled=False)
        self.assertEqual(api_calls, 0)
        self.assertFalse(record.calls)

    def test_empty_input_and_zero_batch_do_not_dispatch_modules(self):
        for length, batch in ((0, 2), (7, 0)):
            for schedule in scheduling.SCHEDULES:
                x, _, s, y, last, module, record, _ = self.run_schedule(
                    self.cfg, schedule=schedule, length=length, batch=batch)
                self.assertEqual(y.shape, x.shape)
                self.assertIs(last, s)
                self.assertFalse(module.calls)
                self.assertFalse(record.calls)

    def test_missing_initial_allocates_independent_fp32_states(self):
        for schedule in scheduling.SCHEDULES:
            _, _, s, _, last, module, *_ = self.run_schedule(self.cfg, schedule=schedule, initial_none=True)
            self.assertEqual(last.shape, s.shape)
            self.assertEqual(last.dtype, "fp32")
            self.assertTrue(all(call[2].dtype == "fp32" for call in module.calls))

    def test_input_validation(self):
        x, p, s = inputs(self.cfg)
        bad = Tensor(p.data[:-1], (p.numel()-1,))
        with patch.object(scheduling, "_runtime", return_value=Runtime()):
            for kwargs in ({"window_size": 0}, {"window_size": True}, {"schedule": "wrong"},
                           {"checkpoint_mode": "wrong"}, {"chunk_size": 8}):
                with self.assertRaises(ValueError): scheduling.fla_schedule(x, p, self.cfg, s, **kwargs)
            with self.assertRaises(ValueError): scheduling.fla_schedule(x, bad, self.cfg, s)
            with self.assertRaises(ValueError):
                scheduling.fla_schedule(x, p, self.cfg, Tensor(s.data, s.shape, "bf16"))

    def test_pure_metadata_and_checkpoint_grain(self):
        for loops in (1, 4, 16):
            cfg = replace(self.cfg, loops=loops)
            for schedule in scheduling.SCHEDULES:
                plan = scheduling.schedule_plan(cfg, 129, 64, schedule, "module", chunk_size=64)
                count = loops if schedule == "loop_major" else 3*loops
                self.assertEqual(plan["unit_calls"], count)
                self.assertEqual(plan["checkpoint_calls_if_grad_enabled"], count)
                self.assertTrue(plan["chunk_aligned_windows"])
                self.assertFalse(plan["checkpoint_early_stop"])
                self.assertEqual(plan["state_elements_per_batch"], loops*state_size(cfg))
        plan = scheduling.schedule_plan(self.cfg, 7, 3, "window_major")
        self.assertFalse(plan["chunk_aligned_windows"])
        self.assertEqual(plan["windows"], [[0, 3], [3, 6], [6, 7]])
        self.assertEqual(scheduling.schedule_plan(self.cfg, 0)["unit_calls"], 0)


if __name__ == "__main__":
    unittest.main()
