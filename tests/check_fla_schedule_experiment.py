#!/usr/bin/env python3
"""Host-only workload, timing, and reporting contracts for FLA scheduling.

Uses stdlib metadata-only tensors and a recording runtime. No FLA numerics,
CUDA execution, GPU memory, or hardware traffic is simulated as a result.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from shared_gdn.core import Config
from shared_gdn_cuda.torch import fla_schedule_experiment as experiment
from shared_gdn_cuda.torch import benchmark_fla_schedule as benchmark


class Tensor:
    def __init__(self, shape, signature, dtype='float32', device='cpu'):
        self.shape, self.signature = tuple(shape), signature
        self.dtype, self.device = dtype, device
        self.requires_grad = False
        self._version = 0

    def __mul__(self, scale):
        return Tensor(self.shape, ('scaled', self.signature, scale), self.dtype, self.device)

    def to(self, *, dtype, device):
        return Tensor(self.shape, self.signature, dtype, device)

    def float(self):
        return self.to(dtype='float32',device=self.device)

    def detach(self):
        result=Tensor(self.shape,self.signature,self.dtype,self.device)
        result._version=self._version
        return result

    def requires_grad_(self, flag):
        self.requires_grad = flag
        return self


class Generator:
    def __init__(self, device):
        assert device == 'cpu'
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


class Runtime:
    float32, bfloat16 = 'float32', 'bfloat16'
    Generator = Generator

    def __init__(self):
        self.grad_enabled = True
        self.calls = []
        self.autograd = types.SimpleNamespace(grad=self.grad)
        self.cuda = types.SimpleNamespace(
            synchronize=lambda device: self.record('sync', device),
            memory_allocated=lambda device: self.record('allocated', device, answer=100),
            memory_reserved=lambda device: self.record('reserved', device, answer=160),
            reset_peak_memory_stats=lambda device: self.record('reset_peak', device),
            max_memory_allocated=lambda device: self.record('peak_allocated', device, answer=180),
            max_memory_reserved=lambda device: self.record('peak_reserved', device, answer=256),
            Event=self.event)

    def record(self, name, *args, answer=None):
        self.calls.append((name,) + args)
        return answer

    @staticmethod
    def randn(shape, *, generator, dtype):
        return Tensor(shape, ('randn', generator.seed), dtype)

    @staticmethod
    def tensor(values, *, dtype, device):
        return Tensor((len(values),), ('values', tuple(values)), dtype, device)

    @contextmanager
    def enabled(self, flag):
        previous = self.grad_enabled
        self.grad_enabled = flag
        try:
            yield
        finally:
            self.grad_enabled = previous

    def no_grad(self):
        return self.enabled(False)

    def enable_grad(self):
        return self.enabled(True)

    def grad(self, outputs, inputs, cotangents):
        self.calls.append(('grad', outputs, inputs, cotangents, self.grad_enabled))
        return tuple(Tensor(x.shape, ('gradient', x.signature), x.dtype, x.device) for x in inputs)

    def event(self, *, enable_timing):
        assert enable_timing
        runtime = self
        identity = sum(call[0] == 'new_event' for call in self.calls)
        self.calls.append(('new_event', identity))
        return types.SimpleNamespace(record=lambda: runtime.record('event', identity),
                                     elapsed_time=lambda end: 2.5)


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(dim=3, heads=1, key_dim=2, value_dim=3, loops=1, conv_size=2)
        self.runtime = Runtime()

    def make(self, cfg=None):
        return experiment.make_workload(self.runtime, cfg or self.cfg, 2, 5, 42, 'cuda:0')

    def test_shared_inputs_independent_of_loop_count(self):
        one, many = self.make(), self.make(replace(self.cfg, loops=16))
        for name in ('x', 'params', 'dy'):
            self.assertEqual(one[name].signature, many[name].signature)
            self.assertEqual(one[name].shape, many[name].shape)
        self.assertEqual(one['initial'].shape[0], 1)
        self.assertEqual(many['initial'].shape[0], 16)

    def test_storage_and_state_contract(self):
        workload = self.make()
        for name in ('x', 'weight_storage', 'dy'):
            self.assertEqual(workload[name].dtype, 'bfloat16')
        for name in ('params', 'initial', 'dstate'):
            self.assertEqual(workload[name].dtype, 'float32')
        self.assertTrue(all(workload[name].device == 'cuda:0' for name in
                            ('x','params','weight_storage','initial','dy','dstate')))
        self.assertEqual(workload['gradient_policy'],'fp32')
        self.assertFalse(workload['weight_storage'].requires_grad)
        for name in ('x', 'params', 'initial'):
            self.assertTrue(workload[name].requires_grad)
        self.assertFalse(workload['dy'].requires_grad)
        self.assertFalse(workload['dstate'].requires_grad)

    def test_nonzero_state_and_unscaled_cotangents(self):
        workload = self.make()
        self.assertEqual(workload['initial'].signature, ('scaled', ('randn', 65), .01))
        self.assertEqual(workload['dy'].signature, ('scaled', ('randn', 79), 1.))
        self.assertEqual(workload['dstate'].signature, ('scaled', ('randn', 83), 1.))

    def test_invalid_empty_workload(self):
        for batch, length in ((0, 5), (2, 0), (-1, 1), (1, -1)):
            with self.assertRaises(ValueError):
                experiment.make_workload(self.runtime, self.cfg, batch, length, 1, 'cuda:0')

    def test_metadata_declares_capacity_not_traffic(self):
        metadata = experiment.workload_metadata(self.cfg, 2, 5, 42, 64, 64)
        self.assertEqual(metadata['dtype'], 'bfloat16')
        self.assertEqual(metadata['state_dtype'], 'float32')
        self.assertEqual(metadata['weight_copies_per_workload'], 1)
        self.assertEqual(metadata['hidden_bytes'], 2 * 5 * 3 * 2)
        self.assertEqual(metadata['shared_parameter_storage_bytes'], metadata['parameter_count'] * 2)
        self.assertEqual(metadata['shared_parameter_gradient_dtype'],'float32')
        self.assertEqual(metadata['gradient_policy'],'fp32')
        self.assertEqual(metadata['master_parameter_bytes'],metadata['parameter_count']*4)
        self.assertNotIn('dram_bytes', metadata)
        json.dumps(metadata, allow_nan=False)

    def test_legacy_storage_is_an_explicit_diagnostic_policy(self):
        workload=experiment.make_workload(self.runtime,self.cfg,2,5,42,'cuda:0',gradient_policy='bf16')
        self.assertEqual(workload['params'].dtype,'bfloat16')
        self.assertEqual(workload['weight_storage'].dtype,'bfloat16')
        self.assertEqual(experiment._precision_options(workload),{})
        metadata=experiment.workload_metadata(self.cfg,2,5,42,64,64,gradient_policy='bf16')
        self.assertIn('bfloat16',metadata['shared_parameter_gradient_dtype'])
        self.assertEqual(metadata['master_parameter_bytes'],0)

    def test_shared_storage_or_master_changes_fail_before_forward(self):
        for name in ('params','weight_storage'):
            workload=self.make()
            self.assertIs(experiment._precision_options(workload)['weight_storage'],workload['weight_storage'])
            workload[name]._version+=1
            with self.assertRaisesRegex(RuntimeError,'changed'):
                experiment._precision_options(workload)


class PhaseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(dim=3, heads=1, key_dim=2, value_dim=3, loops=1, conv_size=2)
        self.runtime = Runtime()
        self.workload = experiment.make_workload(self.runtime, self.cfg, 2, 5, 42, "cuda:0")
        self.options = dict(schedule='window_major', window_size=64,
                            checkpoint_mode='module', chunk_size=64)
        self.output = (Tensor((2, 5, 3), 'output', 'bfloat16', 'cuda:0'),
                       Tensor(self.workload['initial'].shape, 'cache', 'float32', 'cuda:0'))

    def forward(self, x, params, cfg, initial, **options):
        self.runtime.calls.append(('forward', x, params, cfg, initial, options, self.runtime.grad_enabled))
        return self.output

    def prepare(self, phase):
        return experiment.prepare_phase(self.runtime, self.workload, self.cfg, phase=phase, **self.options)

    def test_backward_prepares_full_forward_before_callable(self):
        with patch.object(experiment, 'fla_schedule', self.forward):
            call = self.prepare('backward')
            self.assertEqual([x[0] for x in self.runtime.calls], ['forward'])
            result = call()
        self.assertEqual(len(result), 3)
        forward, grad = self.runtime.calls
        self.assertIs(forward[1], self.workload['x'])
        self.assertIs(forward[2], self.workload['params'])
        self.assertIs(forward[4], self.workload['initial'])
        self.assertEqual(forward[5],dict(self.options,gradient_policy='fp32',
                                        weight_storage=self.workload['weight_storage']))
        self.assertTrue(forward[6])
        self.assertIs(grad[1], self.output)
        self.assertEqual(grad[2], tuple(self.workload[k] for k in ('x', 'params', 'initial')))
        self.assertEqual(grad[3], (self.workload['dy'], self.workload['dstate']))
        self.assertTrue(grad[4])

    def test_training_does_all_work_inside_callable(self):
        with patch.object(experiment, 'fla_schedule', self.forward):
            call = self.prepare('forward_backward')
            self.assertEqual(self.runtime.calls, [])
            call()
        self.assertEqual([x[0] for x in self.runtime.calls], ['forward', 'grad'])

    def test_prefill_does_not_create_autograd_graph(self):
        with patch.object(experiment, 'fla_schedule', self.forward):
            call = self.prepare('prefill')
            self.assertEqual(self.runtime.calls, [])
            self.assertIs(call(), self.output)
        self.assertEqual(len(self.runtime.calls), 1)
        self.assertFalse(self.runtime.calls[0][6])
        self.assertTrue(self.runtime.grad_enabled)

    def test_invalid_phase_rejected_without_execution(self):
        with self.assertRaises(ValueError):
            self.prepare('decode')
        self.assertEqual(self.runtime.calls, [])


class MeasurementTests(unittest.TestCase):
    def test_setup_and_graph_not_inside_timing(self):
        runtime = Runtime()
        def prepare():
            runtime.record('prepare_graph')
            return lambda: runtime.record('phase', answer=('outputs',))
        with patch.object(experiment.time, 'perf_counter', side_effect=[100., 100.004]):
            row = experiment.measure_once(runtime, prepare, 'cuda:0')
        names = [call[0] for call in runtime.calls]
        self.assertLess(names.index('prepare_graph'), names.index('reset_peak'))
        self.assertLess(names.index('reset_peak'), names.index('event'))
        self.assertEqual(names[names.index('phase')-1], 'event')
        self.assertEqual(names[names.index('phase')+1], 'event')
        self.assertEqual(row['resident_allocated_bytes'], 100)
        self.assertEqual(row['peak_allocated_bytes'], 180)
        self.assertEqual(row['incremental_peak_allocated_bytes'], 80)
        self.assertEqual(row['resident_reserved_bytes'], 160)
        self.assertEqual(row['peak_reserved_bytes'], 256)
        self.assertAlmostEqual(row['host_ms'], 4.)
        self.assertEqual(row['event_ms'], 2.5)
        self.assertFalse(any('dram' in key or 'traffic' in key for key in row))

    def test_warmup_emits_no_timing_results(self):
        runtime = Runtime()
        row = experiment.measure_once(runtime, lambda: lambda: None, 'cuda:0', timed=False)
        self.assertNotIn('host_ms', row)
        self.assertNotIn('event_ms', row)
        self.assertFalse(any(call[0] == 'new_event' for call in runtime.calls))

    def test_report_is_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'report.json'
            experiment.write_report(path, {'status': 'host_contract_only', 'dram_bytes': None})
            self.assertEqual(json.loads(path.read_text())['dram_bytes'], None)
            with self.assertRaises(ValueError):
                experiment.write_report(path, {'bad': float('nan')})

    def test_source_identity_matches_actual_files(self):
        identity = experiment.source_identity()
        for name, digest in identity['sha256'].items():
            self.assertEqual(digest, hashlib.sha256((ROOT / name).read_bytes()).hexdigest())
        self.assertIn('shared_gdn_cuda/torch/fla_schedule.py', identity['sha256'])
        self.assertEqual(len(identity['combined_sha256']), 64)


class BenchmarkTests(unittest.TestCase):
    def test_default_grid_and_fixed_accuracy_contract(self):
        args = benchmark.parse_args([])
        self.assertEqual(args.loops, [1, 4, 16])
        self.assertEqual(args.batch_sizes, [1, 8])
        self.assertEqual(args.lengths, [8192, 2048])
        self.assertEqual(args.gradient_policy, 'fp32')
        self.assertEqual(set(args.schedules), {'loop_major', 'loop_major_windowed', 'window_major'})
        self.assertEqual(args.checkpoint_modes, ['none', 'module'])
        self.assertFalse(args.diagnostic_timing)
        self.assertEqual(benchmark.BUDGETS, {'forward': {'atol': .02, 'rtol': .05},
                                            'gradient': {'atol': .03, 'rtol': .10}})

    def test_invalid_cli_grids_fail_before_importing_cuda(self):
        for argv in (['--loops', '0'], ['--loops', '1', '1'], ['--window-sizes', '65'],
                     ['--warmup', '-1'], ['--grad-atol', '2.0']):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                benchmark.parse_args(argv)
            self.assertEqual(caught.exception.code, 2)

    @staticmethod
    def accuracy(passed=True, valid=True):
        return [{'schedule': schedule, 'checkpoint_mode': checkpoint, 'passed': passed, 'valid': valid}
                for schedule in benchmark.SCHEDULES for checkpoint in benchmark.CHECKPOINT_MODES]

    def test_failed_gates_skip_and_diagnostic_never_qualifies(self):
        args = benchmark.parse_args([])
        jobs = benchmark.jobs_for(args, self.accuracy(passed=False))
        self.assertTrue(all(not job['enabled'] for job in jobs))
        args.diagnostic_timing = True
        jobs = benchmark.jobs_for(args, self.accuracy(passed=False))
        self.assertTrue(all(job['enabled'] for job in jobs))
        self.assertTrue(all(not job['accuracy_passed'] for job in jobs))
        self.assertTrue(all(job['timing_classification'] == 'diagnostic_schedule_disagreement' for job in jobs))
        jobs = benchmark.jobs_for(args, self.accuracy(passed=False, valid=False))
        self.assertTrue(all(not job['enabled'] for job in jobs))

    def test_prefill_checkpoint_variants_are_deduplicated(self):
        args = benchmark.parse_args([])
        jobs = benchmark.jobs_for(args, self.accuracy())
        prefill = [job for job in jobs if job['phase'] == 'prefill']
        self.assertEqual(len(prefill), 3)
        self.assertTrue(all(job['checkpoint_mode'] == 'none' for job in prefill))
        args.checkpoint_modes = ['module']
        only_module = [row for row in self.accuracy() if row['checkpoint_mode'] == 'module']
        jobs = benchmark.jobs_for(args, only_module)
        self.assertTrue(all(job['enabled'] for job in jobs))

    def test_preflight_check_dependencies_do_not_depend_on_cli_order(self):
        args = benchmark.parse_args(['--schedules', 'window_major', '--checkpoint-modes', 'module'])
        cfg = Config(loops=1)
        workload = {name: object() for name in ('params', 'initial')}
        workload['x'] = Tensor((1,8192,cfg.dim),'x')
        calls = []
        def scheduled(*unused, **options):
            key = options['schedule'], options['checkpoint_mode']
            calls.append(key)
            return key
        def compare(torch, actual, reference, cfg, *, exact=False):
            return {'passed': True, 'valid': True, 'actual': actual, 'reference': reference, 'exact': exact}
        with patch.object(benchmark, 'snapshot', side_effect=lambda torch, workload, cfg, run: run()),                 patch.object(benchmark, 'reference_forward', return_value='full'),                 patch.object(benchmark, 'schedule_forward', side_effect=scheduled),                 patch.object(benchmark, 'compare_snapshots', side_effect=compare):
            rows = benchmark.accuracy_preflight(None, workload, cfg, args, 2048)
        row = next(row for row in rows if row['schedule'] == 'window_major' and row['checkpoint_mode'] == 'module')
        self.assertIn('vs_same_schedule_without_checkpoint', row)
        self.assertIn('vs_matched_window_loop_major', row)
        self.assertEqual(row['vs_same_schedule_without_checkpoint']['reference'], ('window_major', 'none'))
        self.assertEqual(row['vs_matched_window_loop_major']['reference'], ('loop_major_windowed', 'module'))
        self.assertTrue(row['vs_matched_window_loop_major']['exact'])
        self.assertIn(('window_major', 'none'), calls)
        self.assertIn(('loop_major_windowed', 'module'), calls)

    def test_accuracy_failures_cannot_produce_qualified_speedup(self):
        def row(name, ms, passed):
            return {'schedule': name, 'checkpoint_mode': 'none', 'phase': 'prefill', 'samples': [{}],
                    'host_ms_median': ms, 'event_ms_median': ms, 'accuracy_passed': passed,
                    'peak_allocated_bytes': 100}
        results = [row('loop_major', 4, True), row('loop_major_windowed', 3, True), row('window_major', 2, True)]
        compared = benchmark.comparisons(results)
        self.assertEqual([r['speedup_host'] for r in compared], [2, 1.5])
        self.assertEqual({r['effect'] for r in compared}, {'total_windowing_and_order_effect', 'matched_window_order_effect'})
        results[-1]['accuracy_passed'] = False
        compared = benchmark.comparisons(results)
        self.assertTrue(all(r['speedup_host'] is None and r['speedup_event'] is None for r in compared))
        self.assertTrue(all(r['peak_allocated_saving_bytes'] is None for r in compared))

    def test_capacity_samples_do_not_invent_traffic(self):
        row = {'samples': [dict(host_ms=ms, event_ms=ms/2, resident_allocated_bytes=100,
            resident_reserved_bytes=200, peak_allocated_bytes=300, peak_reserved_bytes=400,
            incremental_peak_allocated_bytes=200) for ms in (3., 1., 2.)]}
        benchmark.summarize_samples(row)
        self.assertEqual(row['host_ms_median'], 2.)
        self.assertEqual(row['peak_allocated_bytes'], 300)
        self.assertEqual(row['traffic']['status'], 'unmeasured')
        for name in ('dram_read_bytes', 'dram_write_bytes', 'l2_read_bytes', 'l2_write_bytes'):
            self.assertIsNone(row['traffic'][name])

    def test_warmups_excluded_and_jobs_interleaved_each_round(self):
        args = benchmark.parse_args(['--warmup', '2', '--repeats', '3', '--phases', 'prefill'])
        cfg = Config(loops=4)
        workload = {'x': Tensor((1, 8192, cfg.dim), 'x')}
        calls = []
        def prepare(torch, workload, cfg, **options):
            return lambda: (options['schedule'], options['checkpoint_mode'], options['phase'])
        def measure(torch, prepare, device, *, timed):
            key = prepare()()
            calls.append((key, timed))
            return dict(host_ms=2., event_ms=1., resident_allocated_bytes=100,
                        resident_reserved_bytes=200, peak_allocated_bytes=300,
                        peak_reserved_bytes=400, incremental_peak_allocated_bytes=200)
        with patch.object(benchmark, 'prepare_phase', side_effect=prepare),                 patch.object(benchmark, 'measure_once', side_effect=measure):
            jobs = benchmark.benchmark_case(None, workload, cfg, args, 2048, self.accuracy())
        self.assertEqual(len(calls), 3 * (1 + 2 + 3))
        self.assertEqual(sum(timed for _, timed in calls), 3 * 3)
        self.assertTrue(all(len(job['samples']) == 3 for job in jobs))
        for round_index in range(3):
            self.assertEqual(sorted(job['samples'][round_index]['order_in_round'] for job in jobs), [0, 1, 2])
            self.assertTrue(all(job['samples'][round_index]['round'] == round_index for job in jobs))

    def test_parameter_group_diagnostics_are_always_recorded(self):
        cfg=Config(dim=3,heads=1,key_dim=2,value_dim=3,loops=4,conv_size=2)
        ranges=list(benchmark.parameter_gradient_slices(cfg))
        count=ranges[-1][2]
        actual={name:[0.] for name in ('output','cache','dx','dinitial')}
        actual['dparams']=[0.]*count
        labels=[]
        def metric(torch,actual,reference,atol,rtol,*,label,require_cuda):
            labels.append(label)
            self.assertFalse(require_cuda)
            return {'passed':True,'valid':True}
        with patch.object(benchmark,'tensor_metrics',side_effect=metric):
            compared=benchmark.compare_snapshots(None,actual,actual,cfg)
        self.assertEqual(set(compared['metrics']['parameter_groups']),{name for name,_,_ in ranges})
        self.assertTrue(compared['forward_passed'])
        self.assertTrue(compared['gradient_passed'])
        self.assertTrue(compared['passed'])
        self.assertEqual(len(labels),5+len(ranges))

    def test_prefill_gate_is_independent_of_gradient_gate(self):
        args = benchmark.parse_args([])
        accuracy = self.accuracy(passed=False)
        for row in accuracy:
            row.update(forward_passed=True,forward_valid=True,gradient_passed=False,gradient_valid=True)
        jobs = benchmark.jobs_for(args,accuracy)
        for row in jobs:
            if row['phase']=='prefill':
                self.assertTrue(row['enabled'])
                self.assertTrue(row['accuracy_passed'])
                self.assertEqual(row['accuracy_scope'],'forward_and_cache')
            else:
                self.assertFalse(row['enabled'])
                self.assertFalse(row['accuracy_passed'])
                self.assertEqual(row['accuracy_scope'],'full_vjp')
            self.assertFalse(row['full_vjp_passed'])
        for row in accuracy:
            row['forward_valid']=False
        jobs=benchmark.jobs_for(args,accuracy)
        self.assertTrue(all(not row['enabled'] for row in jobs))

    def test_single_window_is_control_for_every_loop_count(self):
        for loops in (1,4,16):
            cfg=Config(loops=loops)
            role=benchmark.experiment_role(cfg,2048,2048)
            self.assertEqual(role['case_role'],'single_window_control')
            self.assertEqual(role['window_count'],1)
            self.assertTrue(role['order_effect_degenerate'])
            self.assertEqual(role['degeneracy_reason'],'single_window')
            multiple=benchmark.experiment_role(cfg,8192,2048)
            self.assertEqual(multiple['window_count'],4)
            self.assertEqual(multiple['case_role'],'multi_window_experiment')
            self.assertEqual(multiple['order_effect_degenerate'],loops==1)

    def test_degenerate_ratio_cannot_claim_order_evidence(self):
        role=benchmark.experiment_role(Config(loops=16),2048,2048)
        def row(name):
            return dict(schedule=name,checkpoint_mode='none',phase='prefill',samples=[{}],
                        status='measured',host_ms_median=2.,event_ms_median=2.,accuracy_passed=True,
                        peak_allocated_bytes=100,**role)
        result=benchmark.comparisons([row('loop_major_windowed'),row('window_major')])[0]
        self.assertEqual(result['speedup_host'],1.)
        self.assertFalse(result['schedule_order_evidence_eligible'])
        self.assertEqual(result['interpretation'],'control_only_no_order_change')

    def test_partial_failure_does_not_drop_other_jobs_or_qualify_ratio(self):
        args=benchmark.parse_args(['--warmup','0','--repeats','3','--phases','prefill'])
        cfg=Config(loops=4)
        workload={'x':Tensor((1,8192,cfg.dim),'x')}
        counts={name:0 for name in benchmark.SCHEDULES}
        def prepare(torch,workload,cfg,**options):
            return lambda:options['schedule']
        def measure(torch,prepare,device,*,timed):
            name=prepare()()
            if timed:
                counts[name]+=1
                if name=='window_major' and counts[name]==2:
                    raise RuntimeError('synthetic out of memory')
            return dict(host_ms=2.,event_ms=1.,resident_allocated_bytes=100,
                        resident_reserved_bytes=200,peak_allocated_bytes=300,
                        peak_reserved_bytes=400,incremental_peak_allocated_bytes=200)
        with patch.object(benchmark,'prepare_phase',side_effect=prepare), \
             patch.object(benchmark,'measure_once',side_effect=measure):
            jobs=benchmark.benchmark_case(None,workload,cfg,args,2048,self.accuracy())
        by_name={job['schedule']:job for job in jobs}
        self.assertEqual(by_name['window_major']['status'],'failed_partial')
        self.assertEqual(len(by_name['window_major']['samples']),1)
        self.assertFalse(by_name['window_major']['measurement_complete'])
        self.assertEqual(by_name['window_major']['failure_stage'],'measurement')
        self.assertEqual(by_name['loop_major']['status'],'measured')
        self.assertEqual(by_name['loop_major_windowed']['status'],'measured')
        self.assertEqual(benchmark.comparisons(jobs),[])

    def test_single_window_exact_check_applies_beyond_one_loop(self):
        args=benchmark.parse_args(['--schedules','window_major','--checkpoint-modes','none'])
        cfg=Config(loops=16)
        workload={'x':Tensor((1,2048,cfg.dim),'x')}
        def compare(torch,actual,reference,cfg,*,exact=False):
            return {'passed':True,'valid':True,'exact':exact}
        with patch.object(benchmark,'snapshot',side_effect=lambda torch,workload,cfg,run:run()), \
             patch.object(benchmark,'reference_forward',return_value='full'), \
             patch.object(benchmark,'schedule_forward',return_value='window'), \
             patch.object(benchmark,'compare_snapshots',side_effect=compare):
            rows=benchmark.accuracy_preflight(None,workload,cfg,args,2048)
        self.assertTrue(rows[0]['vs_matched_window_loop_major']['exact'])

    def test_precision_probe_failure_is_not_unavailable(self):
        @contextmanager
        def device(unused):
            yield
        runtime=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True,device=device))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'probe_failure.json'
            with patch.dict(sys.modules,{'torch':runtime,'fla':types.SimpleNamespace()}), \
                 patch.object(benchmark,'configure_runtime'), \
                 patch.object(benchmark,'configure_precision',side_effect=RuntimeError('incorrect FP32 values')), \
                 redirect_stderr(io.StringIO()):
                code=benchmark.main(['--report',str(path)])
            report=json.loads(path.read_text())
        self.assertEqual(code,1)
        self.assertEqual(report['status'],'failed')
        self.assertFalse(report['gpu_validated'])
        self.assertEqual(report['cases'],[])

    def test_missing_torch_report_never_claims_gpu_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'unavailable.json'
            with patch.dict(sys.modules, {'torch': None}), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                code = benchmark.main(['--report', str(report)])
            result = json.loads(report.read_text())
        self.assertEqual(code, 2)
        self.assertEqual(result['status'], 'unavailable')
        self.assertFalse(result['gpu_validated'])
        self.assertEqual(result['cases'], [])


if __name__ == '__main__':
    unittest.main()
