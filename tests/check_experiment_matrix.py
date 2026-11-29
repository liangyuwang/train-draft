#!/usr/bin/env python3
"""Host-only matrix planning/control tests. No CUDA latency or counters fabricated."""
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from shared_gdn_cuda.torch import experiment_matrix as m


class MatrixTests(unittest.TestCase):
    def args(self,*extra): return m.parse_args(['--preset','smoke',*extra])
    def runtime(self,free=10**12):
        return {'status':'available','device':'cuda:0','uuid':'test-only','free_bytes':free,'total_bytes':10**12}
    def report(self,spec,phases=('prefill',)):
        rows=[]
        for variant in ['fla',*spec['variants']]:
            for phase in phases:
                options={'overlap':variant.endswith('_overlap'),'cache_weights':variant.endswith('_policy'),
                         'prewarm_weights':variant.endswith('_prewarm'),'wy_value_tile':4}
                rows.append({'variant':variant,'phase':phase,'batch_size':spec['batch_size'],'length':spec['length'],
                    'host_ms_median':2.,'event_ms_median':1.,'timing_classification':'accuracy_qualified',
                    'native_options':options if variant!='fla' else None,
                    'session_stats':dict(activation_io_schema=1,**{key:0 for key in m.ACTIVATION_IO_FIELDS}) if variant!='fla' else None,
                    'native_schedule':{'window_size':spec['window_size'],'state_stride':spec['state_stride']}})
        return {'status':'passed','configuration':spec['configuration'],'dtype':spec['dtype'],'results':rows}

    def test_plan_does_not_import_torch(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            with patch.object(m,'probe_runtime',side_effect=AssertionError('noGPU')):
                self.assertEqual(m.main(['--preset','smoke','--output-dir',d]),0)
            plan=json.loads((Path(d)/'plan.json').read_text())
            self.assertEqual(plan['status'],'planned');self.assertEqual(len(plan['cases']),2)
            self.assertFalse(plan['contract']['packages_installed'])

    def test_primary_has_shapes_loops_batches_and_b1_first(self):
        rows=m.preset_cases('primary')
        self.assertEqual(len(rows),24)
        self.assertEqual({r['configuration']['dim'] for r in rows},{128,512,1024,2048})
        self.assertEqual({r['configuration']['loops'] for r in rows},{1,4,16})
        self.assertEqual([r['batch_size'] for r in rows],[1]*12+[8]*12)
        self.assertTrue(all(r['length']==8192 and r['window_size']==2048 for r in rows))

    def test_geometry_preserves_projection_widths(self):
        rows=m.preset_cases('geometry')
        self.assertEqual(len(rows),12)
        for row in rows:
            c=row['configuration'];self.assertEqual(c['dim'],1024)
            self.assertEqual(c['heads']*c['key_dim'],1024)
            self.assertEqual(c['heads']*c['value_dim'],1024)

    def test_context_is_bounded_and_covers_axes(self):
        rows=m.preset_cases('context')
        self.assertEqual(len(rows),7)
        self.assertEqual({r['length'] for r in rows},{2048,8192,32768})
        self.assertEqual({r['window_size'] for r in rows},{512,2048,8192})
        self.assertEqual({r['state_stride'] for r in rows},{1,2,4})

    def test_pressure_is_explicit(self):
        self.assertNotIn('d4096',{r['model'] for r in m.preset_cases('primary')})
        self.assertEqual(len(m.preset_cases('pressure')),6)
        self.assertEqual({r['model'] for r in m.preset_cases('pressure')},{'d4096'})

    def test_cache_variants_are_independent(self):
        self.assertTrue(all(r['variants']==list(m.CACHE) for r in m.preset_cases('cache')))
        self.assertNotIn('native_l2_prewarm_overlap',m.CACHE)

    def test_precision_and_tensor_presets(self):
        self.assertEqual({r['dtype'] for r in m.preset_cases('precision')},{'float32','bfloat16'})
        self.assertEqual(m.preset_cases('tensor')[0]['variants'],list(m.TENSOR))

    def test_capacities_exact(self):
        spec=m.case('d2048',batch=8,loops=16)
        result=m.capacity(spec,m.PHASES)
        self.assertEqual(result['parameter_count'],21063872)
        self.assertEqual(result['components']['hidden_tape_bytes'],int(4.25*2**30))
        self.assertEqual(result['components']['fp32_parameter_gradient_bytes'],21063872*4)
        self.assertIn('not peak',result['interpretation'])

    def test_prefill_does_not_claim_training_tape(self):
        result=m.capacity(m.case('d1024'),['prefill','decode'])
        self.assertEqual(result['components']['hidden_tape_bytes'],0)
        self.assertEqual(result['components']['fp32_parameter_gradient_bytes'],0)
        self.assertEqual(result['components']['state_checkpoint_bytes'],0)

    def test_state_stride_only_reduces_state_checkpoints(self):
        a=m.capacity(m.case('d1024',stride=1),m.PHASES)
        b=m.capacity(m.case('d1024',stride=4),m.PHASES)
        self.assertEqual(a['components']['state_checkpoint_bytes'],4*b['components']['state_checkpoint_bytes'])
        self.assertEqual(a['components']['hidden_tape_bytes'],b['components']['hidden_tape_bytes'])

    def test_command_no_tolerance_override_and_locked_window(self):
        args=self.args();cmd=m.benchmark_command(args,m.case('d1024'),'report.json')
        self.assertIn('--autotune-fixed-window',cmd)
        self.assertFalse(any('atol' in s or 'rtol' in s for s in cmd))
        self.assertNotIn('--diagnostic-timing',cmd)
        self.assertIn('--diagnostic-timing',m.benchmark_command(self.args('--diagnostic-timing'),m.case('d1024'),'r'))

    def test_identity_stable_and_filters_explicit(self):
        args=self.args();plan=m.build_plan(args)
        selected=m.build_plan(self.args('--case-id',plan['cases'][1]['case_id']))
        self.assertEqual(selected['selected_cases'],1)
        self.assertEqual(selected['cases'][0]['identity'],plan['cases'][1]['identity'])
        self.assertEqual(m.build_plan(self.args('--max-cases','1'))['selected_cases'],1)
        with self.assertRaises(ValueError): m.build_plan(self.args('--case-id','missing'))

    def test_no_duplicate_case_across_presets(self):
        plan=m.build_plan(self.args('--preset','primary','precision'))
        self.assertEqual(len({r['case_id'] for r in plan['cases']}),len(plan['cases']))

    def test_tolerance_policy_and_samples_change_identity(self):
        base=m.build_plan(self.args())['cases'][0]['identity']
        self.assertNotEqual(base,m.build_plan(self.args('--accuracy-policy','fla_comparable'))['cases'][0]['identity'])
        self.assertNotEqual(base,m.build_plan(self.args('--repeats','2'))['cases'][0]['identity'])

    def test_report_pairs_and_completeness(self):
        spec=m.case('regression');report=self.report(spec)
        valid=m.validate_report(report,spec,['prefill'])
        self.assertTrue(valid['accuracy_qualified'])
        report['results'][-1]['native_options']['wy_value_tile']=8
        self.assertFalse(m.validate_report(report,spec,['prefill'])['paired_controls_valid'])

    def test_missing_duplicate_and_nonfinite_rows_fail(self):
        spec=m.case('regression');report=self.report(spec)
        report['results'].pop();self.assertFalse(m.validate_report(report,spec,['prefill'])['measurement_complete'])
        report=self.report(spec);report['results'].append(report['results'][0])
        self.assertFalse(m.validate_report(report,spec,['prefill'])['measurement_complete'])
        report=self.report(spec);report['results'][0]['event_ms_median']=float('nan')
        self.assertFalse(m.validate_report(report,spec,['prefill'])['measurement_complete'])

    def test_wrong_configuration_is_not_complete(self):
        spec=m.case('regression');report=self.report(spec)
        report['configuration']=dict(spec['configuration'],dim=256)
        self.assertFalse(m.validate_report(report,spec,['prefill'])['measurement_complete'])
        report=self.report(spec);report['dtype']='float32'
        self.assertFalse(m.validate_report(report,spec,['prefill'])['configuration_matches'])

    def test_old_or_incomplete_activation_counters_require_rebuild(self):
        spec=m.case('regression')
        for missing in ('session_stats','activation_io_schema','hidden_prefetch_calls','direct_final_payload_bytes'):
            report=self.report(spec)
            if missing=='session_stats': report['results'][-1].pop(missing)
            else: report['results'][-1]['session_stats'].pop(missing)
            checked=m.validate_report(report,spec,['prefill'])
            self.assertTrue(checked['measurement_complete'])
            self.assertFalse(checked['accuracy_qualified'])
            self.assertFalse(checked['activation_io_contract_passed'])
            self.assertIn('Rebuild',checked['rebuild_reason'])
        report=self.report(spec);report['results'][-1]['session_stats']['hidden_prefetch_calls']=-1
        self.assertFalse(m.validate_report(report,spec,['prefill'])['activation_io_contract_passed'])

    def test_stale_binary_stops_matrix_with_explicit_rebuild_reason(self):
        runtime=self.runtime()
        def fake_run(command,**kwargs):
            spec=m.preset_cases('smoke')[0]
            report=self.report(spec)
            report['results'][-1]['session_stats']={}
            Path(command[command.index('--report')+1]).write_text(json.dumps(report))
            return subprocess.CompletedProcess(command,0)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            with patch.object(m,'probe_runtime',return_value=runtime),patch.object(m.subprocess,'run',side_effect=fake_run) as launch:
                self.assertEqual(m.main(['run','--preset','smoke','--phases','prefill','--output-dir',d]),1)
                self.assertEqual(launch.call_count,1)
            manifest=json.loads((Path(d)/'matrix.json').read_text())
            self.assertEqual(manifest['status'],'incomplete')
            self.assertEqual([r['status'] for r in manifest['cases']],['stale_extension','not_run_stale_extension'])
            self.assertTrue(all('Rebuild' in r['reason'] for r in manifest['cases']))

    def test_diagnostic_not_qualified(self):
        spec=m.case('regression');report=self.report(spec)
        report['results'][0]['timing_classification']='diagnostic_baseline_accuracy_failed'
        self.assertFalse(m.validate_report(report,spec,['prefill'])['accuracy_qualified'])
        self.assertTrue(m.validate_report(report,spec,['prefill'])['measurement_complete'])

    def test_capacity_skip_no_launch(self):
        args=self.args();entry=m.build_plan(args)['cases'][0]
        with tempfile.TemporaryDirectory() as d,patch.object(m.subprocess,'run',side_effect=AssertionError('mustnotlaunch')):
            row=m.run_case(args,entry,Path(d),self.runtime(free=1))
        self.assertEqual(row['status'],'skipped_capacity')

    def test_timeout_is_not_success(self):
        args=self.args();entry=m.build_plan(args)['cases'][0]
        with tempfile.TemporaryDirectory() as d,patch.object(m.subprocess,'run',side_effect=subprocess.TimeoutExpired('test',1)):
            row=m.run_case(args,entry,Path(d),self.runtime())
        self.assertEqual(row['status'],'timeout')
        self.assertIn('elapsed_seconds',row)

    def test_runner_keeps_oom_and_unavailable(self):
        args=self.args('--phases','prefill');entry=m.build_plan(args)['cases'][0]
        for status,exit_code,reason,expected in [('failed',1,'CUDA out of memory','oom'),('unavailable',2,'missing','unavailable')]:
            def fake_run(command,**kwargs):
                Path(command[command.index('--report')+1]).write_text(json.dumps({'status':status,'error':reason}))
                return subprocess.CompletedProcess(command,exit_code)
            with tempfile.TemporaryDirectory() as d,patch.object(m.subprocess,'run',side_effect=fake_run):
                row=m.run_case(args,entry,Path(d),self.runtime())
            self.assertEqual(row['status'],expected)

    def test_resume_requires_source_runtime_and_file_hash(self):
        entry={'identity':'source-and-command'};runtime=self.runtime()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'r.json';path.write_text('{}')
            old={'identity':entry['identity'],'runtime_identity':m.runtime_identity(runtime),'status':'measured',
                 'benchmark_report':str(path),'benchmark_report_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertTrue(m.resumable(old,entry,runtime))
            self.assertTrue(m.resumable(old,entry,self.runtime(free=100)))
            self.assertFalse(m.resumable(old,{'identity':'changed'},runtime))
            self.assertFalse(m.resumable(dict(old,status='timeout'),entry,runtime))
            path.write_text('changed');self.assertFalse(m.resumable(old,entry,runtime))

    def test_missing_tools_unavailable_without_benchmark(self):
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            with patch.object(m,'probe_runtime',return_value={'status':'unavailable','missing':['torch']}), \
                 patch.object(m,'run_case',side_effect=AssertionError('mustnotrun')):
                self.assertEqual(m.main(['run','--preset','smoke','--output-dir',d]),2)
            manifest=json.loads((Path(d)/'matrix.json').read_text())
            self.assertEqual(manifest['status'],'unavailable')
            self.assertTrue(all(r['status']=='not_run_unavailable' for r in manifest['cases']))

    def test_skip_makes_suite_incomplete_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            with patch.object(m,'probe_runtime',return_value=self.runtime(free=1)):
                self.assertEqual(m.main(['run','--preset','smoke','--output-dir',d]),1)
                self.assertEqual(m.main(['run','--preset','smoke','--output-dir',d]),1)
            manifest=json.loads((Path(d)/'matrix.json').read_text())
            self.assertEqual(manifest['counts'],{'skipped_capacity':2})
            self.assertEqual(manifest['status'],'incomplete')

    def test_profile_commands_use_exact_report_and_dimensions(self):
        args=self.args();spec=m.case('regression');report=self.report(spec)
        commands=m.profiling_commands(args,spec,Path('/tmp/case/benchmark.json'),report)
        self.assertEqual(len(commands),6)
        self.assertEqual({r['variant'] for r in commands},{'fla',*spec['variants']})
        self.assertEqual({r['tool'] for r in commands},{'ncu','nsys'})
        self.assertTrue(all('/tmp/case/benchmark.json' in r['command'] for r in commands))

    def test_larger_same_fla_controls_are_explicit_separate_commands(self):
        args=self.args();controls=m.build_plan(args)['same_fla_controls']
        self.assertEqual([row['model'] for row in controls],['d1024','d2048'])
        for row in controls:
            self.assertEqual(row['status'],'not_run_by_native_matrix')
            self.assertIn('shared_gdn_cuda.torch.benchmark_fla_schedule',row['command'])
            self.assertIn('--require-primary',row['counter_command'])
            self.assertEqual(row['command'][row['command'].index('--loops')+1:row['command'].index('--loops')+4],['1','4','16'])

    def test_commands_parse_with_actual_benchmark_cli(self):
        from shared_gdn_cuda.torch.benchmark import parse_args
        args=self.args()
        for preset in m.PRESETS:
            for spec in m.preset_cases(preset):
                command=m.benchmark_command(args,spec,'report.json')
                parsed=parse_args(command[3:])
                self.assertEqual(parsed.dim,spec['configuration']['dim'])
                self.assertTrue(parsed.autotune_fixed_window)

    def test_runner_success_and_resume_do_not_relaunch(self):
        args=self.args('--phases','prefill');runtime=self.runtime()
        def fake_run(command,**kwargs):
            path=Path(command[command.index('--report')+1])
            spec=m.preset_cases('smoke')[0]
            spec['configuration']['loops']=int(command[command.index('--loops')+1])
            path.write_text(json.dumps(self.report(spec)))
            return subprocess.CompletedProcess(command,0)
        with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            cli=['run','--preset','smoke','--phases','prefill','--output-dir',d]
            with patch.object(m,'probe_runtime',return_value=runtime),patch.object(m.subprocess,'run',side_effect=fake_run):
                self.assertEqual(m.main(cli),0)
            with patch.object(m,'probe_runtime',return_value=runtime),patch.object(m.subprocess,'run',side_effect=AssertionError('no relaunch')):
                self.assertEqual(m.main(cli+['--resume']),0)
            doc=json.loads((Path(d)/'matrix.json').read_text())
            self.assertTrue(all(r['resumed'] for r in doc['cases']))
            self.assertTrue(doc['traffic_status'].startswith('not_collected'))

    def test_invalid_arguments_rejected(self):
        with redirect_stderr(io.StringIO()):
            for arg in (['--capacity-fraction','0'],['--timeout-seconds','nan'],['--max-cases','0'],['--phases','prefill','prefill']):
                with self.assertRaises(SystemExit): self.args(*arg)


if __name__=='__main__': unittest.main()
