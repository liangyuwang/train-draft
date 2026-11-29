#!/usr/bin/env python3
"""Host-only synthetic Nsight CSV/collection contract tests; no GPU measurements."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shared_gdn_cuda.torch.fla_schedule_traffic import (
    RANGE_PREFIX, REQUIRED_METRICS, TrafficError, build_ncu_command,
    discover_metrics, import_collection, parse_ncu_csv, benchmark_profile_jobs, validate_profile_identity, _sweep,
    workload_role, sweep_comparisons, sweep_coverage,
)

HEADER = ('ID','Process ID','Kernel Name','Context','Stream','Device','Metric Name','Metric Unit','Metric Value')


def fixture(values=None, *, ids=(0,1), repeat_header=True):
    """Synthetic, not observed ncu output; exercises documented long-form CSV."""
    stream = io.StringIO()
    stream.write('==PROF== Connected to process 123\n')
    writer = csv.writer(stream)
    values = values or [('1,024','byte'),('2','Kbyte'),('3','sector'),('4','sector')]
    for index in ids:
        if index == ids[0] or repeat_header:
            writer.writerow(HEADER)
        for metric,(value,unit) in zip(REQUIRED_METRICS,values):
            writer.writerow((index,123,'kernel<float, 4>',1,7,0,metric,unit,value))
    stream.write('==PROF== Disconnected from process 123\n')
    return stream.getvalue()


class CounterParserTests(unittest.TestCase):
    def test_invocations_not_unique_kernel_names(self):
        for loops in (1,4,16):
            result = parse_ncu_csv(fixture(ids=tuple(range(loops))))
            self.assertEqual(result['kernel_invocations'],loops)
            self.assertEqual(result['counter_rows'],4*loops)
            self.assertEqual(result['dram_read_bytes'],1024*loops)
            self.assertEqual(result['dram_write_bytes'],2000*loops)
            self.assertEqual(result['l2_read_bytes'],3*32*loops)
            self.assertEqual(result['l2_read_write_bytes'],7*32*loops)
            self.assertFalse(result['scope_verified'])

    def test_si_iec_scientific_and_zero(self):
        result = parse_ncu_csv(fixture([('1.5','KiB'),('2e3','bytes'),('1.5','Ksector'),('0','sectors')],ids=(0,)))
        self.assertEqual(result['dram_read_bytes'],1536)
        self.assertEqual(result['dram_write_bytes'],2000)
        self.assertEqual(result['l2_read_sectors'],1500)
        self.assertEqual(result['l2_write_bytes'],0)

    def test_duplicate_report_rejected(self):
        with self.assertRaisesRegex(TrafficError,'Duplicate counter'):
            parse_ncu_csv(fixture(ids=(0,))+fixture(ids=(0,)))

    def test_missing_metric_rejected(self):
        lines = fixture(ids=(0,)).splitlines()
        lines = [line for line in lines if REQUIRED_METRICS[2] not in line]
        with self.assertRaisesRegex(TrafficError,'Incomplete'):
            parse_ncu_csv('\n'.join(lines))

    def test_kernel_with_only_unrequested_metric_is_not_silently_omitted(self):
        data = fixture(ids=(0,))+('8,123,unprofiled,1,7,0,gpu__time_duration.sum,nsecond,10\n')
        with self.assertRaisesRegex(TrafficError,'Incomplete'):
            parse_ncu_csv(data)

    def test_same_id_different_stream_is_separate_invocation(self):
        data = fixture(ids=(0,))+fixture(ids=(0,)).replace(',1,7,0,',',1,8,0,')
        self.assertEqual(parse_ncu_csv(data)['kernel_invocations'],2)

    def test_nonfinite_negative_missing_and_bad_comma_rejected(self):
        for value in ('NaN','Inf','-1','N/A','','1,2','1e9999999999999999999'):
            with self.subTest(value=value), self.assertRaises(TrafficError):
                parse_ncu_csv(fixture([(value,'byte'),('1','byte'),('1','sector'),('1','sector')],ids=(0,)))

    def test_wrong_dimensions_rejected(self):
        for unit in ('byte/second','%', 'cycle','sector'):
            with self.subTest(unit=unit), self.assertRaises(TrafficError):
                parse_ncu_csv(fixture([('1',unit),('1','byte'),('1','sector'),('1','sector')],ids=(0,)))

    def test_missing_and_error_and_truncated_csv(self):
        for data in ('', '==PROF== nothing profiled\n', fixture()+'==ERROR== replay failed\n',
                     fixture()+'0,123,kernel\n', 'ID,kernel,dram\n0,k,2\n'):
            with self.subTest(data=data[:30]), self.assertRaises(TrafficError):
                parse_ncu_csv(data)

    def test_exact_discovery(self):
        self.assertEqual(discover_metrics('\n'.join(REQUIRED_METRICS)),list(REQUIRED_METRICS))
        for missing in REQUIRED_METRICS:
            text='\n'.join(name for name in REQUIRED_METRICS if name!=missing)+'\n'+missing+'.per_second'
            with self.assertRaisesRegex(TrafficError,'unavailable'):
                discover_metrics(text)

    def test_argv_preserves_spaces_and_profiling_scope(self):
        run_id='a'*32
        command=build_ncu_command('/path with spaces/ncu',sys.executable,'/tmp/with spaces/case',
                                  ['--loops','16','--phase','backward'],REQUIRED_METRICS,run_id)
        self.assertEqual(command[0],'/path with spaces/ncu')
        self.assertIn('/tmp/with spaces/case.csv',command)
        self.assertEqual(command[command.index('--nvtx-include')+1],RANGE_PREFIX+'_'+run_id+'/')
        self.assertEqual(command[command.index('--nvtx-push-pop-scope')+1],'process')
        self.assertEqual(command[command.index('--cache-control')+1],'none')
        self.assertEqual(command[command.index('--app-replay-mode')+1],'strict')
        for forbidden in ('--report','--report=other','--run-id=abc'):
            with self.assertRaises(TrafficError):
                build_ncu_command('ncu','python','case',[forbidden],REQUIRED_METRICS,run_id)

    def test_collection_file_binding_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix=Path(directory)/'case'
            run_id='b'*32
            raw=Path(str(prefix)+'.csv'); raw.write_text(fixture(ids=(0,)))
            metadata=Path(str(prefix)+'.profile.json')
            profile={'status':'ok','gpu_executed':True,'run_id':run_id,'steady_samples':1,
                     'nvtx_range':RANGE_PREFIX+'_'+run_id,'workload':{'config':{'loops':16}}}
            metadata.write_text(json.dumps(profile))
            manifest={'status':'collected','run_id':run_id,'ncu_exit_code':0,
                      'files':{'csv':str(raw),'profile':str(metadata)},
                      'sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
                                (('csv',raw),('profile',metadata))},
                      'ncu_argv':build_ncu_command('ncu','python',prefix,[],REQUIRED_METRICS,run_id)}
            manifest_path=Path(str(prefix)+'.collection.json')
            manifest_path.write_text(json.dumps(manifest))
            report=import_collection(manifest_path)
            self.assertTrue(report['traffic']['scope_verified'])
            self.assertEqual(report['profile']['workload']['config']['loops'],16)
            metadata.write_text('{}')
            with self.assertRaisesRegex(TrafficError,'digest'):
                import_collection(manifest_path)
            manifest['status']='failed'
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(TrafficError,'did not complete'):
                import_collection(manifest_path)

    def test_sweep_selects_only_qualified_measured_rows(self):
        report = {'experiment':'same_official_fla_bf16_shared_weight_schedule',
                  'source':{'sha256':'abc'}, 'runtime':{'device':'cuda:0'},
                  'cases':[{'workload':{'config':{'loops':loops}}, 'results':[
                      {'schedule':'window_major','checkpoint_mode':'module','phase':'backward',
                       'status':'measured','accuracy_passed':True},
                      {'schedule':'loop_major','checkpoint_mode':'none','phase':'prefill',
                       'status':'measured','accuracy_passed':False}]} for loops in (1,4,16)]}
        jobs, skipped = benchmark_profile_jobs(report)
        self.assertEqual([job['identity']['workload']['config']['loops'] for job in jobs],[1,4,16])
        self.assertEqual(len(skipped),3)
        self.assertTrue(all(row['traffic'] is None for row in skipped))
        jobs, skipped = benchmark_profile_jobs(report,loops=[4],phases=['backward'])
        self.assertEqual(len(jobs),1)
        self.assertFalse(skipped)
        self.assertEqual(jobs[0]['identity']['checkpoint_mode'],'module')

    def test_unfinished_benchmark_cannot_claim_primary_coverage(self):
        report = {'experiment':'same_official_fla_bf16_shared_weight_schedule','schema_version':2,
                  'source':{'sha256':'abc'},'runtime':{'device':'cuda:0'},'cases':[
                      {'workload':{'config':{'loops':n},'length':8192,'window_size':2048},
                       'results':[{'schedule':'window_major','checkpoint_mode':'module','phase':'backward',
                                   'status':'measured','accuracy_passed':True}]} for n in (1,4,16)]}
        for status in ('running','unavailable','starting',None):
            with self.subTest(status=status),self.assertRaisesRegex(TrafficError,'finished'):
                benchmark_profile_jobs(dict(report,status=status))
        for status in ('passed','failed'):
            jobs,skipped=benchmark_profile_jobs(dict(report,status=status))
            self.assertEqual(len(jobs),3)
            self.assertFalse(skipped)
        # Even an inconsistent measured label cannot hide a partial timing run.
        report['status']='failed'
        report['cases'][0]['results'][0]['measurement_complete']=False
        jobs,skipped=benchmark_profile_jobs(report)
        self.assertEqual(len(jobs),2)
        self.assertEqual(len(skipped),1)
        self.assertIsNone(skipped[0]['traffic'])

    def test_profile_join_checks_full_identity(self):
        identity = {'source':{'sha256':'abc'},'runtime':{'device':'cuda:0','fla':'same'},
                    'workload':{'config':{'loops':4},'seed':2027},'schedule':'window_major',
                    'checkpoint_mode':'module','phase':'backward'}
        job={'identity':identity}
        profile={'source_identity':identity['source'],'runtime':identity['runtime'],'workload':identity['workload'],
                 'schedule':'window_major','checkpoint':'module','phase':'backward'}
        validate_profile_identity(profile,job)
        for field in profile:
            changed=dict(profile); changed[field]=None
            with self.subTest(field=field),self.assertRaisesRegex(TrafficError,'differs'):
                validate_profile_identity(changed,job)

    def test_sweep_unavailable_leaves_traffic_null(self):
        from shared_gdn.core import Config
        from shared_gdn_cuda.torch.fla_schedule_experiment import source_identity,workload_metadata
        with tempfile.TemporaryDirectory() as directory:
            report={'experiment':'same_official_fla_bf16_shared_weight_schedule','source':source_identity(),
                    'runtime':{'device':'cuda:0'},'args':{'warmup':3},'cases':[{
                        'workload':workload_metadata(Config(loops=1),1,32,2027,16,16),
                        'results':[{'schedule':'window_major','checkpoint_mode':'module','phase':'backward',
                                    'status':'measured','accuracy_passed':True}]}]}
            path=Path(directory)/'benchmark.json'; path.write_text(json.dumps(report))
            args=SimpleNamespace(benchmark_report=path,output_dir=Path(directory)/'traffic',loops=None,phases=None,
                                 schedules=None,warmup=None,ncu='ncu')
            with mock.patch('shared_gdn_cuda.torch.fla_schedule_traffic.subprocess.run',
                            return_value=SimpleNamespace(returncode=2)) as run:
                self.assertEqual(_sweep(args),1)
                command=run.call_args.args[0]
                self.assertIsInstance(command,list)
                self.assertIn('--loops',command)
            result=json.loads((args.output_dir/'traffic_summary.json').read_text())
            self.assertEqual(result['status'],'incomplete')
            self.assertEqual(result['rows'][0]['status'],'unavailable')
            self.assertIsNone(result['rows'][0]['traffic'])
            self.assertEqual(result['measured_cases'],0)

    def test_single_window_is_control_for_all_loop_counts(self):
        for loops in (1,4,16):
            role = workload_role({'config':{'loops':loops},'length':2048,'window_size':2048})
            self.assertEqual(role['case_role'],'single_window_control')
            self.assertTrue(role['order_effect_degenerate'])
            self.assertFalse(role['schedule_order_evidence_eligible'])
        role = workload_role({'config':{'loops':1},'length':8192,'window_size':2048})
        self.assertEqual(role['case_role'],'multi_window_experiment')
        self.assertTrue(role['order_effect_degenerate'])
        self.assertTrue(workload_role({'config':{'loops':4},'length':8192,'window_size':2048})['schedule_order_evidence_eligible'])

    def test_failed_case_without_results_is_retained(self):
        report = {'experiment':'same_official_fla_bf16_shared_weight_schedule',
                  'source':{'sha256':'abc'},'runtime':{'device':'cuda:0'},'cases':[
                      {'workload':{'config':{'loops':16},'length':8192,'window_size':2048},
                       'status':'failed','error':'accuracy failed before timings'}]}
        jobs, skipped = benchmark_profile_jobs(report)
        self.assertFalse(jobs)
        self.assertEqual(skipped[0]['status'],'skipped_case_without_results')
        self.assertIsNone(skipped[0]['traffic'])
        self.assertFalse(sweep_coverage(skipped)['passed'])

    def test_selected_accuracy_skips_prevent_complete_sweep(self):
        workload = {'config':{'loops':4},'length':8192,'window_size':2048}
        rows = [{'identity':{'workload':workload},'status':'measured'},
                {'identity':{'workload':workload},'status':'skipped_accuracy_or_unmeasured'}]
        coverage = sweep_coverage(rows)
        self.assertEqual(coverage['measured_rows'],1)
        self.assertEqual(coverage['unmeasured_rows'],1)
        self.assertFalse(coverage['selected_grid_complete'])
        self.assertFalse(coverage['passed'])

    def test_primary_coverage_requires_all_requested_loop_counts(self):
        def row(loops,length=8192):
            return {'identity':{'workload':{'config':{'loops':loops},'length':length,'window_size':2048}},'status':'measured'}
        self.assertFalse(sweep_coverage([row(n,2048) for n in (1,4,16)],require_primary=True)['passed'])
        coverage=sweep_coverage([row(n) for n in (1,4)],require_primary=True)
        self.assertEqual(coverage['primary_loop_counts_missing_measurement'],[16])
        self.assertFalse(coverage['passed'])
        self.assertTrue(sweep_coverage([row(n) for n in (1,4,16)],require_primary=True)['passed'])
        self.assertFalse(sweep_coverage([])['passed'])

    def test_joined_comparisons_use_unprofiled_times_and_real_counter_fields(self):
        workload = {'config':{'loops':4},'length':8192,'window_size':2048}
        def row(schedule,host,peak,factor):
            return {'case_index':0,'key':schedule,'identity':{'workload':workload,'schedule':schedule,
                    'checkpoint_mode':'module','phase':'backward'},'status':'measured',
                    'benchmark':{'host_ms_median':host,'event_ms_median':host*.9,'peak_allocated_bytes':peak},
                    'traffic':{key:factor*(i+1) for i,key in enumerate(('dram_read_bytes','dram_write_bytes',
                         'dram_read_write_bytes','l2_read_bytes','l2_write_bytes','l2_read_write_bytes'))}}
        rows=[row('loop_major',20,1000,100),row('loop_major_windowed',15,800,80),row('window_major',10,500,50)]
        comparisons=sweep_comparisons(rows)
        total,matched=comparisons
        self.assertEqual(total['speedup_host'],2)
        self.assertEqual(total['peak_allocated_saving_bytes'],500)
        self.assertEqual(total['traffic_ratios_baseline_over_candidate']['dram_read_bytes'],2)
        self.assertEqual(matched['speedup_host'],1.5)
        self.assertTrue(matched['schedule_order_evidence_eligible'])
        # The same counters with only one window are a control, never order evidence.
        workload['length']=2048
        self.assertFalse(sweep_comparisons(rows)[1]['schedule_order_evidence_eligible'])
        rows[0]['status']='unavailable'; rows[0]['traffic']=None
        failed=sweep_comparisons(rows)[0]
        self.assertEqual(failed['status'],'incomplete')
        self.assertIsNone(failed['speedup_host'])
        self.assertIsNone(failed['traffic_ratios_baseline_over_candidate'])

    def test_cli_help_does_not_require_torch_or_ncu(self):
        for module in ('profile_fla_schedule','fla_schedule_traffic'):
            process=subprocess.run([sys.executable,'-m','shared_gdn_cuda.torch.'+module,'--help'],
                                   cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertIn('usage:',process.stdout)


if __name__=='__main__':
    unittest.main()
