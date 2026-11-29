#!/usr/bin/env python3
"""Execute the real startup-search policy with deterministic host measurements.

No torch/GPU performance is simulated: fake measurements exercise acceptance,
coordinate coupling, frozen-plan/cache contracts and failure accounting only.
"""
from contextlib import contextmanager
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import sys
import math
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared_gdn_cuda.torch import autotune as tuning

BASE = dict(chunk_size=64, window_size=2048, state_stride=1, batch_tile=0,
            recurrence='auto', wy_precision='fp32', wy_core_precision='bf16x6', wy_chunk_size=32, wy_value_tile=0,
            wy_tensor_warps=1, parallel_param_grads=True, param_grad_rows=256,
            gemm='cublas',matmul_precision='fp32',cache_weights=True,allow_tf32=False,parallel_shell=False,
            wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False)
SPEC = dict(shape=[8,2048,64],stride=[131072,64,1],dtype='torch.float32',device='cuda:0',
            parameter_shape=[8192],parameter_stride=[1],configuration={},phase='training',
            cache_shape=[2,8,256],cache_stride=[2048,256,1],cache_dtype='torch.float32')


class Runner:
    def __init__(self, *, score=None, accept=None, estimate=None, peak=None, reference=True, error=None):
        self.score = score or (lambda o: 100.)
        self.accept = accept or (lambda o:True)
        self.capacity = estimate or (lambda o:10)
        self.peak = peak or (lambda o:10)
        self.reference = reference
        self.error = error
        self.calls=[];self.reference_calls=[]
    def prepare_references(self, options):
        self.reference_calls.append(dict(options))
        return dict(passed=self.reference,vs_fp64={})
    def estimate(self, options): return self.capacity(options)
    def evaluate(self, options, *, measure, warmup, repeats):
        self.calls.append((dict(options),measure,warmup,repeats))
        if self.error: self.error(options)
        row=dict(accepted=self.accept(options),peak_incremental_bytes=self.peak(options),
                 vs_strict={},vs_fp64={})
        if not row['accepted']: row['reason']='accuracy'
        if measure:
            value=self.score(options)
            row.update(host_ms_median=value,event_ms_median=value*.9,
                       samples_host_ms=[value]*repeats,samples_event_ms=[value*.9]*repeats)
        return row


def search(runner=None, *, base=None, spec=None, key=None, path=None, cap=1000, count=56, tc=True, policy='strict', tune_overlap=False, fixed_window=False, **stability):
    return tuning._search(runner or Runner(),BASE if base is None else base,SPEC if spec is None else spec,
        {'unique':object.__repr__(runner)} if key is None else key,budget_bytes=cap,max_candidates=count,
        warmup=1,repeats=3,cache_path=path,allow_tensor_core=tc,accuracy_policy=policy,
        tune_overlap=tune_overlap,fixed_window=fixed_window,**stability)


class SearchContracts(unittest.TestCase):
    def setUp(self): tuning._MEMORY_CACHE.clear()
    def test_overlap_is_measured_after_kernel_plan_and_respects_capacity(self):
        base=BASE|dict(overlap=False)
        runner=Runner(score=lambda o: 1. if o['overlap'] else 10.)
        plan=search(runner,base=base,tune_overlap=True)
        self.assertTrue(plan.options['overlap'])
        self.assertTrue(any(r['search_stage']=='activation_overlap' for r in plan.report['candidates']))
        self.assertLessEqual(len(plan.report['candidates']),56)
        rejected=Runner(score=lambda o: 1. if o['overlap'] else 10.,
                        estimate=lambda o:2000 if o['overlap'] else 10)
        plan=search(rejected,base=base,tune_overlap=True)
        self.assertFalse(plan.options['overlap'])
        self.assertTrue(any(r['options']['overlap'] and r.get('reason')=='estimated_capacity' for r in plan.report['candidates']))

    def test_fixed_overlap_and_fixed_window_survive_search(self):
        base=BASE|dict(overlap=False,state_stride=2)
        runner=Runner(score=lambda o:1. if o['overlap'] or o['window_size']!=2048 or o['state_stride']!=2 else 10.)
        plan=search(runner,base=base,spec=SPEC|dict(shape=[8,8192,64]),fixed_window=True)
        self.assertTrue(all(not o['overlap'] and o['window_size']==2048 and o['state_stride']==2 for o,*_ in runner.calls))
        self.assertEqual(plan.options['window_size'],2048)

    def test_overlap_search_does_not_apply_to_inference(self):
        for phase in ('prefill','decode'):
            runner=Runner(score=lambda o:1. if o['overlap'] else 10.)
            plan=search(runner,base=BASE|dict(overlap=False),spec=SPEC|dict(phase=phase),tune_overlap=True)
            self.assertFalse(plan.options['overlap'])
            self.assertFalse(any(r['search_stage']=='activation_overlap' for r in plan.report['candidates']))

    def test_search_contract_has_separate_cache_key(self):
        base=BASE|dict(overlap=False)
        key={'case':'policy-separated'}
        a=search(Runner(),base=base,key=key)
        b=search(Runner(),base=base,key=key,tune_overlap=True)
        c=search(Runner(),base=base,key=key,fixed_window=True)
        self.assertEqual(len({a.key,b.key,c.key}),3)
        self.assertFalse(b.report['cache_hit'] or c.report['cache_hit'])

    def test_direct_core_large_chunk_joint_probe(self):
        def score(o):
            if o['wy_tensor_backward'] and o['wy_core_precision']=='bf16':
                return 1. if o['wy_chunk_size']==64 and o['wy_tensor_warps']==2 else 1000.
            return 100.
        plan=search(Runner(score=score),spec=SPEC|dict(dtype='torch.bfloat16'))
        self.assertTrue(plan.options['wy_tensor_backward'])
        self.assertEqual((plan.options['wy_core_precision'],plan.options['wy_chunk_size']),('bf16',64))

    def test_joint_chunk_tensor_core_does_not_get_stuck_at_losing_c32(self):
        def score(o):
            if o['wy_precision']=='bf16x6': return 20. if o['wy_chunk_size']==64 and o['wy_tensor_warps']==4 else 140.
            return 100.
        runner=Runner(score=score)
        plan=search(runner)
        self.assertEqual((plan.options['wy_precision'],plan.options['wy_chunk_size'],plan.options['wy_tensor_warps']),('bf16x6',64,4))
        self.assertTrue(any(o['wy_precision']=='bf16x6' and o['wy_chunk_size']==32 for o,*_ in runner.calls))
        self.assertTrue(any(o['batch_tile']==8 for o,*_ in runner.calls[:5]))
        self.assertLessEqual(len(plan.report['candidates']),56)
    def test_batch_boundary_interaction_does_not_freeze_old_serial_winner(self):
        def score(o):
            batch=o['batch_tile'] or 8
            if o['wy_value_tile']==4:
                return {1:35.,4:18.,8:12.}[batch]
            return {1:80.,4:100.,8:120.}[batch]
        plan=search(Runner(score=score))
        self.assertEqual((plan.options['batch_tile'],plan.options['wy_value_tile']),(8,4))
        self.assertTrue(any(r['search_stage']=='joint_batch_boundary' for r in plan.report['candidates']))
        self.assertLessEqual(len(plan.report['candidates']),56)
    def test_batch_revisited_after_shell_and_window_change(self):
        def score(o):
            batch=o['batch_tile'] or 8
            base=70. if batch==1 else 100.
            if o['wy_value_tile']==4: base-=10.
            if o['parallel_shell']:
                base-=15.
                if batch==8: base-=10.
            if o['window_size']==512:
                base-=5.
                if o['parallel_shell'] and batch==8: base-=50.
            return base
        runner=Runner(score=score);plan=search(runner)
        self.assertEqual((plan.options['batch_tile'],plan.options['window_size'],plan.options['parallel_shell']), (8,512,True))
        final=[r for r in plan.report['candidates'] if r['search_stage']=='batch_revisit']
        self.assertTrue(any(r['options']['parallel_shell'] and r['options']['window_size']==512 and r['options']['batch_tile']==8 for r in final))
        self.assertLessEqual(len(plan.report['candidates']),56)
    def test_training_stride_one_removes_replay_when_capacity_allows(self):
        runner=Runner(score=lambda o:10. if o['state_stride']==1 else 100.)
        plan=search(runner,base=BASE|dict(state_stride=2),spec=SPEC|dict(shape=[8,8192,64]))
        self.assertEqual(plan.options['state_stride'],1)
        windows=[r for r in plan.report['candidates'] if r['search_stage']=='window_checkpoint']
        self.assertTrue(any(r['options']['window_size']==2048 and r['options']['state_stride']==1 for r in windows))
        self.assertTrue(any(r['options']['window_size']==512 and r['options']['state_stride']==1 for r in windows))
        self.assertTrue(any(r['search_stage']=='batch_revisit' and r['options']['state_stride']==1
                            for r in plan.report['candidates']))
        self.assertLessEqual(len(plan.report['candidates']),56)
    def test_stride_one_rejected_when_checkpoint_tape_exceeds_budget(self):
        runner=Runner(score=lambda o:1. if o['state_stride']==1 else 100.,
                      estimate=lambda o:2000 if o['state_stride']==1 else 10)
        plan=search(runner,base=BASE|dict(state_stride=2),spec=SPEC|dict(shape=[8,8192,64]))
        self.assertEqual(plan.options['state_stride'],2)
        self.assertTrue(any(r['options']['state_stride']==1 and r.get('reason')=='estimated_capacity'
                            for r in plan.report['candidates']))
        self.assertTrue(all(o['state_stride']==2 for o,*_ in runner.calls))
    def test_checkpoint_replay_tuning_only_applies_when_training_can_replay(self):
        for phase in ('prefill','training'):
            runner=Runner()
            search(runner,base=BASE|dict(state_stride=2),spec=SPEC|dict(shape=[8,128,64],phase=phase))
            self.assertTrue(all(o['state_stride']==2 for o,*_ in runner.calls))
        base=BASE|dict(state_stride=2)
        for stride in (0,-1,3,2**31,1.5,True):
            self.assertIsNone(tuning._cached_options({'options':base|dict(state_stride=stride)},base,'training',8192,True))
        self.assertIsNotNone(tuning._cached_options({'options':base|dict(state_stride=1)},base,'training',8192,True))
    def test_bf16_reference_failure_reports_real_budget_and_tensor(self):
        class Failed(Runner):
            def prepare_references(self,options):
                return {'passed':False,'vs_fp64':{'dparams':dict(valid=True,passed=False,
                    atol=.03,rtol=.1,max_scaled_error=1.2,elements_outside_tolerance=4,
                    actual_dtype='torch.bfloat16',reference_dtype='torch.float64')}}
        runner=Failed()
        with self.assertRaises(tuning.AutotuneError) as caught:
            search(runner,spec=SPEC|dict(dtype='torch.bfloat16'))
        message=str(caught.exception)
        self.assertIn('activation_dtype=torch.bfloat16',message)
        self.assertIn('dparams: atol=0.03, rtol=0.1',message)
        self.assertIn('outside=4',message)
        report=caught.exception.report
        self.assertEqual(report['reference_failures'][0]['tensor'],'dparams')
        self.assertEqual(report['accuracy_budgets']['gradient'],dict(atol=.03,rtol=.1))
        self.assertFalse(runner.calls)
    def test_accuracy_rejection_beats_speed(self):
        runner=Runner(score=lambda o:1. if o['wy_precision']=='bf16x6' else 10.,
                      accept=lambda o:o['wy_precision']!='bf16x6')
        plan=search(runner)
        self.assertEqual(plan.options['wy_precision'],'fp32')
        self.assertTrue(any(r.get('reason')=='accuracy' for r in plan.report['candidates']))
        self.assertEqual(plan.report['accuracy_budgets'],tuning._budgets('torch.float32'))
    def test_slower_tensor_core_keeps_simt(self):
        plan=search(Runner(score=lambda o:100. if o['wy_precision']=='bf16x6' else 10.))
        self.assertEqual(plan.options['wy_precision'],'fp32')
    def test_memory_preflight_and_measured_rejection(self):
        runner=Runner(estimate=lambda o:2000 if o['wy_tensor_warps']==4 else 10,
                      peak=lambda o:2000 if o['wy_tensor_warps']==2 else 10,
                      score=lambda o:1. if o['wy_tensor_warps']>1 else 100.)
        plan=search(runner)
        reasons={r.get('reason') for r in plan.report['candidates']}
        self.assertTrue({'estimated_capacity','measured_capacity'} <= reasons)
        self.assertEqual(plan.options['wy_tensor_warps'],1)
        self.assertFalse(any(o['wy_tensor_warps']==4 for o,*_ in runner.calls))
    def test_serial_and_parallel_rows_are_measured_for_training(self):
        runner=Runner(score=lambda o: 1. if o['parallel_param_grads'] and o['param_grad_rows']==512 else 20.)
        plan=search(runner)
        self.assertEqual((plan.options['parallel_param_grads'],plan.options['param_grad_rows']),(True,512))
        self.assertTrue(any(not o['parallel_param_grads'] for o,*_ in runner.calls))
    def test_decode_forces_recurrence_and_respects_batch_cap(self):
        runner=Runner();spec=SPEC|dict(phase='decode',shape=[8,1,64])
        plan=search(runner,spec=spec,base=BASE|dict(batch_tile=4))
        self.assertTrue(all(o['recurrence']=='recurrent' and o['wy_precision']=='fp32' and
                            o['window_size']==1 and not o['parallel_param_grads'] and o['batch_tile']<=4
                            for o,*_ in runner.calls))
        self.assertEqual(plan.report['objective'],'decode')
    def test_explicit_no_tensor_core(self):
        runner=Runner();search(runner,tc=False)
        self.assertTrue(all(o['wy_precision']=='fp32' for o,*_ in runner.calls))
    def test_independent_core_candidates_covered_by_default_budget(self):
        runner=Runner();plan=search(runner)
        candidates=[o for o,*_ in runner.calls]
        self.assertTrue(any(o['wy_tensor_backward'] and not o['wy_tensor_boundary'] for o in candidates))
        self.assertTrue(any(o['wy_tensor_boundary'] and not o['wy_tensor_backward'] for o in candidates))
        self.assertTrue(any(o['wy_tensor_backward'] and o['wy_tensor_boundary'] for o in candidates))
        for w in (1,2,4):
            self.assertTrue(any(o['wy_tensor_boundary'] and not o['wy_tensor_backward'] and o['wy_tensor_warps']==w for o in candidates))
            self.assertTrue(any(o['wy_tensor_backward'] and o['wy_tensor_boundary'] and o['wy_tensor_warps']==w for o in candidates))
        self.assertTrue(any(o['wy_parallel_solve'] for o in candidates))
        self.assertLessEqual(len(plan.report['candidates']),56)
        for flags in ('wy_tensor_backward','wy_tensor_boundary','wy_parallel_solve'):
            self.assertFalse(runner.reference_calls[0][flags])
    def test_boundary_only_prefill_warps_and_large_windows_fit_budget(self):
        runner=Runner(score=lambda o: 10000./o['window_size']/(2 if o['wy_tensor_boundary'] and o['wy_tensor_warps']==4 else 1))
        plan=search(runner,spec=SPEC|dict(phase='prefill',shape=[8,8192,64]))
        self.assertTrue(plan.options['wy_tensor_boundary'])
        self.assertEqual((plan.options['wy_tensor_warps'],plan.options['window_size']),(4,8192))
        self.assertLessEqual(len(plan.report['candidates']),56)
        self.assertTrue(all(not o['wy_tensor_backward'] and not o['wy_parallel_solve'] for o,*_ in runner.calls))
        signatures=[tuning._json(r['options']) for r in plan.report['candidates']]
        self.assertEqual(len(signatures),len(set(signatures)))

    def test_new_core_accuracy_rejection_keeps_strict_contract(self):
        for flag in ('wy_tensor_backward','wy_tensor_boundary','wy_parallel_solve'):
            runner=Runner(score=lambda o:1. if o[flag] else 100., accept=lambda o:not o[flag])
            plan=search(runner,spec=SPEC|dict(dtype='torch.bfloat16'))
            self.assertFalse(plan.options[flag])
            self.assertTrue(any(r['options'][flag] and r.get('reason')=='accuracy' for r in plan.report['candidates']))
            self.assertEqual(plan.report['accuracy_budgets']['gradient'],dict(atol=.03,rtol=.1))
    def test_new_core_canonicalization_tracks_phase_and_fixed_boundary_solve(self):
        enabled=BASE|dict(wy_tensor_backward=True,wy_tensor_boundary=True,wy_parallel_solve=True,wy_tensor_warps=4)
        train=tuning._canonical(enabled,'training',2048)
        self.assertTrue(train['wy_tensor_backward'] and train['wy_tensor_boundary'])
        self.assertEqual(train['wy_tensor_warps'],4)
        self.assertFalse(train['wy_parallel_solve'])
        self.assertEqual(train['wy_value_tile'],0)
        prefill=tuning._canonical(enabled,'prefill',2048)
        self.assertFalse(prefill['wy_tensor_backward'] or prefill['wy_parallel_solve'])
        self.assertTrue(prefill['wy_tensor_boundary'])
        self.assertEqual(prefill['wy_tensor_warps'],4)
        for phase,tokens in (('decode',1),('prefill',1),('training',1)):
            opts=tuning._canonical(enabled,phase,tokens)
            self.assertFalse(any(opts[k] for k in ('wy_tensor_backward','wy_tensor_boundary','wy_parallel_solve')))
    def test_no_tensor_core_disables_new_routes_even_from_base_or_cache(self):
        enabled=BASE|dict(wy_tensor_backward=True,wy_tensor_boundary=True,wy_precision='bf16x6')
        runner=Runner();search(runner,base=enabled,tc=False)
        self.assertTrue(all(o['wy_precision']=='fp32' and not o['wy_tensor_backward'] and not o['wy_tensor_boundary'] for o,*_ in runner.calls))
        for flag in ('wy_tensor_backward','wy_tensor_boundary'):
            self.assertIsNone(tuning._cached_options({'options':BASE|{flag:True}},BASE,'training',2048,False))
    def test_large_finite_windows_are_measured_and_capacity_gated(self):
        spec=SPEC|dict(shape=[8,8192,64])
        runner=Runner(score=lambda o:10000./o['window_size'])
        plan=search(runner,spec=spec)
        self.assertEqual(plan.options['window_size'],8192)
        self.assertTrue(any(o['window_size']==4096 for o,*_ in runner.calls))
        self.assertTrue(any(o['window_size']==8192 for o,*_ in runner.calls))
        runner=Runner(score=lambda o:10000./o['window_size'],estimate=lambda o:2000 if o['window_size']>2048 else 10)
        plan=search(runner,spec=spec)
        self.assertLessEqual(plan.options['window_size'],2048)
        self.assertTrue(any(r['options']['window_size']==8192 and r.get('reason')=='estimated_capacity' for r in plan.report['candidates']))
    def test_explicit_tiny_candidate_limit_is_still_hard_bound(self):
        for count in (2,8,24):
            plan=search(Runner(),count=count)
            self.assertLessEqual(len(plan.report['candidates']),count)

    def test_direct_candidates_are_separate_and_available_inside_budget(self):
        runner=Runner(score=lambda o:1. if o['wy_core_precision']=='bf16' and o['wy_tensor_backward'] else 100.)
        plan=search(runner)
        self.assertEqual(plan.options['wy_core_precision'],'bf16')
        self.assertTrue(plan.options['wy_tensor_backward'])
        self.assertTrue(any(o['wy_precision']=='bf16' for o,*_ in runner.calls))
        self.assertTrue(any(o['wy_core_precision']=='bf16x6' and o['wy_tensor_backward'] for o,*_ in runner.calls))
        self.assertLessEqual(len(plan.report['candidates']),56)

    def test_fla_policy_retains_strict_failure_but_evaluates_candidates(self):
        class FLAReady(Runner):
            def prepare_references(self,options):
                return {'passed':False,'policy_reference_valid':True,'vs_fp64':{'dparams':dict(valid=True,passed=False)}}
        runner=FLAReady(score=lambda o:1. if o['wy_precision']=='bf16' else 100.)
        plan=search(runner,policy='fla_comparable')
        self.assertTrue(runner.calls)
        self.assertFalse(plan.report['reference_validation']['passed'])
        self.assertEqual(plan.options['wy_precision'],'bf16')
        self.assertEqual(plan.report['accuracy_budgets'],tuning._budgets('torch.float32'))
        self.assertEqual(plan.report['accuracy_policy']['name'],'fla_comparable')
        with self.assertRaises(tuning.AutotuneError): search(FLAReady())

    def test_distribution_policy_has_distinct_identity_and_strict_failures(self):
        class Ready(Runner):
            def prepare_references(self,options):
                return {'passed':False,'policy_reference_valid':True,'vs_fp64':{}}
        key={'policy':'distinct'}
        pointwise=search(Ready(),policy='fla_comparable',key=key)
        distribution=search(Ready(),policy='fla_distribution',key=key)
        self.assertNotEqual(pointwise.key,distribution.key)
        self.assertEqual(distribution.report['accuracy_policy']['name'],'fla_distribution')
        self.assertFalse(distribution.report['reference_validation']['passed'])
        self.assertFalse(distribution.report['cache_hit'])

    def test_fla_policy_invalid_reference_still_stops_before_timing(self):
        runner=Runner(reference=True)
        with self.assertRaises(tuning.AutotuneError): search(runner,policy='fla_comparable')
        self.assertFalse(runner.calls)

    def test_policy_and_fla_identity_separate_cache(self):
        class Ready(Runner):
            def prepare_references(self,options):
                return {'passed':True,'policy_reference_valid':True,'vs_fp64':{}}
        key={'case':'policy','official_fla':{'source_hash':'a'}}
        strict=search(Ready(),key=key)
        relative=search(Ready(),key=key,policy='fla_comparable')
        changed=search(Ready(),key=dict(key,official_fla={'source_hash':'b'}),policy='fla_comparable')
        self.assertEqual(len({strict.key,relative.key,changed.key}),3)
        self.assertFalse(relative.report['cache_hit'])

    def test_frozen_copy_contract(self):
        plan=search(Runner());old=plan.options
        plan.options['window_size']=1;plan.report['candidates'].clear()
        self.assertEqual(plan.options,old);self.assertTrue(plan.report['candidates'])
        with self.assertRaises(Exception): plan.key='changed'
    def test_cached_current_data_revalidated_without_retiming(self):
        first=Runner();plan=search(first,key={'case':1})
        second=Runner();hit=search(second,key={'case':1})
        self.assertEqual(plan.key,hit.key);self.assertTrue(hit.report['cache_hit'])
        self.assertEqual(len(second.reference_calls),1)
        self.assertEqual(len(second.calls),1);self.assertFalse(second.calls[0][1])
        self.assertIsNone(hit.report['selected_host_ms_median'])
    def test_cached_accuracy_failure_retunes(self):
        plan=search(Runner(score=lambda o:1. if o['wy_value_tile']==8 else 10.),key={'case':2})
        self.assertEqual(plan.options['wy_value_tile'],8)
        runner=Runner(accept=lambda o:o['wy_value_tile']!=8)
        retuned=search(runner,key={'case':2})
        self.assertFalse(retuned.report['cache_hit']);self.assertTrue(any(c[1] for c in runner.calls))
        self.assertNotEqual(retuned.options['wy_value_tile'],8)
    def test_cache_does_not_lower_projection_precision(self):
        key={'case':3};digest=tuning._digest(dict(key,accuracy_policy=tuning.accuracy_policy_metadata('strict')))
        tuning._MEMORY_CACHE[digest]={'options':BASE|dict(matmul_precision='bf16')}
        plan=search(Runner(),key=key)
        self.assertFalse(plan.report['cache_hit']);self.assertEqual(plan.options['matmul_precision'],'fp32')
    def test_malformed_disk_cache_is_ignored_and_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plans.json'
            for malformed in ('[]','null','42','{"schema":1,"entries":[]}','not json'):
                path.write_text(malformed)
                plan=search(Runner(),key={'malformed':malformed},path=path)
                self.assertFalse(plan.report['cache_hit'])
                self.assertEqual(tuning._read_cache(path,plan.key)['options'],plan.options)
    def test_reference_failure_is_reported_and_never_timed(self):
        runner=Runner(reference=False)
        with self.assertRaises(tuning.AutotuneError) as caught: search(runner)
        self.assertEqual(caught.exception.report['status'],'reference_failed')
        self.assertFalse(runner.calls)
    def test_empty_feasible_set_is_error_not_a_fallback(self):
        with self.assertRaises(tuning.AutotuneError) as caught: search(Runner(accept=lambda o:False))
        self.assertEqual(caught.exception.report['status'],'no_valid_candidate')
        self.assertTrue(all(not r['accepted'] for r in caught.exception.report['candidates']))
    def test_nonfinite_timing_is_rejected_and_report_json_remains_finite(self):
        plan=search(Runner(score=lambda o:float('nan') if o['wy_precision']=='bf16x6' else 1.))
        self.assertEqual(plan.options['wy_precision'],'fp32')
        self.assertTrue(any(r.get('reason')=='invalid_timing' for r in plan.report['candidates']))
    def test_illegal_access_stops_search(self):
        def fail(o): raise RuntimeError('CUDA: illegal memory access')
        runner=Runner(error=fail)
        with self.assertRaises(tuning.AutotuneError) as caught: search(runner)
        self.assertEqual(caught.exception.report['status'],'device_error');self.assertEqual(len(runner.calls),1)
    def test_capacity_change_revalidates_cached_candidate(self):
        key={'case':4};search(Runner(),key=key)
        runner=Runner(estimate=lambda o:1000 if o['batch_tile']==0 else 5)
        plan=search(runner,key=key,cap=100)
        self.assertFalse(plan.report['cache_hit']);self.assertGreater(plan.options['batch_tile'],0)
    def test_contract_fields_change_cache_key(self):
        key={'shape':[8,2048,64],'phase':'training','abi':7,'device':'SM100','build':'a','dtype':'bf16','budget':123}
        first=search(Runner(),key=key)
        for field,value in (('shape',[1,2048,64]),('phase','prefill'),('abi',8),('device','SM120'),
                            ('build','b'),('dtype','fp32'),('budget',124)):
            changed=search(Runner(),key=key|{field:value})
            self.assertNotEqual(first.key,changed.key);self.assertFalse(changed.report['cache_hit'])
    def test_cached_batch_cannot_exceed_callers_explicit_cap(self):
        base=BASE|dict(batch_tile=2)
        self.assertIsNone(tuning._cached_options({'options':base|dict(batch_tile=8)},base,'training',2048,True))


class StabilityContracts(unittest.TestCase):
    def setUp(self): tuning._MEMORY_CACHE.clear()

    @staticmethod
    def confirm(scores, actual, **settings):
        report={'objective':'forward_backward','candidates':[
            dict(options={'name':name},accepted=True,host_ms_median=value) for name,value in scores]}
        runner=Runner(score=lambda o:actual[o['name']])
        winner=tuning._confirm_finalists(runner,report,budget_bytes=1000,warmup=3,
            settings=tuning._stability_settings(settings.get('count',4),settings.get('rounds',4),7,settings.get('effect',.02)))
        return winner,report,runner

    def test_confirmation_overturns_lucky_discovery_sample(self):
        winner,report,runner=self.confirm([('control',8.),('lucky',1.),('fast',4.)],
                                         dict(control=8.,lucky=12.,fast=4.))
        self.assertEqual(winner['options']['name'],'fast')
        self.assertEqual(report['confirmation']['selected_host_ms_median'],4.)
        self.assertTrue(all(warm==3 and repeats==7 for _,_,warm,repeats in runner.calls))

    def test_complete_latin_cycles_balance_position_and_counts(self):
        _,report,_=self.confirm([('control',8.),('b',7.),('c',6.)],dict(control=8.,b=7.,c=6.))
        final=report['confirmation']
        self.assertEqual(final['effective_rounds'],6)
        for index in final['candidate_indices']:
            positions=[order.index(index) for order in final['round_order']]
            self.assertEqual([positions.count(i) for i in range(3)],[2,2,2])
        self.assertEqual(len(final['visits']),18)

    def test_near_tie_keeps_qualified_control(self):
        winner,report,_=self.confirm([('control',10.),('candidate',9.9)],dict(control=10.,candidate=9.9))
        self.assertEqual(winner['options']['name'],'control')
        self.assertFalse(report['confirmation']['comparisons'][0]['replace'])
        self.assertEqual(report['confirmation']['objective'],'forward_backward')

    def test_single_fast_round_does_not_displace_stable_incumbent(self):
        report={'objective':'prefill','candidates':[dict(options={'name':name},accepted=True,host_ms_median=v)
            for name,v in (('control',10.),('noisy',1.))]}
        counts={'control':0,'noisy':0}
        class Noisy(Runner):
            def evaluate(self,options,**kwargs):
                name=options['name']; i=counts[name];counts[name]+=1
                value=10. if name=='control' else [1.,11.,11.,11.][i]
                self.score=lambda _:value
                return super().evaluate(options,**kwargs)
        winner=tuning._confirm_finalists(Noisy(),report,budget_bytes=1000,warmup=3,
            settings=tuning._stability_settings(4,4,7,.02))
        self.assertEqual(winner['options']['name'],'control')
        self.assertEqual(report['confirmation']['comparisons'][0]['wins_by_minimum_effect'],1)
        noisy=next(row for row in report['confirmation']['summaries'] if row['candidate_index']==1)
        self.assertEqual(noisy['host_ms']['minimum'],1.)
        self.assertEqual(noisy['host_ms']['median'],11.)

    def test_aggregate_speed_needs_paired_round_wins(self):
        report={'objective':'training','candidates':[dict(options={'name':name},accepted=True,host_ms_median=v)
            for name,v in (('control',10.),('volatile',1.))]}
        counts={'control':0,'volatile':0}
        class Alternating(Runner):
            def evaluate(self,options,**kwargs):
                name=options['name'];i=counts[name];counts[name]+=1
                self.score=lambda _:10. if name=='control' else [1.,12.,1.,12.][i]
                return super().evaluate(options,**kwargs)
        winner=tuning._confirm_finalists(Alternating(),report,budget_bytes=1000,warmup=0,
            settings=tuning._stability_settings(4,4,7,.02))
        self.assertEqual(winner['options']['name'],'control')
        row=report['confirmation']['comparisons'][0]
        self.assertLess(row['median_ratio'],.98)
        self.assertEqual(row['wins_by_minimum_effect'],2)
        self.assertFalse(row['replace'])

    def test_finalist_accuracy_failure_cannot_keep_old_fast_score(self):
        class FailsConfirmation(Runner):
            def evaluate(self,options,**kwargs):
                row=super().evaluate(options,**kwargs)
                if kwargs['repeats']==7 and options['wy_precision']=='bf16':
                    row.update(accepted=False,reason='accuracy')
                return row
        plan=search(FailsConfirmation(score=lambda o:1. if o['wy_precision']=='bf16' else 10.))
        self.assertNotEqual(plan.options['wy_precision'],'bf16')
        self.assertTrue(any(r.get('confirmation_rejected') for r in plan.report['candidates']))

    def test_all_fresh_failures_are_not_silently_fallbacks(self):
        class AllFail(Runner):
            def evaluate(self,options,**kwargs):
                row=super().evaluate(options,**kwargs)
                if kwargs['repeats']==7:row.update(accepted=False,reason='accuracy')
                return row
        with self.assertRaises(tuning.AutotuneError) as ctx:search(AllFail())
        self.assertEqual(ctx.exception.report['status'],'no_valid_finalist')
        self.assertEqual(ctx.exception.report['confirmation']['status'],'no_valid_finalist')
        self.assertFalse(tuning._MEMORY_CACHE)

    def test_confirmation_checks_capacity_and_invalid_samples(self):
        for reason in ('measured_capacity','invalid_timing'):
            class Changed(Runner):
                def evaluate(self,options,**kwargs):
                    row=super().evaluate(options,**kwargs)
                    if kwargs['repeats']==7 and options['wy_precision']=='bf16':
                        if reason=='measured_capacity':row['peak_incremental_bytes']=2000
                        else:row['samples_host_ms']=[float('nan')]*7
                    return row
            plan=search(Changed(score=lambda o:1. if o['wy_precision']=='bf16' else 10.))
            self.assertNotEqual(plan.options['wy_precision'],'bf16')
            self.assertTrue(any(v.get('reason')==reason for v in plan.report['confirmation']['visits']))
            tuning._json(plan.report)

    def test_confirmation_checks_estimated_capacity_before_execution(self):
        report={'objective':'decode','candidates':[dict(options={'name':n},accepted=True,host_ms_median=v)
                for n,v in (('control',10.),('large',1.))]}
        runner=Runner(score=lambda o:10.,estimate=lambda o:2000 if o['name']=='large' else 10)
        winner=tuning._confirm_finalists(runner,report,budget_bytes=100,warmup=3,
            settings=tuning._stability_settings(4,4,7,.02))
        self.assertEqual(winner['options']['name'],'control')
        self.assertTrue(all(call[0]['name']=='control' for call in runner.calls))

    def test_confirmation_device_error_stops_immediately(self):
        class Poisoned(Runner):
            def evaluate(self,options,**kwargs):
                if kwargs['repeats']==7:raise RuntimeError('CUDA illegal memory access')
                return super().evaluate(options,**kwargs)
        with self.assertRaises(tuning.AutotuneError) as ctx:search(Poisoned())
        self.assertEqual(ctx.exception.report['status'],'device_error')
        self.assertEqual(len(ctx.exception.report['confirmation']['visits']),1)

    def test_cache_retains_selection_evidence_but_not_fresh_time_claim(self):
        key={'stability':'cache'}
        first=search(Runner(),key=key)
        reused=search(Runner(),key=key)
        self.assertTrue(reused.report['cache_hit'])
        self.assertIsNone(reused.report['selected_host_ms_median'])
        self.assertEqual(reused.report['cached_selection']['objective'],'forward_backward')
        self.assertEqual(reused.report['cached_selection']['method'],'balanced_finalists_v1')
        for settings in (dict(finalist_count=3),dict(finalist_rounds=6),dict(finalist_repeats=9),dict(min_improvement=.05)):
            changed=search(Runner(),key=key,**settings)
            self.assertFalse(changed.report['cache_hit'])
            self.assertNotEqual(changed.key,first.key)

    def test_confirmation_work_is_explicitly_bounded(self):
        runner=Runner();plan=search(runner,count=8)
        report=plan.report
        self.assertLessEqual(len(report['candidates']),8)
        self.assertLessEqual(len(report['confirmation']['visits']),report['stability']['max_finalist_evaluations'])
        self.assertLessEqual(len(runner.calls),report['max_measurement_evaluations'])

    def test_settings_reject_unbounded_or_invalid_values(self):
        for setting in (dict(finalist_count=1),dict(finalist_count=9),dict(finalist_rounds=1),dict(finalist_rounds=33),
                        dict(finalist_repeats=0),dict(finalist_repeats=101),dict(min_improvement=-1),
                        dict(min_improvement=float('nan')),dict(min_improvement=1),dict(min_improvement=True)):
            with self.assertRaises(ValueError):search(Runner(),**setting)


class ProbeTensor:
    """Small arithmetic adapter for actual cotangent-copy/metadata code."""
    layout='strided'
    def __init__(self,values,dtype='torch.float32',device='cuda:0',shape=None):
        self.values=list(values);self.dtype=dtype;self.device=device
        self.shape=tuple(shape) if shape is not None else (len(values),)
    def stride(self): return (1,)*len(self.shape)
    def numel(self): return len(self.values)
    def detach(self): return self
    def clone(self): return ProbeTensor(self.values,self.dtype,self.device,self.shape)
    def to(self,dtype=None,*,device=None):
        return ProbeTensor(self.values,dtype or self.dtype,device or self.device,self.shape)
    def double(self): return self.to('torch.float64')
    def abs(self): return ProbeTensor([abs(x) for x in self.values],self.dtype,self.device,self.shape)
    def max(self): return max(self.values)
    def __truediv__(self,x): return ProbeTensor([v/x for v in self.values],self.dtype,self.device,self.shape)
    def square(self): return ProbeTensor([x*x for x in self.values],self.dtype,self.device,self.shape)
    def mean(self): return sum(self.values)/len(self.values)


class ProbeRuntime:
    float32='torch.float32';strided='strided'
    def __init__(self): self.seeds=[];self.draws=[]
    def is_tensor(self,value): return isinstance(value,ProbeTensor)
    def isfinite(self,value): return SimpleNamespace(all=lambda:all(math.isfinite(v) for v in value.values))
    def Generator(self,**kw):
        owner=self
        class Generator:
            def manual_seed(self,seed): owner.seeds.append((kw,seed));return self
        return Generator()
    def randn(self,shape,**kw):
        self.draws.append((shape,kw))
        return ProbeTensor([.5,-2.],kw['dtype'],'cpu',shape)


class RuntimeContracts(unittest.TestCase):
    def test_strict_runner_does_not_load_official_fla(self):
        module=SimpleNamespace(WeightCacheSession=object,native_forward=None)
        fla=SimpleNamespace(fla_metadata=lambda **kw: (_ for _ in ()).throw(AssertionError('unexpected FLA load')))
        with patch.dict(sys.modules,{'shared_gdn_cuda.torch.module':module,
                                     'shared_gdn_cuda.torch.fla_reference':fla}):
            runner=tuning._TorchRunner(SimpleNamespace(),SimpleNamespace(dtype='torch.bfloat16',device='cuda:0'),
                None,None,None,'prefill','torch.bfloat16',100,100)
        self.assertEqual(runner.accuracy_policy,'strict')
        self.assertIsNone(runner.fla_identity)

    def test_actual_reference_preparation_distinguishes_tail_from_invalid(self):
        for strict_valid in (True,False):
            runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
            runner.x=SimpleNamespace(ndim=2);runner.torch=SimpleNamespace(float64='float64')
            runner.accuracy_dtype='torch.bfloat16';runner.budgets=tuning._budgets('bf16')
            runner.validation_budget_bytes=100;runner.reference_capacity=[]
            runner.accuracy_policy='fla_comparable';runner.fla_identity={'source_hash':'real-source-marker'}
            runner._collect=lambda options,dtype=None,**kw: {'origin':'oracle' if dtype else 'strict'}
            runner._collect_fla=lambda: {'origin':'fla'}
            runner._metrics=lambda actual,ref: {'dparams':dict(valid=strict_valid if actual['origin']=='strict' else True,passed=False)}
            runner._policy_metrics=lambda actual:{'dparams':dict(valid=True,passed=True)}
            result=runner.prepare_references(BASE)
            self.assertFalse(result['passed'])
            self.assertFalse(result['fla_vs_fp64']['dparams']['passed'])
            self.assertEqual(result['policy_reference_valid'],strict_valid)
            self.assertEqual(runner.oracle,{'origin':'oracle'})
            self.assertEqual(runner.fla,{'origin':'fla'})

    def test_actual_fla_collection_preserves_batch_cotangents_and_phase(self):
        class Value:
            def __init__(self,shape): self.shape=shape;self.ndim=len(shape)
            def numel(self): return math.prod(self.shape)
            def detach(self): return self
            def cpu(self): return self
        class Runtime:
            def __init__(self):
                self.enabled=True;self.grads=[]
                self.cuda=SimpleNamespace(synchronize=lambda *a:None,memory_allocated=lambda *a:0,
                    reset_peak_memory_stats=lambda *a:None,max_memory_allocated=lambda *a:12)
                self.autograd=SimpleNamespace(grad=self.grad)
            @contextmanager
            def set_grad_enabled(self,enabled):
                previous=self.enabled;self.enabled=enabled
                try: yield
                finally: self.enabled=previous
            def grad(self,outputs,leaves,seeds):
                self.grads.append((outputs,leaves,seeds,self.enabled))
                return leaves
        for phase in ('training','prefill','decode'):
            runtime=Runtime();runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
            runner.torch=runtime;runner.phase=phase;runner.device='cuda:0';runner.owned_cache_bytes=0
            runner.x=Value((8,1 if phase=='decode' else 32,4));runner.params=Value((8,));runner.initial=Value((2,8,4))
            runner.cfg=SimpleNamespace(dim=4,heads=1,key_dim=2,value_dim=2,loops=2)
            runner.validation_budget_bytes=10**9;runner.reference_capacity=[];runner.fla_chunk_size=32
            seeds=(Value(runner.x.shape),Value(runner.initial.shape))
            clones=(runner.x,runner.params,runner.initial)
            runner._clones=lambda:clones;runner._cotangents=lambda *args:seeds
            calls=[]
            def official(x,params,cfg,**kw):
                calls.append((x,params,kw,runtime.enabled))
                return x,kw['initial']
            runner.fla_forward=official
            result=runner._collect_fla()
            self.assertEqual(calls[0][0].shape[0],8)
            self.assertEqual(calls[0][2]['mode'],'decode' if phase=='decode' else 'chunk')
            self.assertEqual(calls[0][2]['chunk_size'],32)
            self.assertEqual(calls[0][3],phase=='training')
            self.assertEqual(bool(runtime.grads),phase=='training')
            if runtime.grads: self.assertIs(runtime.grads[0][2],seeds)
            self.assertEqual(set(result),{'outputs','cache','dx','dparams','dinitial'} if phase=='training' else {'outputs','cache'})
            self.assertTrue(runtime.enabled,'ambient mode must be restored')
            self.assertTrue(runner.reference_capacity[0]['passed'])
            runner.validation_budget_bytes=1;calls.clear()
            with self.assertRaisesRegex(RuntimeError,'before allocation'): runner._collect_fla()
            self.assertFalse(calls)

    def test_actual_candidate_policy_does_not_erase_strict_failure(self):
        class Session:
            def __init__(self,*args,**kw): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def stats(self): return {}
        for allowed in (True,False):
            runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
            runner.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda *a:None,
                memory_allocated=lambda *a:0,reset_peak_memory_stats=lambda *a:None,max_memory_allocated=lambda *a:1))
            runner.device='cuda:0';runner.owned_cache_bytes=0;runner.budget_bytes=100
            runner.session_class=Session;runner.accuracy_policy='fla_comparable'
            runner.oracle=runner.reference={}
            runner._clones=lambda:(None,None,None);runner._cotangents=lambda *a:None
            runner._one=lambda *a,**kw:{}
            runner._metrics=lambda *a:{'dparams':dict(valid=True,passed=False)}
            runner._policy_metrics=lambda *a:{'dparams':dict(valid=True,passed=allowed)}
            row=runner.evaluate(BASE,measure=False,warmup=0,repeats=1)
            self.assertEqual(row['accepted'],allowed)
            self.assertFalse(row['strict_accuracy_passed'])
            self.assertFalse(row['vs_fp64']['dparams']['passed'])
            self.assertNotIn('host_ms_median',row)

    def test_distribution_dispatch_keeps_distinct_report_key(self):
        runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
        runner.torch=object();runner.fla=object();runner.oracle=object()
        runner.budgets={};runner.parameter_slices={};runner.accuracy_policy='fla_distribution'
        with patch.object(tuning,'fla_comparable_results',return_value={'probe':{}}) as policy:
            self.assertEqual(runner._policy_metrics({}),{'probe':{}})
        self.assertEqual(policy.call_args.kwargs['policy'],'fla_distribution')
        self.assertIs(policy.call_args.args[2],runner.fla)

    def test_actual_runner_supplied_cotangents_are_exact_isolated_and_not_seeded(self):
        runtime=ProbeRuntime();x=ProbeTensor([0.,0.],'torch.bfloat16');state=ProbeTensor([0.,0.])
        dy=ProbeTensor([.125,-.75],'torch.bfloat16');ds=ProbeTensor([.03125,-.25])
        module=SimpleNamespace(WeightCacheSession=object,native_forward=None)
        with patch.dict(sys.modules,{'shared_gdn_cuda.torch.module':module}):
            runner=tuning._TorchRunner(runtime,x,None,None,state,'training',x.dtype,100,100,cotangents=(dy,ds))
            other=tuning._TorchRunner(runtime,x,None,None,state,'training',x.dtype,100,100,
                                      cotangents=(ProbeTensor([1.,-2.],'torch.bfloat16'),ProbeTensor([4.,-8.])))
        self.assertEqual(runner.dy.values,dy.values);self.assertEqual(runner.ds.values,ds.values)
        self.assertEqual(runner.dy.dtype,'torch.bfloat16');self.assertEqual(runner.ds.dtype,'torch.float32')
        self.assertEqual(runner.dy.device,'cpu');self.assertIsNot(runner.dy,dy)
        self.assertFalse(runtime.seeds);self.assertFalse(runtime.draws)
        self.assertEqual(runner.cotangent_metadata['source'],'supplied')
        self.assertEqual(runner.cotangent_metadata['dy']['max_abs'],.75)
        self.assertEqual(runner.cotangent_key,other.cotangent_key,'probe values/scales must be revalidated, not keyed')
        self.assertNotEqual(runner.cotangent_metadata['dy']['rms'],other.cotangent_metadata['dy']['rms'])
        dy.values[0]=99.;ds.values[1]=99.
        self.assertEqual(runner.dy.values,[.125,-.75]);self.assertEqual(runner.ds.values,[.03125,-.25])
    def test_default_runner_retains_original_private_unit_probes(self):
        runtime=ProbeRuntime();x=ProbeTensor([0.,0.],'torch.bfloat16');state=ProbeTensor([0.,0.])
        module=SimpleNamespace(WeightCacheSession=object,native_forward=None)
        with patch.dict(sys.modules,{'shared_gdn_cuda.torch.module':module}):
            runner=tuning._TorchRunner(runtime,x,None,None,state,'training',x.dtype,100,100)
        self.assertEqual(runtime.seeds,[({'device':'cpu'},230017)]);self.assertEqual(len(runtime.draws),2)
        self.assertEqual(runner.dy.values,[.5,-2.]);self.assertEqual(runner.ds.values,[.5,-2.])
        self.assertEqual(runner.cotangent_metadata['source'],'seeded_unit')
        self.assertEqual(runner.cotangent_key['seed'],230017)
    def test_explicit_cotangents_reject_wrong_contract_and_nonfinite_values(self):
        runtime=ProbeRuntime();x=ProbeTensor([0.,0.],'torch.bfloat16');state=ProbeTensor([0.,0.])
        dy=ProbeTensor([.125,-.75],'torch.bfloat16');ds=ProbeTensor([.03125,-.25])
        for bad in (None,dy,(dy,),('bad',ds),
                    (ProbeTensor([1.],'torch.bfloat16'),ds),
                    (ProbeTensor([1.,2.],'torch.float32'),ds),
                    (ProbeTensor([1.,2.],'torch.bfloat16','cpu'),ds),
                    (dy,ProbeTensor([float('nan'),2.])),(dy,ProbeTensor([float('inf'),2.]))):
            with self.subTest(value=repr(bad)),self.assertRaises((ValueError,TypeError)):
                tuning._explicit_cotangents(runtime,x,state,'training',bad)
        with self.assertRaisesRegex(ValueError,'phase=training'):
            tuning._explicit_cotangents(runtime,x,state,'prefill',(dy,ds))
        with self.assertRaisesRegex(ValueError,'phase=training'):
            tuning.autotune(None,None,None,phase='decode',cotangents=(dy,ds))
    def test_budgets_match_existing_benchmark_defaults_without_relaxation(self):
        from shared_gdn_cuda.torch import benchmark
        for dtype in ('float32','bfloat16'):
            args=benchmark.parse_args(['--dtype',dtype])
            budgets=tuning._budgets(dtype)
            for gradient,name in ((False,'forward'),(True,'gradient')):
                atol,rtol=benchmark.tolerances(args,gradient=gradient,fp64=True)
                self.assertEqual(budgets[name],dict(atol=atol,rtol=rtol))
    def test_actual_runner_routes_bf16_storage_budget_even_with_fp32_state(self):
        class DType:
            def __init__(self,name): self.name=name
            def __str__(self): return self.name
        fake_module=SimpleNamespace(WeightCacheSession=object,native_forward=None)
        fake_torch=SimpleNamespace(Generator=lambda **kw:SimpleNamespace(manual_seed=lambda seed:None))
        with patch.dict(sys.modules,{'shared_gdn_cuda.torch.module':fake_module}):
            for spelling in ('torch.bfloat16','bfloat16','bf16'):
                dtype=DType(spelling)
                runner=tuning._TorchRunner(fake_torch,SimpleNamespace(dtype=dtype,device='cuda:0'),
                    None,None,SimpleNamespace(dtype=DType('torch.float32')),'prefill',dtype,100,100)
                self.assertEqual(runner.accuracy_dtype,'torch.bfloat16')
                self.assertEqual(runner.budgets,{'forward':dict(atol=.02,rtol=.05),'gradient':dict(atol=.03,rtol=.1)})
            dtype=DType('torch.float32')
            runner=tuning._TorchRunner(fake_torch,SimpleNamespace(dtype=dtype,device='cuda:0'),
                None,None,SimpleNamespace(dtype=DType('torch.float32')),'prefill',dtype,100,100)
            self.assertEqual(runner.budgets,{'forward':dict(atol=5e-4,rtol=3e-3),'gradient':dict(atol=2e-3,rtol=5e-3)})
            with self.assertRaisesRegex(ValueError,'runner dtype differs'):
                tuning._TorchRunner(fake_torch,SimpleNamespace(dtype=DType('bf16'),device='cuda:0'),
                    None,None,None,'prefill',DType('fp32'),100,100)
        with self.assertRaisesRegex(ValueError,'unsupported autotune accuracy dtype'):
            tuning._budgets('torch.float16')
    def test_conv_dominated_cache_and_owned_default_state_are_budgeted(self):
        class Metadata:
            def __init__(self,shape,count=None): self.shape=shape;self.ndim=len(shape);self.count=count
            def element_size(self): return 4
            def numel(self): return self.count
        class Session:
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def workspace_size(self,*args): return 704
        runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
        runner.x=Metadata((16,3,1));runner.initial=Metadata((1,16,2998));runner.params=Metadata((3013,),3013)
        runner.cfg=SimpleNamespace(dim=1,loops=1);runner.phase='training';runner.session_class=Session
        runner.torch=SimpleNamespace(float64='float64');runner.owned_cache_bytes=0
        options=BASE|dict(window_size=1,batch_tile=0,parallel_param_grads=False)
        estimated=runner.estimate(options)
        self.assertGreaterEqual(estimated,630682*4,'convolution replay buffers escaped the estimate')
        runner.owned_cache_bytes=16*2998*4
        self.assertEqual(runner.estimate(options),estimated+runner.owned_cache_bytes)
        self.assertGreaterEqual(runner.estimate(options,dtype='float64'),2*estimated+runner.owned_cache_bytes)
    def test_actual_timed_body_uses_preallocated_cotangents_and_overrides_grad_mode(self):
        class Value:
            def detach(self): return self
            def cpu(self): return self
            def to(self,*args,**kwargs): raise AssertionError('timed body moved a cotangent')
        class Runtime:
            def __init__(self): self.enabled=False;self.calls=[];self.autograd=SimpleNamespace(grad=self.grad)
            @contextmanager
            def set_grad_enabled(self,enabled):
                old=self.enabled;self.enabled=enabled
                try: yield
                finally: self.enabled=old
            def grad(self,outputs,inputs,cotangents):
                self.calls.append((outputs,inputs,cotangents,self.enabled));return (Value(),Value(),Value())
        runtime=Runtime();runner=tuning._TorchRunner.__new__(tuning._TorchRunner)
        runner.torch=runtime;runner.phase='training';runner.cfg=None
        runner.forward=lambda *args,**kwargs:(Value(),Value())
        values=(Value(),Value(),Value());cotangents=(Value(),Value())
        result=runner._one(*values,BASE,None,cotangents,copy_result=True)
        self.assertEqual(set(result),{'outputs','cache','dx','dparams','dinitial'})
        self.assertIs(runtime.calls[0][2],cotangents);self.assertTrue(runtime.calls[0][3])
        self.assertFalse(runtime.enabled,'ambient no_grad state was not restored')
        runner.phase='prefill';runtime.calls.clear()
        result=runner._one(*values,BASE,None,None,copy_result=True)
        self.assertEqual(set(result),{'outputs','cache'});self.assertFalse(runtime.calls)


if __name__=='__main__':
    print('HOST ONLY: startup search/cache/accuracy/capacity decisions; no GPU timing or numerical validation.',flush=True)
    unittest.main()
