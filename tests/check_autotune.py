#!/usr/bin/env python3
"""Execute the real startup-search policy with deterministic host measurements.

No torch/GPU performance is simulated: fake measurements exercise acceptance,
coordinate coupling, frozen-plan/cache contracts and failure accounting only.
"""
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared_gdn_cuda.torch import autotune as tuning

BASE = dict(chunk_size=64, window_size=2048, state_stride=1, batch_tile=0,
            recurrence='auto', wy_precision='fp32', wy_chunk_size=32, wy_value_tile=0,
            wy_tensor_warps=1, parallel_param_grads=True, param_grad_rows=256,
            gemm='cublas',matmul_precision='fp32',cache_weights=True,allow_tf32=False)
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
            row.update(host_ms_median=self.score(options),event_ms_median=self.score(options)*.9)
        return row


def search(runner=None, *, base=None, spec=None, key=None, path=None, cap=1000, count=24, tc=True):
    return tuning._search(runner or Runner(),BASE if base is None else base,SPEC if spec is None else spec,
        {'unique':object.__repr__(runner)} if key is None else key,budget_bytes=cap,max_candidates=count,
        warmup=1,repeats=3,cache_path=path,allow_tensor_core=tc)


class SearchContracts(unittest.TestCase):
    def setUp(self): tuning._MEMORY_CACHE.clear()
    def test_joint_chunk_tensor_core_does_not_get_stuck_at_losing_c32(self):
        def score(o):
            if o['wy_precision']=='bf16x6': return 20. if o['wy_chunk_size']==64 and o['wy_tensor_warps']==4 else 140.
            return 100.
        runner=Runner(score=score)
        plan=search(runner)
        self.assertEqual((plan.options['wy_precision'],plan.options['wy_chunk_size'],plan.options['wy_tensor_warps']),('bf16x6',64,4))
        self.assertTrue(any(o['wy_precision']=='bf16x6' and o['wy_chunk_size']==32 for o,*_ in runner.calls))
        self.assertTrue(any(o['batch_tile']==8 for o,*_ in runner.calls[:5]))
        self.assertLessEqual(len(plan.report['candidates']),24)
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
        key={'case':3};digest=tuning._digest(key)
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


class RuntimeContracts(unittest.TestCase):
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
