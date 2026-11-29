#!/usr/bin/env python3
"""CUDA integration checks for startup tuning; no dependency is installed.

Exercises the actual engine's FP64/strict gates, cache revalidation, immutable
plans, training under inference_mode, and preservation of caller values/.grad/
version/storage/RNG. Missing torch/CUDA/built extension exits 2 explicitly.
Explicit FLA policies require the installed official baseline; the strict gate
remains the default and every selected policy is recorded per case.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import traceback


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dtype',choices=('float32','bfloat16','both'),default='both')
    parser.add_argument('--max-candidates',type=int,default=40)
    parser.add_argument('--report',type=Path,default=Path(__file__).resolve().parents[1]/'results/autotune.json')
    parser.add_argument('--accuracy-policy',choices=('strict','fla_comparable','fla_distribution'),default='strict')
    args=parser.parse_args(argv)
    report={'status':'starting','gpu_executed':False,'packages_installed':[],'cases':[]}
    started=time.perf_counter()
    try:
        if importlib.util.find_spec('torch') is None:
            raise ModuleNotFoundError('PyTorch is not installed; CUDA autotune checks were not run')
        import torch
        if not torch.cuda.is_available():
            raise ModuleNotFoundError('CUDA is unavailable; GPU autotune checks were not run')
        from shared_gdn.core import Config
        from .autotune import autotune, AutotuneError, SCHEDULE_DEFAULTS
        from .module import (WeightCacheSession, cache_dtype, cache_shape, load_extension,
                             make_flat_parameters)
        load_extension()
        cfg=Config(dim=16,heads=2,key_dim=8,value_dim=8,loops=2,conv_size=4)
        device=torch.device(args.device)
        dtypes=(torch.float32,torch.bfloat16) if args.dtype=='both' else (getattr(torch,args.dtype),)
        generator=torch.Generator(device='cpu').manual_seed(7001)

        def snapshot(t):
            return (t.detach().clone(),None if t.grad is None else t.grad.clone(),t._version,t.data_ptr())
        def assert_preserved(t,saved):
            assert torch.equal(t,saved[0]),'caller tensor values changed'
            assert t._version==saved[2] and t.data_ptr()==saved[3],'caller tensor version/storage changed'
            assert (t.grad is None)==(saved[1] is None),'caller gradient presence changed'
            if t.grad is not None: assert torch.equal(t.grad,saved[1]),'caller gradient values changed'

        def run_case(dtype,phase,tokens,ambient_inference=False,explicit=False):
            x=(torch.randn((2,tokens,cfg.dim),generator=generator)*.15).to(device=device,dtype=dtype).requires_grad_()
            p=make_flat_parameters(cfg,device=device,dtype=dtype,seed=19).requires_grad_()
            initial=(torch.randn(cache_shape(cfg,2),generator=generator)*.01).to(device=device,dtype=cache_dtype(dtype)).requires_grad_()
            for value in (x,p,initial): value.grad=torch.full_like(value,.125)
            supplied=None
            if explicit:
                supplied=((torch.randn(tuple(x.shape),generator=generator)*.1).to(device=device,dtype=dtype).requires_grad_(),
                          (torch.randn(tuple(initial.shape),generator=generator)*.05).to(device=device,dtype=initial.dtype).requires_grad_())
                for value in supplied: value.grad=torch.full_like(value,.25)
            observed=(x,p,initial)+(() if supplied is None else supplied)
            saved=[snapshot(t) for t in observed]
            cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state(device).clone()
            options=dict(recurrence='wy',wy_precision='fp32',wy_chunk_size=32,window_size=128,
                         state_stride=2,batch_tile=0,matmul_precision='auto',
                         cache_weights=False,prewarm_weights=False,parallel_param_grads=True)
            with tempfile.TemporaryDirectory(prefix='gdn-autotune-test-') as directory:
                path=Path(directory)/'plans.json'
                # Internal grad mode must not inherit this inference-mode scope.
                with torch.inference_mode(ambient_inference):
                    plan=autotune(x,p,cfg,initial,phase=phase,base_options=options,
                                  max_candidates=args.max_candidates,warmup=0,repeats=1,cache_path=path,cotangents=supplied,accuracy_policy=args.accuracy_policy)
                    hit=autotune(x,p,cfg,initial,phase=phase,base_options=options,
                                 max_candidates=args.max_candidates,warmup=0,repeats=1,cache_path=path,cotangents=supplied,accuracy_policy=args.accuracy_policy)
                assert hit.report['cache_hit'] and hit.key==plan.key,'cache did not revalidate/reuse'
                assert len(hit.report['candidates'])==1 and hit.report['candidates'][0]['cached_candidate']
                assert 'samples_host_ms' not in hit.report['candidates'][0],'cache hit reran timing'
                assert plan.matches(x,p,cfg,initial,phase=phase)
                if explicit:
                    assert plan.report['cotangents']['source']=='supplied'
                    assert plan.report['cotangents']['dy']['max_abs']==float(supplied[0].abs().max())
                elif phase=='training':
                    assert plan.report['cotangents']['source']=='seeded_unit'
                assert not plan.matches(x[:1],p,cfg,initial,phase=phase),'shape change reused a plan'
                changed=plan.options;changed['wy_chunk_size']=16
                assert plan.options==hit.options,'options are mutable through an accessor'
                backend={k:v for k,v in plan.options.items() if k not in SCHEDULE_DEFAULTS}
                with torch.set_grad_enabled(phase=='training'), WeightCacheSession(p,**backend) as session:
                    y,state=plan.run(x,p,cfg,initial,session=session)
                    assert y.dtype==dtype and state.dtype==cache_dtype(dtype)
                    assert bool(torch.isfinite(y).all()) and bool(torch.isfinite(state).all())
                    if phase=='training':
                        grads=torch.autograd.grad((y,state),(x,p,initial),supplied if explicit else (torch.ones_like(y),torch.ones_like(state)))
                        assert all(bool(torch.isfinite(g).all()) for g in grads)
            for value,old in zip(observed,saved): assert_preserved(value,old)
            assert torch.equal(cpu_rng,torch.get_rng_state()),'CPU RNG was advanced'
            assert torch.equal(gpu_rng,torch.cuda.get_rng_state(device)),'CUDA RNG was advanced'
            if tokens==1: assert plan.options['recurrence']=='recurrent','single-token path selected WY'
            return {'plan':plan.report,'cache_hit':hit.report,'caller_state_preserved':True,'rng_preserved':True}

        for dtype in dtypes:
            for phase,tokens,inference,explicit in (('prefill',129,True,False),('training',129,True,False),
                                           ('decode',1,True,False),('prefill',1,False,False),('training',1,True,False),
                                           ('training',129,True,True)):
                name=f'{str(dtype)}_{phase}_{tokens}'+('_supplied_vjp' if explicit else '')
                row={'name':name,'accuracy_policy':args.accuracy_policy}
                try:
                    row.update(run_case(dtype,phase,tokens,inference,explicit));row['passed']=True
                except Exception as exc:
                    row.update(passed=False,error=str(exc),traceback=traceback.format_exc())
                    if isinstance(exc,AutotuneError): row['autotune_report']=exc.report
                report['gpu_executed']=True;report['cases'].append(row)
                print(('PASS ' if row['passed'] else 'FAIL ')+name,flush=True)
        report['status']='passed' if all(row['passed'] for row in report['cases']) else 'failed'
    except (ModuleNotFoundError,ImportError) as exc:
        report.update(status='unavailable',error=str(exc))
    except RuntimeError as exc:
        report.update(status='unavailable' if 'extension' in str(exc).lower() else 'failed',error=str(exc))
    except Exception as exc:
        report.update(status='failed',error=str(exc),traceback=traceback.format_exc())
    report['wall_seconds']=time.perf_counter()-started
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'report':str(args.report),'gpu_executed':report['gpu_executed']}))
    return 0 if report['status']=='passed' else (2 if report['status']=='unavailable' else 1)


if __name__=='__main__':
    raise SystemExit(main())
