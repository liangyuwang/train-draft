"""Real-GPU batch module regression against independent samples and official FLA.

No dependencies are installed. Missing local packages/extension/GPU => exit 2;
failed native accuracy or execution => exit 1. Finite FLA agreement differences
are separately reported unless --accuracy-gate both is requested.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

from .accuracy_metrics import classify_accuracy, tensor_metrics


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=Path('reports/batch_accuracy.json'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--seed',type=int,default=4187)
    parser.add_argument('--long-length',type=int,default=32768)
    parser.add_argument('--backward-length',type=int,default=2049)
    parser.add_argument('--accuracy-gate',choices=('fp64','both'),default='fp64')
    args=parser.parse_args(argv)
    if min(args.long_length,args.backward_length)<0: parser.error('lengths must be nonnegative; 0 explicitly skips that case')
    report={'status':'starting','gpu_attempted':False,'gpu_executed':False,'cases':[],
            'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'contract':'dense [B,T,D], cache [L,B,S]; sum shared dW across samples/loops, never average',
            'oracle':'independent legacy per-sample native FP64, same FP32 values promoted; official FLA runs with actual B axis',
            'tolerances':{'native_serial_forward':{'atol':2e-5,'rtol':2e-4},
                          'native_serial_gradient':{'atol':2e-4,'rtol':2e-3},
                          'fp64_and_fla_forward':{'atol':5e-4,'rtol':3e-3},
                          'fp64_and_fla_gradient':{'atol':2e-3,'rtol':5e-3}},
            'packages_installed':[]}
    def save():
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        missing=[m for m in ('torch','fla') if importlib.util.find_spec(m) is None]
        if missing: raise ImportError('Missing installed dependencies: '+', '.join(missing)+'. Nothing installed.')
        import torch
        from shared_gdn.core import Config
        from .module import WeightCacheSession, SharedGDN, native_forward, cache_shape, make_flat_parameters, load_extension
        from .fla_reference import fla_loop, fla_metadata
        if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU unavailable; no CPU fallback')
        device=torch.device(args.device)
        if device.type!='cuda': raise ValueError('--device must be CUDA')
        torch.cuda.set_device(device); torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        load_extension()
        report['environment']={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
                               'capability':list(torch.cuda.get_device_capability()),'fla':fla_metadata()}
    except Exception as exc:
        report.update(status='unavailable',reason=str(exc));save();print('UNAVAILABLE: '+str(exc),file=sys.stderr);return 2
    cfg=Config(dim=32,heads=2,key_dim=16,value_dim=24,loops=3,conv_size=4)
    gen=torch.Generator(device=device).manual_seed(args.seed)
    def fixture(cc,b,n):
        p=make_flat_parameters(cc,device=device,dtype=torch.float32,seed=args.seed)
        x=torch.randn((b,n,cc.dim),device=device,dtype=torch.float32,generator=gen)*.3
        s=torch.randn(cache_shape(cc,b),device=device,dtype=torch.float32,generator=gen)*.02
        dy=torch.randn(x.shape,device=device,dtype=torch.float32,generator=gen)*.03
        ds=torch.randn(s.shape,device=device,dtype=torch.float32,generator=gen)*.01
        return x,p,s,dy,ds
    def evaluate(kind,data,cc,*,policy='wy',tile=0,window=32,stride=2,train=True,split=None,decode_prefix=None,loss='both'):
        x,p,s,dy,ds=data
        dtype=torch.float64 if kind=='oracle' else torch.float32
        xx,pp,ss=(v.detach().to(dtype).clone().requires_grad_(train) for v in (x,p,s))
        opts=dict(recurrence=policy if kind=='batch' else 'recurrent',wy_chunk_size=16,
                  gemm='cublas',allow_tf32=False,overlap=kind=='batch',cache_weights=False,prewarm_weights=False)
        with (nullcontext(None) if kind=='fla' else WeightCacheSession(pp,**opts)) as scope:
            def call(tokens,state,decode=False):
                if kind=='fla': return fla_loop(tokens,pp,cc,initial=state,mode='decode' if decode else 'chunk')
                if kind in ('serial','oracle') and tokens.shape[0]:
                    out,states=[],[]
                    for sample in range(tokens.shape[0]):
                        y,c=native_forward(tokens[sample].contiguous(),pp,cc,initial=state[:,sample].contiguous(),
                                           window_size=1 if decode else window,state_stride=stride,session=scope)
                        out.append(y);states.append(c)
                    return torch.stack(out),torch.stack(states,dim=1)
                return native_forward(tokens,pp,cc,initial=state,batch_tile=tile,
                                      window_size=1 if decode else window,state_stride=stride,session=scope)
            with torch.set_grad_enabled(train):
                if decode_prefix is not None:
                    y,state=call(xx[:,:decode_prefix].contiguous(),ss);rows=[y]
                    before=scope.stats() if scope else None
                    for token in xx[:,decode_prefix:].split(1,dim=1):
                        y,state=call(token.contiguous(),state,True);rows.append(y)
                    y=torch.cat(rows,dim=1)
                    if scope: assert scope.stats()['wy_forward_calls']==before['wy_forward_calls'],'decode invoked WY'
                elif split is not None and kind=='batch':
                    y0,carry=call(xx[:,:split].contiguous(),ss)
                    y1,state=call(xx[:,split:].contiguous(),carry)
                    y=torch.cat((y0,y1),dim=1)
                else: y,state=call(xx,ss)
                result={'outputs':y.detach(),'cache':state.detach()}
                if train:
                    if loss=='terminal': gradients=torch.autograd.grad(state,(xx,pp,ss),ds.to(dtype))
                    elif loss=='output': gradients=torch.autograd.grad(y,(xx,pp,ss),dy.to(dtype))
                    else: gradients=torch.autograd.grad((y,state),(xx,pp,ss),(dy.to(dtype),ds.to(dtype)))
                    result.update(zip(('dx','dweight','dinitial'),(g.detach() for g in gradients)))
            stats=scope.stats() if scope else None
            torch.cuda.synchronize()
        return result,stats
    def metric(a,b,key,serial=False):
        grad=key in ('dx','dweight','dinitial')
        atol,rtol=((2e-4,2e-3) if grad else (2e-5,2e-4)) if serial else ((2e-3,5e-3) if grad else (5e-4,3e-3))
        return tensor_metrics(torch,a,b,atol,rtol,label=key)
    def run(name,b,n,*,cc=cfg,policy='wy',tile=0,window=32,stride=2,train=True,split=None,decode_prefix=None,loss='both'):
        row={'name':name,'batch':b,'length':n,'configuration':asdict(cc),'recurrence':policy,
             'batch_tile':tile,'window_size':window,'state_stride':stride,'training':train,'loss':loss}
        start=time.perf_counter();report['gpu_attempted']=True
        try:
            data=list(fixture(cc,b,n))
            if loss=='terminal': data[3].zero_()
            if loss=='output': data[4].zero_()
            results={}
            for kind in ('oracle','serial','batch','fla'):
                results[kind],stats=evaluate(kind,data,cc,policy=policy,tile=tile,window=window,stride=stride,
                                              train=train,split=split,decode_prefix=decode_prefix,loss=loss)
                if stats is not None: row[kind+'_stats']=stats
            report['gpu_executed']=True
            vs64={k:metric(a,results['oracle'][k],k) for k,a in results['batch'].items()}
            vsserial={k:metric(a,results['serial'][k],k,True) for k,a in results['batch'].items()}
            vsfla={k:metric(a,results['fla'][k],k) for k,a in results['batch'].items()}
            fla64={k:metric(a,results['oracle'][k],k) for k,a in results['fla'].items()}
            row.update(classify_accuracy(vs64,vsfla,gate=args.accuracy_gate),vs_fp64=vs64,vs_serial=vsserial,
                       vs_official_fla=vsfla,fla_vs_fp64=fla64)
            row['serial_equivalence_passed']=all(m['valid'] and m['passed'] for m in vsserial.values())
            row['passed']=row['passed'] and row['serial_equivalence_passed']
            if b>1 and n>0 and tile!=1:
                assert row['batch_stats']['batched_forward_calls']>0,'no batched backend forward executed'
                if train: assert row['batch_stats']['batched_backward_calls']>0,'no batched backend backward executed'
        except Exception as exc: row.update(passed=False,error=str(exc),traceback=traceback.format_exc())
        row['seconds']=time.perf_counter()-start;report['cases'].append(row);save()
        print(('PASS ' if row['passed'] else 'FAIL ')+name,flush=True)
    for policy in ('recurrent','wy'):
        for b in (1,2,5,16): run('%s_batch_%d'%(policy,b),b,67,policy=policy,tile=3)
    run('tile_all',5,67,tile=0)
    run('tile_single',5,67,tile=1)
    run('auto_wy_window_recurrent_tail',5,545,policy='auto',tile=3,window=512,stride=3)
    run('empty_batch',0,17)
    run('empty_sequence',3,0)
    run('one_token_batched_vjp',16,1,tile=0)
    run('cross_call_cache_vjp',3,97,split=43,tile=2)
    run('terminal_cache_only_loss',3,67,loss='terminal',tile=2)
    run('output_only_loss',3,67,loss='output',tile=2)
    run('prefill_decode_continuation',16,79,tile=5,train=False,decode_prefix=71)
    def independence():
        row={'name':'batch_permutation_and_isolation'};report['gpu_attempted']=True
        try:
            data=fixture(cfg,5,37)
            original,_=evaluate('batch',data,cfg,train=False,tile=3)
            order=torch.tensor([4,1,3,0,2],device=device)
            shuffled=(data[0][order].contiguous(),data[1],data[2][:,order].contiguous(),data[3][order],data[4][:,order])
            actual,_=evaluate('batch',shuffled,cfg,train=False,tile=2)
            metrics={'outputs':metric(actual['outputs'],original['outputs'][order],'outputs',True),
                     'cache':metric(actual['cache'],original['cache'][:,order],'cache',True)}
            changed=list(data);changed[0]=data[0].clone();changed[2]=data[2].clone()
            changed[0][2].add_(.25);changed[2][:,2].add_(.1)
            altered,_=evaluate('batch',changed,cfg,train=False,tile=3)
            keep=torch.tensor([0,1,3,4],device=device)
            independent=torch.equal(original['outputs'][keep],altered['outputs'][keep]) and torch.equal(original['cache'][:,keep],altered['cache'][:,keep])
            row.update(passed=independent and all(m['passed'] for m in metrics.values()),unchanged_other_samples_exact=independent,metrics=metrics)
        except Exception as exc: row.update(passed=False,error=str(exc),traceback=traceback.format_exc())
        report['cases'].append(row);save();print(('PASS ' if row['passed'] else 'FAIL ')+row['name'],flush=True)
    independence()
    def module_api():
        row={'name':'shared_module_api_and_fla_batch_adapter'}
        try:
            data=fixture(cfg,16,29)
            model=SharedGDN(cfg,device=device,dtype=torch.float32,seed=args.seed,
                            batch_tile=5,window_size=32,recurrence='recurrent',
                            overlap=False,cache_weights=False,prewarm_weights=False)
            with torch.no_grad(): model.weight.copy_(data[1])
            with model.weight_cache() as scope, torch.no_grad():
                actual,state=model(data[0][:,:23].contiguous(),data[2])
                rows=[actual]
                for token in data[0][:,23:].split(1,dim=1):
                    value,state=model.decode(token,cache=state);rows.append(value)
                actual=torch.cat(rows,dim=1)
                legacy,legacy_state=model(data[0][0],data[2][:,0].contiguous())
                explicit,explicit_state=model(data[0][:1],data[2][:,:1].contiguous())
                singleton_exact=torch.equal(explicit[0],legacy) and torch.equal(explicit_state[:,0],legacy_state)
                try: model.decode(data[0][:,0],cache=data[2])
                except ValueError: rejected_ambiguous_decode=True
                else: rejected_ambiguous_decode=False
                row['session_stats']=scope.stats()
                expected,expected_state=fla_loop(data[0],data[1],cfg,initial=data[2])
                peer_rows,peer_states=[],[]
                for sample in range(16):
                    v,c=fla_loop(data[0][sample],data[1],cfg,initial=data[2][:,sample].contiguous())
                    peer_rows.append(v);peer_states.append(c)
                # Separately validate the new FLA batch adapter itself against
                # its original per-sample shell, using identical weights/cache.
                adapter={'outputs':metric(expected,torch.stack(peer_rows),'outputs'),
                         'cache':metric(expected_state,torch.stack(peer_states,dim=1),'cache')}
            native,_=evaluate('serial',data,cfg,train=False,window=32)
            checks={'outputs':metric(actual,native['outputs'],'outputs',True),
                    'cache':metric(state,native['cache'],'cache',True)}
            row.update(passed=singleton_exact and rejected_ambiguous_decode and
                       all(m['valid'] and m['passed'] for m in list(checks.values())+list(adapter.values())),
                       singleton_legacy_exact=singleton_exact,rejected_ambiguous_decode=rejected_ambiguous_decode,
                       vs_serial=checks,fla_batch_vs_serial=adapter)
        except Exception as exc: row.update(passed=False,error=str(exc),traceback=traceback.format_exc())
        report['cases'].append(row);save();print(('PASS ' if row['passed'] else 'FAIL ')+row['name'],flush=True)
    module_api()
    long_cfg=Config(dim=16,heads=1,key_dim=16,value_dim=16,loops=2,conv_size=4)
    if args.long_length: run('long_batched_prefill',2,args.long_length,cc=long_cfg,train=False,window=2048,tile=0)
    else: report.setdefault('explicitly_disabled',[]).append('long_prefill')
    if args.backward_length: run('long_batched_full_vjp',3,args.backward_length,cc=long_cfg,window=512,tile=2,stride=3)
    else: report.setdefault('explicitly_disabled',[]).append('long_backward')
    report['cases_run']=len(report['cases']);report['cases_failed']=sum(not r['passed'] for r in report['cases'])
    report['status']='failed' if report['cases_failed'] else ('passed_with_fla_mismatch' if any(r.get('fla_agreement_passed') is False for r in report['cases']) else 'passed')
    save();return 1 if report['cases_failed'] else 0


if __name__=='__main__': raise SystemExit(main())
