"""Localize BF16 gradient differences without changing mathematical/accuracy gates.

Full module: raw native FP32 dW -> public BF16 leaf, official FLA, FP64 oracle.
Projection: identical independent operands; FP64 dot vs explicit rounding stages.
No installation, compilation, performance measurement or automatic tolerance change.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback

from shared_gdn.core import Config
from .accuracy_metrics import tensor_metrics, exact_tensor_metrics, parameter_gradient_slices

QUANTILES = (.5, .9, .99, .999)


def nearest_rank(size, probability):
    if type(size) is not int or size < 1 or not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError('nearest-rank quantile requires nonempty data and probability in (0,1]')
    return max(1, math.ceil(size*probability))


def quantiles(values):
    """Exact nearest-rank order statistics, including tensors > quantile's limit."""
    flat=values.reshape(-1)
    return {str(p):float(flat.kthvalue(nearest_rank(flat.numel(),p)).values.item()) for p in QUANTILES}


def budgets(dtype):
    mixed=dtype=='bfloat16'
    return {'forward':dict(atol=.02 if mixed else 5e-4,rtol=.05 if mixed else 3e-3),
            'gradient':dict(atol=.03 if mixed else 2e-3,rtol=.1 if mixed else 5e-3)}


def local_index(flat, shape):
    result=[]
    for n in reversed(shape): result.append(flat%n);flat//=n
    return result[::-1]


def error_profile(torch, actual, reference, budget, *, baseline=None, top_k=8, offset=0):
    """Strict gate plus exact distribution/coordinates; distributions never gate."""
    result=tensor_metrics(torch,actual,reference,**budget,require_cuda=False)
    if baseline is not None:
        baseline_metrics=tensor_metrics(torch,baseline,reference,**budget,require_cuda=False)
        result['official_fla_vs_oracle']=baseline_metrics
    if not result['valid'] or not actual.numel():return result
    a,r=actual.detach().double(),reference.detach().double()
    error=(a-r).abs();floor=budget['atol']+budget['rtol']*r.abs();scaled=error/floor
    result['quantile_method']='exact_nearest_rank; diagnostics only'
    result['absolute_error_quantiles']=quantiles(error)
    result['strict_scaled_error_quantiles']=quantiles(scaled)
    selection=scaled
    if baseline is not None:
        f=baseline.detach().double()
        if not baseline_metrics['valid']:return result
        fe=(f-r).abs();envelope=torch.maximum(floor,1.1*fe)
        if not bool(torch.isfinite(envelope).all()):
            result.update(valid=False,passed=False,error='overflow in diagnostic FLA envelope');return result
        ratio=error/envelope
        if not bool(torch.isfinite(ratio).all()):
            result.update(valid=False,passed=False,error='overflow in diagnostic FLA ratio');return result
        result['pointwise_fla_envelope']={'diagnostic_only':True,'factor':1.1,
            'elements_outside':int((error>envelope).sum().item()),
            'fraction_outside':float((error>envelope).double().mean().item()),
            'max_scaled_error':float(ratio.max().item()),'scaled_error_quantiles':quantiles(ratio)}
        selection=ratio
    indices=selection.reshape(-1).topk(min(top_k,actual.numel())).indices.tolist()
    rows=[]
    for i in indices:
        row={'local_flat_index':i,'parameter_flat_index':offset+i,'index':local_index(i,a.shape),
             'actual':float(a.reshape(-1)[i]),'reference':float(r.reshape(-1)[i]),
             'abs_error':float(error.reshape(-1)[i]),'strict_budget':float(floor.reshape(-1)[i]),
             'strict_scaled_error':float(scaled.reshape(-1)[i])}
        if baseline is not None:
            row.update(official_fla=float(f.reshape(-1)[i]),fla_abs_error=float(fe.reshape(-1)[i]),
                       pointwise_fla_budget=float(envelope.reshape(-1)[i]),pointwise_fla_scaled_error=float(ratio.reshape(-1)[i]))
        rows.append(row)
    result['worst_coordinates']=rows
    return result


def raw_vjp(extension, x, params, initial, dy, ds, cfg, *, window, stride, options, version, handle, batch_tile=0):
    """Call the actual binding, before _NativeGDN.backward's final dW cast.

    Inputs here always have [B,T,D]/[L,B,S]. Match the public singleton routing
    exactly, so raw versus public is a real boundary-contract check.
    """
    singleton=x.shape[0]==1 and str(x.dtype)!='torch.bfloat16'
    if singleton: x,initial,dy,ds=x.squeeze(0),initial.squeeze(1),dy.squeeze(0),ds.squeeze(1)
    config=[cfg.dim,cfg.heads,cfg.key_dim,cfg.value_dim,cfg.loops,cfg.conv_size]
    y,state,tape,checkpoints=extension.forward(x.contiguous(),params,initial.contiguous(),config,cfg.norm_epsilon,
        window,stride,True,options,version,handle,batch_tile)
    dx,dw,di=extension.backward(params,tape,checkpoints,dy.contiguous(),ds.contiguous(),config,cfg.norm_epsilon,
        window,stride,options,version,handle,batch_tile)
    if singleton: y,state,dx,di=y.unsqueeze(0),state.unsqueeze(1),dx.unsqueeze(0),di.unsqueeze(1)
    return dict(outputs=y,cache=state,dx=dx,dparams=dw,dinitial=di)


def cpu_snapshot(values):
    return {key:value.detach().cpu() for key,value in values.items()}


def public_snapshot(torch, forward, x,p,s,dy,ds, **kwargs):
    xx,pp,ss=(v.detach().clone().requires_grad_(True) for v in (x,p,s))
    y,state=forward(xx,pp,initial=ss,**kwargs)
    dx,dw,di=torch.autograd.grad((y,state),(xx,pp,ss),(dy,ds))
    return cpu_snapshot(dict(outputs=y,cache=state,dx=dx,dparams=dw,dinitial=di))


def fp64_snapshot(torch,module,cfg,x,p,s,dy,ds):
    pieces=[];dw=None
    for b in range(x.shape[0]):
        result=public_snapshot(torch,lambda a,w,**kw:module.native_forward(a,w,cfg,**kw),
            x[b:b+1].double(),p.double(),s[:,b:b+1].double(),dy[b:b+1].double(),ds[:,b:b+1].double(),
            chunk_size=64,window_size=64,state_stride=1,batch_tile=1,recurrence='recurrent',
            matmul_precision='fp32',parallel_param_grads=False,parallel_shell=False,
            cache_weights=False,prewarm_weights=False,overlap=False)
        partial=result.pop('dparams');dw=partial if dw is None else dw+partial;pieces.append(result)
    result={key:torch.cat([piece[key] for piece in pieces],dim=1 if key in ('cache','dinitial') else 0) for key in pieces[0]}
    result['dparams']=dw
    return result


def full_case(torch,module,fla_loop,args,cfg,batch,seed,window,variant):
    from .benchmark import VARIANTS
    from .module import _BACKEND_DEFAULTS,_backend_options,_parameter_version
    generator=torch.Generator(device=args.device).manual_seed(seed)
    dtype=getattr(torch,args.dtype);sdtype=torch.float32
    x=torch.randn((batch,args.length,cfg.dim),device=args.device,dtype=dtype,generator=generator)*.3
    p=module.make_flat_parameters(cfg,device=args.device,dtype=dtype,seed=seed)
    s=torch.zeros(module.cache_shape(cfg,batch),device=args.device,dtype=sdtype)
    dy=torch.randn(x.shape,device=args.device,dtype=dtype,generator=generator)*.1
    ds=torch.randn(s.shape,device=args.device,dtype=sdtype,generator=generator)*.05
    opts=_backend_options(dict(_BACKEND_DEFAULTS,**VARIANTS[variant]))
    opts.update(overlap=False,cache_weights=False,prewarm_weights=False,matmul_precision='auto')
    with module.WeightCacheSession(p,**opts) as session:
        raw=raw_vjp(module.load_extension(),x,p,s,dy,ds,cfg,window=window,stride=args.state_stride,
                    options=opts,version=_parameter_version(p),handle=session._native_handle(p,opts),batch_tile=args.batch_tile)
        raw=cpu_snapshot(raw)
    native=public_snapshot(torch,lambda a,w,**kw:module.native_forward(a,w,cfg,**kw),x,p,s,dy,ds,
        window_size=window,state_stride=args.state_stride,batch_tile=args.batch_tile,**opts)
    fla=public_snapshot(torch,lambda a,w,**kw:fla_loop(a,w,cfg,**kw),x,p,s,dy,ds,mode='chunk',chunk_size=args.fla_chunk_size)
    oracle=fp64_snapshot(torch,module,cfg,x,p,s,dy,ds)
    budget=budgets(args.dtype)
    contract={key:exact_tensor_metrics(torch,raw[key].to(native[key].dtype),native[key],require_cuda=False,label=key)
              for key in native}
    expected_raw_dtype='torch.float32'
    contract['raw_dweight_dtype']={'passed':str(raw['dparams'].dtype)==expected_raw_dtype,
                                 'actual':str(raw['dparams'].dtype),'expected':expected_raw_dtype}
    contract['leaf_dweight_dtype']={'passed':native['dparams'].dtype==p.dtype,
        'actual':str(native['dparams'].dtype),'expected':str(p.dtype)}
    result={'configuration':asdict(cfg),'batch_size':batch,'length':args.length,'window_size':window,
        'state_stride':args.state_stride,'seed':seed,'variant':variant,'native_options':opts,
        'boundary_contract':contract,'native_vs_fp64':{},'raw_dweight_vs_fp64':{},'parameter_groups':{},
        'interpretation':'Full-model FP64 oracle is native recurrent arithmetic over the same stored values, not an independent kernel oracle. Raw FP32 dW already contains all upstream BF16 effects. Final-cast delta isolates only the last leaf conversion.'}
    for key,value in native.items():
        result['native_vs_fp64'][key]=error_profile(torch,value,oracle[key],budget['gradient' if key.startswith('d') else 'forward'],baseline=fla[key],top_k=args.top_k)
    result['raw_dweight_vs_fp64']=error_profile(torch,raw['dparams'],oracle['dparams'],budget['gradient'],baseline=fla['dparams'],top_k=args.top_k)
    result['final_cast_delta']=error_profile(torch,native['dparams'].float(),raw['dparams'],budget['gradient'],top_k=args.top_k)
    from .fla_reference import parameter_shapes
    shapes=parameter_shapes(cfg)
    for name,start,end in parameter_gradient_slices(cfg):
        result['parameter_groups'][name]={
            'raw_fp32':error_profile(torch,raw['dparams'][start:end].reshape(shapes[name]),oracle['dparams'][start:end].reshape(shapes[name]),budget['gradient'],baseline=fla['dparams'][start:end].reshape(shapes[name]),top_k=args.top_k,offset=start),
            'returned_leaf':error_profile(torch,native['dparams'][start:end].reshape(shapes[name]),oracle['dparams'][start:end].reshape(shapes[name]),budget['gradient'],baseline=fla['dparams'][start:end].reshape(shapes[name]),top_k=args.top_k,offset=start)}
    result['boundary_contract_passed']=all(v['passed'] for v in contract.values())
    result['strict_native_passed']=all(v['passed'] for v in result['native_vs_fp64'].values())
    result['strict_fla_passed']=all(v.get('official_fla_vs_oracle',{}).get('passed',False) for v in result['native_vs_fp64'].values())
    result['status']=('diagnostic_boundary_contract_failed' if not result['boundary_contract_passed'] else
                      'diagnostic_accuracy_failed' if not result['strict_native_passed'] else
                      'diagnostic_baseline_accuracy_failed' if not result['strict_fla_passed'] else 'passed')
    return result


def projection_case(torch,args,batch,seed,window):
    """Independent same-operand probe, never claimed to be a full-model trace."""
    from .fla_schedule_precision import configure_precision,dweight_product
    generator=torch.Generator(device=args.device).manual_seed(seed+1009)
    width=args.heads*args.value_dim
    x=torch.randn((batch,args.length,args.dim),device=args.device,dtype=torch.bfloat16,generator=generator)
    go=torch.randn((batch,args.length,width),device=args.device,dtype=torch.bfloat16,generator=generator)
    backend=configure_precision(torch,args.device)['projection_dweight']
    oracle=go.reshape(-1,width).double().T @ x.reshape(-1,args.dim).double()
    fp32=dweight_product(torch,go,x,backend)
    window_fp32=torch.zeros_like(fp32);window_bf16=torch.zeros_like(fp32,dtype=torch.bfloat16)
    partial_bf16_fp32=torch.zeros_like(fp32)
    for start in range(0,args.length,window):
        partial=dweight_product(torch,go[:,start:start+window].contiguous(),x[:,start:start+window].contiguous(),backend)
        window_fp32.add_(partial);rounded=partial.to(torch.bfloat16)
        partial_bf16_fp32.add_(rounded.float());window_bf16.add_(rounded)
    values={'full_fp32':fp32,'window_fp32':window_fp32,'full_final_bf16':fp32.to(torch.bfloat16),
            'window_final_bf16':window_fp32.to(torch.bfloat16),'bf16_partial_fp32_sum':partial_bf16_fp32,
            'bf16_partial_bf16_sum':window_bf16,'ordinary_bf16_dot':go.reshape(-1,width).T @ x.reshape(-1,args.dim)}
    metrics={name:error_profile(torch,value,oracle,budgets('bfloat16')['gradient'],top_k=args.top_k) for name,value in values.items()}
    return {'scope':'projection','batch_size':batch,'length':args.length,'window_size':window,'seed':seed,
            'backend':backend,'operands_dtype':'bfloat16','oracle':'independent torch FP64 matrix product of exactly the same operands',
            'checks':metrics,'status':'passed' if all(metrics[n]['passed'] for n in ('full_fp32','window_fp32')) else 'diagnostic_accuracy_failed',
            'rounding_variants_are_diagnostics':True,
            'interpretation':'Synthetic projection operands, not captured GDN intermediates. Rounding variants demonstrate mechanisms, not attribution of the full-model discrepancy.'}


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=Path('reports/gradient_diagnostics.json'))
    p.add_argument('--scopes',nargs='+',choices=('full','projection'),default=['full','projection'])
    p.add_argument('--dtype',choices=('bfloat16','float32'),default='bfloat16',
                   help='full-module storage dtype; independent projection probes always use BF16 operands')
    p.add_argument('--length',type=int,default=8192);p.add_argument('--windows',type=int,nargs='+',default=[2048])
    p.add_argument('--loops',type=int,nargs='+',default=[1,4,16]);p.add_argument('--batch-sizes',type=int,nargs='+',default=[1])
    p.add_argument('--seeds',type=int,nargs='+',default=[2027,2029]);p.add_argument('--max-cases',type=int,default=32)
    p.add_argument('--dim',type=int,default=128);p.add_argument('--heads',type=int,default=2)
    p.add_argument('--key-dim',type=int,default=64);p.add_argument('--value-dim',type=int,default=96)
    p.add_argument('--conv-size',type=int,default=4);p.add_argument('--state-stride',type=int,default=1)
    p.add_argument('--batch-tile',type=int,default=0);p.add_argument('--fla-chunk-size',type=int,choices=(16,32,64),default=64)
    p.add_argument('--variants',nargs='+',default=['native_window_wy_core_reference','native_window_wy_grad_bf16'])
    p.add_argument('--top-k',type=int,default=8);p.add_argument('--device',default='cuda:0')
    args=p.parse_args(argv)
    from .benchmark import VARIANTS,AUTOTUNED_ABLATIONS
    if any(v not in VARIANTS or v in AUTOTUNED_ABLATIONS or v=='native_batch_serial' for v in args.variants):
        p.error('variants must be fixed native configurations, not autotuned or Python serial batch')
    if min(args.length,args.dim,args.heads,args.key_dim,args.value_dim,args.conv_size,args.state_stride,args.top_k,args.max_cases,*args.windows,*args.loops,*args.batch_sizes)<1 or args.batch_tile<0:
        p.error('sizes/counts must be positive, batch-tile nonnegative')
    for name in ('scopes','windows','loops','batch_sizes','seeds','variants'):
        if len(getattr(args,name))!=len(set(getattr(args,name))):p.error('duplicate '+name)
    full=len(args.seeds)*len(args.batch_sizes)*len(args.windows)*len(args.loops)*len(args.variants) if 'full' in args.scopes else 0
    projections=len(args.seeds)*len(args.batch_sizes)*len(args.windows) if 'projection' in args.scopes else 0
    if full+projections>args.max_cases:p.error('requested grid exceeds max-cases; select a smaller explicit grid or raise max-cases')
    return args


def main(argv=None):
    args=parse_args(argv)
    report={'status':'starting','gpu_executed':False,'packages_installed':[],
            'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'cases':[],
            'contract':'strict tolerances unchanged; diagnostic quantiles and FLA envelopes are not pass gates; no performance qualification'}
    def save():
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        full_requested='full' in args.scopes
        required=('torch','fla','shared_gdn_cuda._C') if full_requested else ('torch',)
        missing=[n for n in required if importlib.util.find_spec(n) is None]
        if missing:
            report.update(status='unavailable',missing=missing);save();return 2
        import torch
        if not torch.cuda.is_available():report.update(status='unavailable',reason='CUDA unavailable');save();return 2
        module=fla_loop=None
        if full_requested:
            from . import module
            from .fla_reference import fla_loop,fla_metadata
            module.load_extension()
        torch.cuda.set_device(args.device);torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
        report['runtime']={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
                           'full_model_dependencies_used':full_requested,
                           'projection_operands_dtype':'bfloat16' if 'projection' in args.scopes else None}
        if full_requested:
            report['runtime'].update(fla=fla_metadata(dtype=args.dtype),binding_api=module.load_extension().binding_api_version())
        for seed in args.seeds:
            for batch in args.batch_sizes:
                for window in args.windows:
                    tasks=[]
                    if 'projection' in args.scopes:tasks.append(('projection',None,None))
                    if 'full' in args.scopes:tasks.extend(('full',loop,variant) for loop in args.loops for variant in args.variants)
                    for scope,loop,variant in tasks:
                        row={'scope':scope,'seed':seed,'batch_size':batch,'window_size':window,'loops':loop,'variant':variant}
                        try:
                            report['gpu_executed']=True
                            if scope=='projection':result=projection_case(torch,args,batch,seed,window)
                            else:
                                cfg=Config(args.dim,args.heads,args.key_dim,args.value_dim,loop,args.conv_size)
                                result=full_case(torch,module,fla_loop,args,cfg,batch,seed,window,variant)
                            row.update(result)
                        except Exception as error:
                            row.update(status='failed',error=str(error),traceback=traceback.format_exc())
                        report['cases'].append(row);save();print(json.dumps({k:row[k] for k in ('scope','seed','batch_size','window_size','loops','variant','status') if k in row}),flush=True)
                        gc.collect()
                        if row['status']=='failed':
                            report.update(status='failed',reason='Stopped after execution failure; remaining grid was not run.');save();return 1
        report['status']='passed' if all(r['status']=='passed' for r in report['cases']) else 'diagnostic_accuracy_failed'
        save();return 0 if report['status']=='passed' else 1
    except Exception as error:
        report.update(status='failed',error=str(error),traceback=traceback.format_exc());save();return 1


if __name__=='__main__':raise SystemExit(main())
