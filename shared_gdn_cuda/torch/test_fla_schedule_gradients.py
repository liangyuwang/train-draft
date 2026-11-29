"""Isolate multiwindow BF16 gradient errors without increasing any tolerances.

Projection: same BF16 operands, FP64 dot oracle, former BF16 rounding diagnostic.
Core: actual official FLA BF16 full versus state-connected window calls, all VJPs.
Module: same corrected full-shell reference versus three schedules/checkpoints.
Requires existing torch/FLA/CUDA; never installs or builds packages/extensions.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from shared_gdn.core import Config
from .accuracy_metrics import tensor_metrics, exact_tensor_metrics
from .benchmark_fla_schedule import BUDGETS, accuracy_preflight, snapshot
from .fla_reference import _dependencies, _operator_call
from .fla_schedule import SCHEDULES, CHECKPOINT_MODES
from .fla_schedule_precision import configure_precision, precision_metadata, dweight_product, linear_fp32_dweight
from .fla_schedule_experiment import (configure_runtime, make_workload, runtime_metadata,
                                     source_identity, write_report, reference_forward)


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=Path('reports/fla_schedule_gradients.json'))
    parser.add_argument('--scopes',choices=('projection','core','full'),nargs='+',default=['projection','core','full'])
    parser.add_argument('--length',type=int,default=8192)
    parser.add_argument('--window-size',type=int,default=2048)
    parser.add_argument('--loops',type=int,nargs='+',default=[1,4,16])
    parser.add_argument('--batch-sizes',type=int,nargs='+',default=[1])
    parser.add_argument('--dim',type=int,default=128)
    parser.add_argument('--heads',type=int,default=2)
    parser.add_argument('--key-dim',type=int,default=64)
    parser.add_argument('--value-dim',type=int,default=96)
    parser.add_argument('--conv-size',type=int,default=4)
    parser.add_argument('--chunk-size',type=int,choices=(16,32,64),default=64)
    parser.add_argument('--seed',type=int,default=2027)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    if min(args.length,args.window_size,args.dim,args.heads,args.key_dim,args.value_dim,
           args.conv_size,*args.loops,*args.batch_sizes)<1:
        parser.error('dimensions, loops, batch and windows must be positive')
    if args.window_size%args.chunk_size:
        parser.error('window-size must align to chunk-size (final tail may be partial)')
    if len(args.scopes)!=len(set(args.scopes)) or len(args.loops)!=len(set(args.loops)) or len(args.batch_sizes)!=len(set(args.batch_sizes)):
        parser.error('duplicate scopes/loops/batch-sizes are not allowed')
    return args


def normal(torch,shape,seed,device,dtype,scale=1.):
    generator=torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randn(shape,dtype=torch.float32,generator=generator)*scale).to(device=device,dtype=dtype)


def metric(torch,actual,reference,name,*,gradient=True):
    return tensor_metrics(torch,actual,reference,**BUDGETS['gradient' if gradient else 'forward'],label=name)


def projection_case(torch,args,batch):
    shape=(batch,args.length,args.dim)
    out_dim=args.heads*args.value_dim
    x=normal(torch,shape,args.seed+101,args.device,torch.bfloat16)
    go=normal(torch,(batch,args.length,out_dim),args.seed+103,args.device,torch.bfloat16)
    witness=args.length>args.window_size and args.window_size>=2
    if witness:
        # Exact BF16 factors whose first-window dW=256.75 rounds to256 in BF16.
        # Full dot and FP32 partial sum are0.75. This probes the lost low bits,
        # independent of full-model conditioning or tolerance-tail speculation.
        x[:,:,0]=0; go[:,:,0]=1
        x[0,0,0]=256; x[0,1,0]=.75; x[0,args.window_size,0]=-256
    backend=precision_metadata(torch,args.device)['projection_dweight']
    with torch.no_grad():
        oracle=go.reshape(-1,out_dim).double().transpose(0,1) @ x.reshape(-1,args.dim).double()
        full=dweight_product(torch,go,x,backend)
        corrected=torch.zeros_like(full)
        old_accumulator=torch.zeros_like(full,dtype=torch.bfloat16)
        rounded_partials_fp32=torch.zeros_like(full)
        for start in range(0,args.length,args.window_size):
            inputs=x[:,start:start+args.window_size].contiguous()
            cotangent=go[:,start:start+args.window_size].contiguous()
            partial=dweight_product(torch,cotangent,inputs,backend)
            corrected.add_(partial)
            rounded=partial.to(torch.bfloat16)
            rounded_partials_fp32.add_(rounded.float())
            old_accumulator.add_(rounded)
        fixed={
            'full_fp32_vs_fp64':metric(torch,full,oracle,'full_projection_dW'),
            'window_fp32_vs_fp64':metric(torch,corrected,oracle,'window_projection_dW'),
            'window_fp32_vs_full_fp32':metric(torch,corrected,full,'window_vs_full_projection_dW')}
        legacy={
            'bf16_partials_bf16_accumulation':metric(torch,old_accumulator,oracle,'legacy_bf16_dW'),
            'bf16_partials_fp32_accumulation':metric(torch,rounded_partials_fp32,oracle,'late_fp32_cast_dW')}
        witness_values=None if not witness else {
            'index':[0,0],'fp64_expected':float(oracle[0,0]),'full_fp32':float(full[0,0]),
            'window_fp32':float(corrected[0,0]),'legacy_bf16':float(old_accumulator[0,0]),
            'rounded_partials_then_fp32':float(rounded_partials_fp32[0,0])}
    # Exercise the real custom Function and PyTorch's shared-leaf accumulation,
    # not only its matrix-product helper. Both calls reuse this one BF16 storage
    # buffer and one FP32 master leaf; autograd.grad never accumulates leaf .grad.
    inputs=x.detach().requires_grad_(True)
    storage=normal(torch,(out_dim,args.dim),args.seed+107,args.device,torch.bfloat16,.05)
    master=storage.float().requires_grad_(True)
    with torch.enable_grad():
        output=linear_fp32_dweight(inputs,master,storage,backend)
        dx_full,dw_full=torch.autograd.grad(output,(inputs,master),go)
        output_full=output.detach()
        del output
        parts=[linear_fp32_dweight(inputs[:,start:start+args.window_size].contiguous(),
                                  master,storage,backend)
               for start in range(0,args.length,args.window_size)]
        output=torch.cat(parts,dim=1)
        dx_windows,dw_windows=torch.autograd.grad(output,(inputs,master),go)
        output_windows=output.detach()
        del output,parts
    with torch.no_grad():
        ordinary=torch.nn.functional.linear(inputs,storage)
    integration={
        'full_forward_exact_ordinary_linear':exact_tensor_metrics(torch,output_full,ordinary,label='linear_forward'),
        'window_forward_vs_full':metric(torch,output_windows,output_full,'linear_window_forward',gradient=False),
        'autograd_full_dweight_vs_fp64':metric(torch,dw_full,oracle,'autograd_full_dW'),
        'autograd_window_dweight_vs_fp64':metric(torch,dw_windows,oracle,'autograd_window_dW'),
        'autograd_window_vs_full_dweight':metric(torch,dw_windows,dw_full,'autograd_window_vs_full_dW'),
        'autograd_window_vs_full_dinput':metric(torch,dx_windows,dx_full,'autograd_window_vs_full_dX'),
        'gradient_dtype_contract':{'passed':dw_full.dtype==dw_windows.dtype==torch.float32 and
                                           dx_full.dtype==dx_windows.dtype==torch.bfloat16,
                                  'full_dweight':str(dw_full.dtype),'window_dweight':str(dw_windows.dtype),
                                  'full_dinput':str(dx_full.dtype),'window_dinput':str(dx_windows.dtype)}}
    return {'scope':'projection','batch_size':batch,'length':args.length,'window_size':args.window_size,
            'backend':backend,'passed':all(m['passed'] for m in list(fixed.values())+list(integration.values())),
            'fixed_checks':fixed,'autograd_integration_checks':integration,
            'legacy_diagnostics':legacy,'legacy_is_gate':False,
            'controlled_cancellation_witness':witness_values,
            'note':'Old paths are rounding diagnostics computed from the same partials, not alternate performance baselines.'}


def core_case(torch,args,batch):
    cfg=Config(dim=args.dim,heads=args.heads,key_dim=args.key_dim,value_dim=args.value_dim,
               loops=1,conv_size=args.conv_size)
    qshape=(batch,args.length,cfg.heads,cfg.key_dim)
    vshape=(batch,args.length,cfg.heads,cfg.value_dim)
    sshape=(batch,cfg.heads,cfg.key_dim,cfg.value_dim)
    def normalized(seed):
        value=normal(torch,qshape,seed,args.device,torch.float32)
        return (value*torch.rsqrt(value.square().sum(-1,keepdim=True)+1e-6)).to(torch.bfloat16).requires_grad_(True)
    q,k=normalized(args.seed+211),normalized(args.seed+223)
    v=normal(torch,vshape,args.seed+227,args.device,torch.bfloat16,.2).requires_grad_(True)
    g=(-normal(torch,qshape[:-1],args.seed+229,args.device,torch.float32).abs()*.03-.01).requires_grad_(True)
    beta=normal(torch,qshape[:-1],args.seed+233,args.device,torch.float32).sigmoid().requires_grad_(True)
    initial=normal(torch,sshape,args.seed+239,args.device,torch.float32,.01).requires_grad_(True)
    dy=normal(torch,vshape,args.seed+241,args.device,torch.bfloat16)
    ds=normal(torch,sshape,args.seed+251,args.device,torch.float32)
    leaves=(q,k,v,g,beta,initial)
    function=_dependencies()[5]
    def collect(windowed):
        if windowed:
            parts=[]; state=initial
            for start in range(0,args.length,args.window_size):
                sl=slice(start,start+args.window_size)
                y,state=_operator_call(function,q[:,sl].contiguous(),k[:,sl].contiguous(),
                    v[:,sl].contiguous(),g[:,sl].contiguous(),beta[:,sl].contiguous(),
                    state,cfg,args.chunk_size,False)
                parts.append(y)
            output=torch.cat(parts,dim=1)
        else:
            output,state=_operator_call(function,q,k,v,g,beta,initial,cfg,args.chunk_size,False)
        gradients=torch.autograd.grad((output,state),leaves,(dy,ds))
        return {name:t.detach() for name,t in zip(('output','cache','dq','dk','dv','dg','dbeta','dinitial'),
                                                  (output,state,*gradients))}
    reference=collect(False); actual=collect(True)
    checks={name:metric(torch,value,reference[name],name,gradient=name not in ('output','cache'))
            for name,value in actual.items()}
    return {'scope':'core','batch_size':batch,'length':args.length,'window_size':args.window_size,
            'passed':all(check['passed'] for check in checks.values()),'checks':checks,
            'contract':'Actual official BF16 chunk core; nonzero FP32 initial/final-state cotangent; all q/k/v/g/beta/initial VJPs; no detach',
            'module_loops':'not_applicable_to_single_core_probe'}


def forward_preservation(torch,workload,cfg,chunk_size):
    """Legacy forward stays an exact invariant; its low-precision dW is diagnostic."""
    # A distinct detached leaf shares storage without toggling requires_grad on
    # the immutable BF16 buffer owned by the corrected workload.
    legacy=dict(workload,gradient_policy='bf16',
                params=workload['weight_storage'].detach().requires_grad_(True))
    corrected=snapshot(torch,workload,cfg,lambda:reference_forward(torch,workload,cfg,chunk_size))
    previous=snapshot(torch,legacy,cfg,lambda:reference_forward(torch,legacy,cfg,chunk_size))
    forward_checks={name:exact_tensor_metrics(torch,corrected[name],previous[name],
                      label=name,require_cuda=False) for name in ('output','cache')}
    gradient_diagnostics={name:tensor_metrics(torch,corrected[name],previous[name],
        **BUDGETS['gradient'],label=name,require_cuda=False) for name in ('dx','dparams','dinitial')}
    return {'passed':all(check['passed'] for check in forward_checks.values()),
            'exact_forward_checks':forward_checks,
            'legacy_gradient_diagnostics':gradient_diagnostics,
            'legacy_gradient_is_gate':False,
            'contract':'Legacy BF16 forward must remain exactly equal; legacy rounded shared dW is not the corrected oracle.'}


def main(argv=None):
    args=parse_args(argv)
    report={'experiment':'fla_multiwindow_gradient_diagnosis','schema_version':1,'status':'running',
            'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'source':source_identity(),'budgets':BUDGETS,'cases':[],'gpu_executed':False,
            'contract':'Same fixed gates as benchmark. Legacy BF16 accumulation diagnostics never gate corrected results. No installations.'}
    write_report(args.report,report)
    try:
        import torch
        if not torch.cuda.is_available(): raise ImportError('No existing CUDA-capable PyTorch device')
        _dependencies()
    except Exception as error:
        # The FLA adapter wraps missing imports in RuntimeError. An installed
        # but unsupported signature/API is a failure, not absent hardware.
        missing=isinstance(error,(ImportError,ModuleNotFoundError)) or isinstance(
            error.__cause__,(ImportError,ModuleNotFoundError))
        report.update(status='unavailable' if missing else 'failed',reason=str(error))
        write_report(args.report,report)
        print(('UNAVAILABLE: ' if missing else 'FAILED: ')+str(error),file=sys.stderr)
        return 2 if missing else 1
    try:
        with torch.cuda.device(args.device):
            configure_runtime(torch)
            configure_precision(torch,args.device,'fp32')
            report['runtime']=runtime_metadata(torch,args.device,'fp32')
            report['gpu_executed']=True
            for batch in args.batch_sizes:
                for scope in args.scopes:
                    loops=args.loops if scope=='full' else [None]
                    for count in loops:
                        row={'scope':scope,'batch_size':batch,'loops':count,'passed':False}
                        try:
                            if scope=='projection': row=projection_case(torch,args,batch)
                            elif scope=='core': row=core_case(torch,args,batch)
                            else:
                                cfg=Config(args.dim,args.heads,args.key_dim,args.value_dim,count,args.conv_size)
                                workload=make_workload(torch,cfg,batch,args.length,args.seed,args.device,gradient_policy='fp32')
                                options=SimpleNamespace(schedules=list(SCHEDULES),checkpoint_modes=list(CHECKPOINT_MODES),chunk_size=args.chunk_size)
                                preservation=forward_preservation(torch,workload,cfg,args.chunk_size)
                                checks=accuracy_preflight(torch,workload,cfg,options,args.window_size)
                                row.update(config=asdict(cfg),length=args.length,window_size=args.window_size,
                                           passed=preservation['passed'] and all(check['passed'] for check in checks),
                                           forward_preservation=preservation,checks=checks)
                                del workload
                        except Exception as error:
                            row.update(error=str(error),traceback=traceback.format_exc())
                        report['cases'].append(row)
                        print('%s B=%d L=%s: %s' % (scope,batch,count,'PASS' if row['passed'] else 'FAIL'),flush=True)
                        write_report(args.report,report)
                        gc.collect()
    except Exception as error:
        report.update(status='failed',reason=str(error),traceback=traceback.format_exc())
        write_report(args.report,report)
        return 1
    report['status']='passed' if all(row['passed'] for row in report['cases']) else 'failed'
    write_report(args.report,report)
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
