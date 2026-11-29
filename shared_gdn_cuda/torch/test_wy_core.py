"""GPU regression for the independent Tensor Core WY routes.

No installation/JIT occurs. Existing compiled ABI 10, torch and a BF16-capable
CUDA device are required. The original autotune/benchmark accuracy budgets are
used unchanged, against both strict same-dtype WY and a promoted-input FP64
recurrent oracle. Official FLA comparisons remain in test_wy, test_mixed_precision
and benchmark. The default compensated/strict suite isolates the new kernels from FLA tails.
Explicit --precision direct --accuracy-policy fla_comparable instead checks
each tensor and parameter slice against the installed FLA's error envelope,
keeping strict diagnostics without silently increasing their tolerances.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import traceback

from .accuracy_metrics import (tensor_metrics, fla_comparable_results, parameter_gradient_slices,
                               accuracy_policy_metadata)
from .autotune import _budgets

COUNTERS = ('wy_tensor_gradient_calls', 'wy_tensor_boundary_forward_calls',
            'wy_tensor_boundary_backward_calls', 'wy_parallel_solve_calls',
            'wy_direct_forward_calls', 'wy_direct_backward_calls', 'wy_direct_gradient_calls',
            'wy_direct_boundary_forward_calls', 'wy_direct_boundary_backward_calls')
FLAGS = ('wy_tensor_backward', 'wy_tensor_boundary', 'wy_parallel_solve')


def route_cases(direct=False):
    # Each switch and meaningful combination is independently exercised. The
    # final case also combines the old local products with every new product.
    for name, gradient, boundary, solve, warps in (
        ('gradient_w1', True, False, False, 1),
        ('gradient_w2', True, False, False, 2),
        ('gradient_w4', True, False, False, 4),
        ('boundary_w1', False, True, False, 1),
        ('boundary_w4', False, True, False, 4),
        ('cooperative_solve', False, False, True, 1),
        ('gradient_cooperative', True, False, True, 2),
        ('core_combined', True, True, False, 2),
        ('all_matrix_products', True, True, True, 4)):
        yield name, dict(zip(FLAGS, (gradient, boundary, solve))) | dict(
            wy_tensor_warps=warps, wy_core_precision='bf16' if direct else 'bf16x6',
            wy_precision=('bf16' if direct else 'bf16x6') if name=='all_matrix_products' else 'fp32')
    if direct:
        yield 'local_only', dict(wy_tensor_backward=False,wy_tensor_boundary=False,wy_parallel_solve=False,
                                wy_tensor_warps=2,wy_precision='bf16',wy_core_precision='bf16x6')



def case_passes(row, policy, *, decode_tested=False):
    """Apply the selected accuracy gate without dropping execution invariants.

    Prefill/training forward equality is always checked. Decode/full equality
    is mandatory only for cases that actually execute decode. Missing or empty
    required groups fail closed; policy qualification cannot replace them.
    """
    if policy not in ('strict', 'fla_comparable', 'fla_distribution'):
        raise ValueError('unknown accuracy policy: ' + str(policy))

    def passing_group(name, required=()):
        group = row.get(name)
        return (isinstance(group, dict) and bool(group) and
                all(key in group for key in required) and
                all(isinstance(metric, dict) and metric.get('valid') is True and
                    metric.get('passed') is True for metric in group.values()))

    invariants = ['prefill_vs_training_forward']
    if decode_tested:
        invariants.append('decode_vs_full')
    if not all(passing_group(name, ('outputs', 'cache')) for name in invariants):
        return False
    if policy == 'strict':
        return row.get('strict_passed') is True
    groups = [policy, 'prefill_' + policy]
    if decode_tested:
        groups.append('decode_' + policy)
    return all(passing_group(name) for name in groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'both'), default='both')
    parser.add_argument('--precision', choices=('compensated','direct'), default='compensated')
    parser.add_argument('--accuracy-policy', choices=('strict','fla_comparable','fla_distribution'), default='strict')
    parser.add_argument('--long-length', type=int, default=8193,
                        help='additional multi-window VJP case; zero explicitly skips it')
    parser.add_argument('--report', type=Path, default=Path('reports/wy_core_accuracy.json'))
    args = parser.parse_args(argv)
    if args.long_length < 0:
        parser.error('long-length must be nonnegative')
    report = dict(status='starting', gpu_executed=False, packages_installed=[], cases=[],
                  contract=accuracy_policy_metadata(args.accuracy_policy),
                  dot_precision=args.precision,
                  arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    def save():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    try:
        if importlib.util.find_spec('torch') is None:
            raise ImportError('PyTorch is not installed; nothing installed')
        import torch
        from shared_gdn.core import Config
        from .module import WeightCacheSession, cache_shape, cache_dtype, make_flat_parameters, native_forward, load_extension
        device=torch.device(args.device)
        if device.type!='cuda' or not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU unavailable; no CPU fallback')
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16 Tensor Cores unavailable on selected device')
        load_extension()
        if args.accuracy_policy in ('fla_comparable','fla_distribution'):
            from .fla_reference import fla_loop, fla_metadata
            # Require the actual installed FLA before executing candidate kernels.
            report['fla']={kind:fla_metadata(dtype=kind) for kind in
                           (('float32','bfloat16') if args.dtype=='both' else (args.dtype,))}
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        report['environment']=dict(torch=torch.__version__,cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()))
    except Exception as error:
        report.update(status='unavailable', reason=str(error));save()
        print('UNAVAILABLE: '+str(error),file=sys.stderr)
        return 2

    generator=torch.Generator(device=device).manual_seed(41093)
    dtypes=(torch.float32,torch.bfloat16) if args.dtype=='both' else (getattr(torch,args.dtype),)
    layouts=[('odd_tail', Config(dim=33,heads=2,key_dim=17,value_dim=19,loops=2,conv_size=4),3,65,32,16,2),
             ('wide_tail', Config(dim=64,heads=2,key_dim=64,value_dim=96,loops=2,conv_size=4),2,137,128,64,1)]
    if args.long_length:
        layouts.append(('long_windows',Config(dim=32,heads=2,key_dim=16,value_dim=24,loops=2,conv_size=4),1,args.long_length,2048,32,2))
    strict_options=dict(gemm='cublas',matmul_precision='auto',recurrence='wy',wy_precision='fp32',
        wy_tensor_backward=False,wy_tensor_boundary=False,wy_parallel_solve=False,
        wy_value_tile=4,wy_tensor_warps=1,parallel_param_grads=True,parallel_shell=True,
        cache_weights=False,prewarm_weights=False)
    report['gpu_executed']=True
    for dtype in dtypes:
        budgets=_budgets(dtype)
        for label,cfg,batch,n,window,micro,stride in layouts:
            x=(torch.randn((batch,n,cfg.dim),device=device,generator=generator)*.2).to(dtype)
            p=make_flat_parameters(cfg,device=device,dtype=dtype,seed=391)
            state=torch.randn(cache_shape(cfg,batch),device=device,generator=generator)*.02
            dy=(torch.randn(x.shape,device=device,generator=generator)*.1).to(dtype)
            ds=torch.randn(state.shape,device=device,generator=generator)*.05
            common=dict(window_size=window,state_stride=stride,batch_tile=0)
            base_options=strict_options|dict(wy_chunk_size=micro)

            def collect(options, oracle=False, training=True, decode=False):
                kind=torch.float64 if oracle else dtype
                xx=x.detach().to(kind).clone().requires_grad_(training)
                pp=p.detach().to(kind).clone().requires_grad_(training)
                ii=state.detach().to(torch.float64 if oracle else torch.float32).clone().requires_grad_(training)
                if oracle:
                    options=base_options|dict(matmul_precision='fp32',recurrence='recurrent',parallel_shell=False,
                        parallel_param_grads=False,wy_value_tile=0)
                with torch.set_grad_enabled(training), WeightCacheSession(pp,**options) as session:
                    if decode:
                        # Use a genuine prefill cache, then verify single-token
                        # dispatch does not invoke any of the new WY paths.
                        prefix=min(33,n-1)
                        y,cache=native_forward(xx[:,:prefix].contiguous(),pp,cfg,ii,session=session,**common)
                        before=session.stats(); pieces=[y]
                        for token in xx[:,prefix:].split(1,dim=1):
                            y,cache=native_forward(token.contiguous(),pp,cfg,cache,session=session,window_size=1)
                            pieces.append(y)
                        after=session.stats()
                        for counter in COUNTERS:
                            assert after[counter]==before[counter], ('singleton WY dispatch', counter, before, after)
                        y=torch.cat(pieces,dim=1)
                    else:
                        y,cache=native_forward(xx,pp,cfg,ii,session=session,**common)
                    values={'outputs':y.detach(),'cache':cache.detach()}
                    if training:
                        grads=torch.autograd.grad((y,cache),(xx,pp,ii),(dy.to(kind),ds.to(ii.dtype)))
                        values.update(zip(('dx','dparams','dinitial'),(v.detach() for v in grads)))
                    assert y.dtype==kind and cache.dtype==ii.dtype
                    return values,session.stats()

            def collect_fla(training=True, decode=False):
                xx=x.detach().clone().requires_grad_(training)
                pp=p.detach().clone().requires_grad_(training)
                ii=state.detach().clone().requires_grad_(training)
                with torch.set_grad_enabled(training):
                    if decode:
                        assert not training  # official fused recurrent is inference-only
                        prefix=min(33,n-1)
                        y,cache=fla_loop(xx[:,:prefix].contiguous(),pp,cfg,ii,chunk_size=64)
                        parts=[y]
                        for token in xx[:,prefix:].split(1,dim=1):
                            y,cache=fla_loop(token.contiguous(),pp,cfg,cache,mode='decode')
                            parts.append(y)
                        y=torch.cat(parts,dim=1)
                    else:
                        y,cache=fla_loop(xx,pp,cfg,ii,chunk_size=64)
                    result={'outputs':y.detach(),'cache':cache.detach()}
                    if training:
                        gradients=torch.autograd.grad((y,cache),(xx,pp,ii),(dy,ds))
                        result.update(zip(('dx','dparams','dinitial'),(g.detach() for g in gradients)))
                    return result

            def qualified(actual,baseline,oracle_values):
                return fla_comparable_results(torch,actual,baseline,oracle_values,budgets,
                    parameter_slices=parameter_gradient_slices(cfg),policy=args.accuracy_policy)

            def compare(actual,reference):
                return {key:tensor_metrics(torch,value,reference[key],**budgets['gradient' if key.startswith('d') else 'forward'],label=key)
                        for key,value in actual.items()}
            try:
                oracle,_=collect(base_options,oracle=True)
                strict,strict_stats=collect(base_options)
                baseline=collect_fla() if args.accuracy_policy in ('fla_comparable','fla_distribution') else None
                baseline_decode=collect_fla(training=False,decode=True) if baseline is not None and label=='odd_tail' else None
                reference_metrics=compare(strict,oracle)
                reference_ok=all(v['valid'] and v['passed'] for v in reference_metrics.values())
                assert all(strict_stats[k]==0 for k in COUNTERS),strict_stats
            except Exception as error:
                report['cases'].append(dict(dtype=str(dtype),name=label+'_reference',passed=False,error=str(error),traceback=traceback.format_exc()));save()
                continue
            for name,patch in route_cases(args.precision=='direct'):
                row=dict(dtype=str(dtype),name=label+'_'+name,configuration=asdict(cfg),batch=batch,length=n,
                         options=base_options|patch,schedule=common,reference_passed=reference_ok,
                         reference_vs_fp64=reference_metrics)
                try:
                    actual,stats=collect(row['options'])
                    row.update(stats=stats,vs_fp64=compare(actual,oracle),vs_strict=compare(actual,strict))
                    assert (stats['wy_tensor_gradient_calls']>0)==patch['wy_tensor_backward'],stats
                    assert (stats['wy_tensor_boundary_forward_calls']>0)==patch['wy_tensor_boundary'],stats
                    assert (stats['wy_tensor_boundary_backward_calls']>0)==patch['wy_tensor_boundary'],stats
                    assert (stats['wy_parallel_solve_calls']>0)==(patch['wy_parallel_solve'] and not patch['wy_tensor_boundary']),stats
                    direct=args.precision=='direct'
                    expected_direct={'wy_direct_forward_calls':patch['wy_precision']=='bf16',
                        'wy_direct_backward_calls':patch['wy_precision']=='bf16',
                        'wy_direct_gradient_calls':direct and patch['wy_tensor_backward'],
                        'wy_direct_boundary_forward_calls':direct and patch['wy_tensor_boundary'],
                        'wy_direct_boundary_backward_calls':direct and patch['wy_tensor_boundary']}
                    for counter,expected in expected_direct.items():
                        assert (stats[counter]>0)==expected, (counter,expected,stats)
                    prefill,_=collect(row['options'],training=False)
                    row['prefill_vs_training_forward']=compare(prefill,actual)
                    decode_tested = label=='odd_tail' and name=='core_combined'
                    if decode_tested:
                        decoded,_=collect(row['options'],training=False,decode=True)
                        row['decode_vs_full']=compare(decoded,actual)
                        if baseline is not None:
                            row['decode_'+args.accuracy_policy]=qualified(decoded,baseline_decode,{k:oracle[k] for k in decoded})
                    groups=('vs_fp64','vs_strict','prefill_vs_training_forward','decode_vs_full')
                    row['strict_passed']=reference_ok and all(m['valid'] and m['passed'] for group in groups for m in row.get(group,{}).values())
                    row['passed']=row['strict_passed']
                    if baseline is not None:
                        row['fla_vs_fp64']=compare(baseline,oracle)
                        row[args.accuracy_policy]=qualified(actual,baseline,oracle)
                        row['prefill_'+args.accuracy_policy]=qualified(prefill,{k:baseline[k] for k in prefill},{k:oracle[k] for k in prefill})
                    row['passed']=case_passes(row,args.accuracy_policy,decode_tested=decode_tested)
                except Exception as error:
                    row.update(passed=False,error=str(error),traceback=traceback.format_exc())
                report['cases'].append(row);save()
                print(('PASS ' if row['passed'] else 'FAIL ')+str(dtype)+' '+row['name'],flush=True)
    report['status']='passed' if report['cases'] and all(r['passed'] for r in report['cases']) else 'failed'
    save()
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
