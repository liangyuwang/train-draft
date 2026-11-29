"""Isolate shared-weight loop scheduling using ONLY official FLA BF16 kernels.

Three schedules separate kernel granularity from execution order. No native
extension, package installation, surrogate kernels, or inferred DRAM counters.
"""
from __future__ import annotations

import argparse
import gc
import itertools
from pathlib import Path
import random
import statistics
import sys
import time
import traceback

from shared_gdn.core import Config
from .accuracy_metrics import tensor_metrics, exact_tensor_metrics, parameter_gradient_slices
from .fla_schedule import schedule_plan, SCHEDULES, CHECKPOINT_MODES
from .fla_schedule_experiment import (PHASES, make_workload, prepare_phase, measure_once,
    source_identity, workload_metadata, runtime_metadata, configure_runtime, configure_precision, write_report,
    reference_forward, schedule_forward)

# Fixed schedule-agreement budgets, not FP64 truth or a native/FLA error envelope.
# No length/batch/loop-dependent inflation, calibration, or automatic override.
BUDGETS = {'forward': {'atol': .02, 'rtol': .05},
           'gradient': {'atol': .03, 'rtol': .10}}


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, default=Path('reports/fla_schedule.json'))
    p.add_argument('--loops', type=positive, nargs='+', default=[1,4,16])
    p.add_argument('--lengths', type=positive, nargs='+', default=[8192,2048])
    p.add_argument('--batch-sizes', type=positive, nargs='+', default=[1,8])
    p.add_argument('--window-sizes', type=positive, nargs='+', default=[2048])
    p.add_argument('--schedules', choices=SCHEDULES, nargs='+', default=list(SCHEDULES))
    p.add_argument('--checkpoint-modes', choices=CHECKPOINT_MODES, nargs='+', default=list(CHECKPOINT_MODES))
    p.add_argument('--phases', choices=PHASES, nargs='+', default=list(PHASES))
    p.add_argument('--dim', type=positive, default=128)
    p.add_argument('--heads', type=positive, default=2)
    p.add_argument('--key-dim', type=positive, default=64)
    p.add_argument('--value-dim', type=positive, default=96)
    p.add_argument('--conv-size', type=positive, default=4)
    p.add_argument('--chunk-size', type=int, choices=[16,32,64], default=64)
    p.add_argument('--seed', type=int, default=2027)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--gradient-policy', choices=('fp32','bf16'), default='fp32',
                   help='FP32 shell parameter gradients and shared accumulation (default); bf16 reproduces the former diagnostic contract')
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--repeats', type=positive, default=7)
    p.add_argument('--diagnostic-timing', action='store_true',
                   help='also time finite schedule disagreements; never qualifies their ratios or changes gates')
    args = p.parse_args(argv)
    if args.warmup < 0:
        p.error('--warmup must be nonnegative')
    if any(w % args.chunk_size for w in args.window_sizes):
        p.error('window sizes must be multiples of --chunk-size; a final partial window is allowed')
    for name in ('loops','lengths','batch_sizes','window_sizes','schedules','checkpoint_modes','phases'):
        values = getattr(args, name)
        if len(values) != len(set(values)):
            p.error('--'+name.replace('_','-')+' contains duplicate values')
    return args


def snapshot(torch, workload, cfg, run):
    """Independent full VJP; keep results on CPU, outside GPU timing/memory runs."""
    with torch.enable_grad():
        y, state = run()
        grads = torch.autograd.grad((y,state), tuple(workload[k] for k in ('x','params','initial')),
                                   (workload['dy'],workload['dstate']))
    return {name: tensor.detach().cpu() for name,tensor in zip(
        ('output','cache','dx','dparams','dinitial'), (y,state,*grads))}


def compare_snapshots(torch, actual, reference, cfg, *, exact=False):
    metrics = {}
    for name, tensor in actual.items():
        if exact:
            metric = exact_tensor_metrics(torch,tensor,reference[name],label=name,require_cuda=False)
        else:
            budget = BUDGETS['forward' if name in ('output','cache') else 'gradient']
            metric = tensor_metrics(torch,tensor,reference[name],label=name,require_cuda=False,**budget)
        metrics[name] = metric
    if not exact:
        metrics['parameter_groups'] = {name: tensor_metrics(torch,actual['dparams'][start:end],
            reference['dparams'][start:end],require_cuda=False,label=name,**BUDGETS['gradient'])
            for name,start,end in parameter_gradient_slices(cfg)}
    forward = [metrics[name] for name in ('output','cache')]
    gradients = [metrics[name] for name in ('dx','dparams','dinitial')]
    tensors = forward + gradients
    return {'passed': all(m['passed'] for m in tensors),
            'valid': all(m['valid'] for m in tensors),
            'forward_passed': all(m['passed'] for m in forward),
            'forward_valid': all(m['valid'] for m in forward),
            'gradient_passed': all(m['passed'] for m in gradients),
            'gradient_valid': all(m['valid'] for m in gradients), 'metrics': metrics}


def accuracy_preflight(torch, workload, cfg, args, window):
    reference = snapshot(torch, workload, cfg, lambda: reference_forward(
        torch,workload,cfg,args.chunk_size))
    length = workload['x'].shape[-2]
    rows, saved = [], {}
    def get_snapshot(schedule, checkpoint):
        key = (schedule, checkpoint)
        if key not in saved:
            saved[key] = snapshot(torch,workload,cfg,lambda: schedule_forward(
                torch,workload,cfg,schedule=schedule,window_size=window,
                checkpoint_mode=checkpoint,chunk_size=args.chunk_size))
        return saved[key]
    for schedule, checkpoint in itertools.product(args.schedules,args.checkpoint_modes):
        candidate = get_snapshot(schedule,checkpoint)
        row = {'schedule':schedule,'checkpoint_mode':checkpoint,
               'vs_full_sequence_fla': compare_snapshots(torch,candidate,reference,cfg)}
        # Validation controls are independent of CLI order and timing selection.
        if checkpoint != 'none':
            row['vs_same_schedule_without_checkpoint'] = compare_snapshots(
                torch,candidate,get_snapshot(schedule,'none'),cfg)
        if schedule == 'window_major':
            row['vs_matched_window_loop_major'] = compare_snapshots(torch,candidate,
                get_snapshot('loop_major_windowed',checkpoint),cfg,exact=(cfg.loops==1 or length<=window))
        checks = [v for v in row.values() if isinstance(v,dict) and 'passed' in v]
        row['passed'] = all(v['passed'] for v in checks)
        row['valid'] = all(v['valid'] for v in checks)
        for scope in ('forward','gradient'):
            for outcome in ('passed','valid'):
                key = scope+'_'+outcome
                row[key] = all(v.get(key,v[outcome]) for v in checks)
        rows.append(row)
    # Neither reference nor candidate snapshots remain live during measurement.
    return rows


def jobs_for(args, accuracy):
    status = {(r['schedule'],r['checkpoint_mode']):r for r in accuracy}
    jobs = []
    for phase,schedule in itertools.product(args.phases,args.schedules):
        # Checkpoint is inactive for no-grad prefill. Measure it exactly once.
        checkpoints = ['none'] if phase=='prefill' else args.checkpoint_modes
        for checkpoint in checkpoints:
            validation = status.get((schedule,checkpoint))
            if phase=='prefill' and validation is None:
                validation = status[(schedule,args.checkpoint_modes[0])]
            # A gradient disagreement must not suppress an independently valid
            # no-grad forward measurement, nor qualify training as correct.
            passed = validation.get('forward_passed',validation['passed']) if phase=='prefill' else validation['passed']
            finite = validation.get('forward_valid',validation['valid']) if phase=='prefill' else validation['valid']
            valid = finite and (passed or args.diagnostic_timing)
            jobs.append({'phase':phase,'schedule':schedule,'checkpoint_mode':checkpoint,
                         'accuracy_scope':'forward_and_cache' if phase=='prefill' else 'full_vjp',
                         'full_vjp_passed':validation['passed'],
                         'accuracy_passed':passed,'enabled':valid,
                         'timing_classification':('schedule_agreement_qualified' if passed
                                                  else 'diagnostic_schedule_disagreement'),
                         'samples':[]})
    return jobs


def summarize_samples(row):
    samples = row['samples']
    for key in ('host_ms','event_ms'):
        values = sorted(s[key] for s in samples)
        row[key+'_median'] = statistics.median(values)
        row[key+'_min'] = values[0]
        row[key+'_max'] = values[-1]
    for key in ('resident_allocated_bytes','resident_reserved_bytes','peak_allocated_bytes',
                'peak_reserved_bytes','incremental_peak_allocated_bytes'):
        row[key] = max(s[key] for s in samples)
    row['traffic'] = {'status':'unmeasured', 'dram_read_bytes':None,'dram_write_bytes':None,
                      'l2_read_bytes':None,'l2_write_bytes':None,
                      'reason':'allocator statistics are capacity, not traffic; use profile_fla_schedule + fla_schedule_traffic'}


def experiment_role(cfg, length, window):
    windows = (length + window - 1)//window
    reason = ('single_window' if windows <= 1 else 'single_loop' if cfg.loops <= 1 else None)
    return {'case_role':'single_window_control' if windows<=1 else 'multi_window_experiment',
            'window_count':windows, 'order_effect_degenerate':reason is not None,
            'degeneracy_reason':reason}


def comparisons(results):
    rows = []
    by_key = {(r['schedule'],r['checkpoint_mode'],r['phase']):r for r in results
              if r.get('samples') and r.get('status','measured')=='measured'}
    for (schedule,checkpoint,phase), candidate in by_key.items():
        if schedule != 'window_major':
            continue
        for baseline_name,label in (('loop_major','total_windowing_and_order_effect'),
                                    ('loop_major_windowed','matched_window_order_effect')):
            base = by_key.get((baseline_name,checkpoint,phase))
            if base is None:
                continue
            qualified = base['accuracy_passed'] and candidate['accuracy_passed']
            degenerate = candidate.get('order_effect_degenerate')
            rows.append({'candidate':schedule,'baseline':baseline_name,'effect':label,
                         'checkpoint_mode':checkpoint,'phase':phase,'accuracy_passed':qualified,
                         'case_role':candidate.get('case_role'),
                         'window_count':candidate.get('window_count'),
                         'order_effect_degenerate':degenerate,
                         'degeneracy_reason':candidate.get('degeneracy_reason'),
                         'schedule_order_evidence_eligible':qualified and degenerate is False,
                         'interpretation':('control_only_no_order_change' if degenerate else
                                           'order_comparison' if label=='matched_window_order_effect' else
                                           'combined_windowing_and_order_comparison'),
                         'speedup_host':base['host_ms_median']/candidate['host_ms_median'] if qualified else None,
                         'speedup_event':base['event_ms_median']/candidate['event_ms_median'] if qualified else None,
                         'peak_allocated_saving_bytes':base['peak_allocated_bytes']-candidate['peak_allocated_bytes'] if qualified else None})
    return rows


def benchmark_case(torch, workload, cfg, args, window, accuracy):
    jobs = jobs_for(args,accuracy)
    role = experiment_role(cfg,workload['x'].shape[-2],window)
    for job in jobs:
        job.update(role)
    rng = random.Random(args.seed+cfg.loops*101+window)
    def prepare(job):
        return prepare_phase(torch,workload,cfg,schedule=job['schedule'],window_size=window,
            checkpoint_mode=job['checkpoint_mode'],chunk_size=args.chunk_size,phase=job['phase'])
    def attempt(job, timed, stage, iteration=None):
        try:
            return measure_once(torch,lambda:prepare(job),args.device,timed=timed)
        except Exception as error:
            # Keep successful rows/samples and continue independent candidates.
            # No failed/partial measurement can enter qualified comparisons.
            job.update(enabled=False, failure_stage=stage, failure_iteration=iteration,
                       error=str(error), traceback=traceback.format_exc(),
                       status='failed_partial' if job['samples'] else 'failed')
            return None
    # Compile/warm every candidate before randomized, interleaved measured rounds.
    for job in jobs:
        if not job['enabled']:
            continue
        began = time.perf_counter()
        attempt(job,False,'setup')
        job['setup_and_first_call_ms'] = (time.perf_counter()-began)*1000
        if not job['enabled']:
            gc.collect()
    for iteration in range(args.warmup+args.repeats):
        order = [job for job in jobs if job['enabled']]
        rng.shuffle(order)
        for ordinal,job in enumerate(order):
            measured = iteration>=args.warmup
            sample = attempt(job,measured,'measurement' if measured else 'warmup',iteration)
            if sample is None:
                gc.collect()
            elif measured:
                sample.update(round=iteration-args.warmup,order_in_round=ordinal)
                job['samples'].append(sample)
    for job in jobs:
        job['plan'] = schedule_plan(cfg,workload['x'].shape[1],window,job['schedule'],
                                   job['checkpoint_mode'],chunk_size=args.chunk_size)
        job['measurement_complete'] = len(job['samples'])==args.repeats and 'error' not in job
        if 'error' not in job:
            job['status'] = 'measured' if job['measurement_complete'] else 'skipped_accuracy'
        if job['samples']:
            summarize_samples(job)
    return jobs


def main(argv=None):
    args = parse_args(argv)
    report = {'experiment':'same_official_fla_bf16_shared_weight_schedule', 'schema_version':2,
        'status':'running','args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'source':source_identity(),'accuracy_budgets':BUDGETS,'cases':[],
        'contract':{
            'core':'official chunk_gated_delta_rule in existing identical full-module shell',
            'parameters':'one shared BF16 forward storage; selected common gradient policy recorded per workload',
            'gradient_policy':args.gradient_policy,
            'state':'FP32 recurrent AND convolution cache, complete differentiable carry; no detach',
            'checkpoint':'none or full module unit, non-reentrant and early_stop=False; checkpoint ignored for prefill',
            'controls':'N8192/W2048 primary; single-window cases and loops1 matched order are labeled controls; compare full-sequence and matched-window baselines',
            'backward_timer':'fresh forward preparation excluded; checkpoint recompute included',
            'memory':'PyTorch allocated/reserved capacity including fixture; not total process or traffic',
            'traffic':'unmeasured unless separate Nsight counter report; no synthetic DRAM numbers',
            'accuracy':'fixed BF16 schedule-agreement gates; not FP64 truth; failed gates never silently relaxed',
            'limits':'ordinary materialized tensors; no guarantee of SRAM/L2 residency or zero DRAM; no native cache hints',
            'timing':'warm synchronized wall + CUDA events; interleaved randomized jobs; no cache flushing'}}
    write_report(args.report,report)
    try:
        import torch
        import fla  # dependency check; the reference still validates the actual operator API
    except ImportError as error:
        report.update(status='unavailable',error=str(error),gpu_validated=False)
        write_report(args.report,report)
        print('UNAVAILABLE: '+str(error),file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        report.update(status='unavailable',error='Existing PyTorch has no available CUDA device',gpu_validated=False)
        write_report(args.report,report)
        print('UNAVAILABLE: '+report['error'],file=sys.stderr)
        return 2
    try:
        with torch.cuda.device(args.device):
            configure_runtime(torch)
            configure_precision(torch,args.device,args.gradient_policy)
            report['runtime'] = runtime_metadata(torch,args.device,args.gradient_policy)
    except Exception as error:
        # A wrong precision probe or unsupported installed API is a failed
        # validation, not a missing-dependency skip.
        report.update(status='failed',error=str(error),traceback=traceback.format_exc(),gpu_validated=False)
        write_report(args.report,report)
        print('FAILED setup: '+str(error),file=sys.stderr)
        return 1
    failed = False
    with torch.cuda.device(args.device):
        for length,loops,batch,window in itertools.product(args.lengths,args.loops,args.batch_sizes,args.window_sizes):
            cfg = Config(dim=args.dim,heads=args.heads,key_dim=args.key_dim,value_dim=args.value_dim,
                         loops=loops,conv_size=args.conv_size)
            case = {'workload':workload_metadata(cfg,batch,length,args.seed,window,args.chunk_size,
                                                gradient_policy=args.gradient_policy),
                    **experiment_role(cfg,length,window)}
            report['cases'].append(case)
            workload = None
            try:
                workload = make_workload(torch,cfg,batch,length,args.seed,args.device,gradient_policy=args.gradient_policy)
                case['accuracy'] = accuracy_preflight(torch,workload,cfg,args,window)
                passed = all(a['passed'] for a in case['accuracy'])
                case['results'] = benchmark_case(torch,workload,cfg,args,window,case['accuracy'])
                case['comparisons'] = comparisons(case['results'])
                complete = all(row['status']=='measured' for row in case['results'])
                case['status'] = 'accuracy_failed' if not passed else 'passed' if complete else 'measurement_failed'
                failed |= not passed or not complete
                for row in case['results']:
                    print('L=%d B=%d N=%d W=%d %s/%s %s: %s' % (loops,batch,length,window,
                          row['schedule'],row['checkpoint_mode'],row['phase'],
                          ('%.3f ms; peak %.1f MiB [%s; %s]' % (row['host_ms_median'],
                           row['peak_allocated_bytes']/2**20,row['timing_classification'],row['status']))
                          if row.get('samples') else ('FAILED: '+row['error'] if 'error' in row else 'SKIPPED accuracy gate')),flush=True)
            except Exception as error:
                case.update(status='failed',error=str(error),traceback=traceback.format_exc())
                failed = True
                print('FAILED L=%d B=%d N=%d W=%d: %s' % (loops,batch,length,window,error),file=sys.stderr,flush=True)
            finally:
                del workload
                gc.collect()
            write_report(args.report,report)
    report['status'] = 'failed' if failed else 'passed'
    report['gpu_validated'] = not failed
    write_report(args.report,report)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
