"""One warmed NVTX sample of the official-FLA BF16 schedule experiment.

Use fla_schedule_traffic collect for measured DRAM/L2 traffic. This entry point
loads only locally installed torch/FLA, never the native CUDA extension. It does
not report instrumented/replayed kernel time as normal benchmark latency.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import traceback

from .fla_schedule_traffic import RANGE_PREFIX, workload_role


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prefill','backward','forward_backward'), default='prefill')
    parser.add_argument('--schedule', choices=('loop_major','loop_major_windowed','window_major'), default='window_major')
    parser.add_argument('--checkpoint', choices=('none','module'), default='module')
    parser.add_argument('--length', type=int, default=8192)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--loops', type=int, default=4)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--heads', type=int, default=2)
    parser.add_argument('--key-dim', type=int, default=64)
    parser.add_argument('--value-dim', type=int, default=96)
    parser.add_argument('--conv-size', type=int, default=4)
    parser.add_argument('--window-size', type=int, default=2048)
    parser.add_argument('--gradient-policy', choices=('fp32','bf16'), default='fp32',
                        help='common precision for all schedules: FP32 accumulated dW or diagnostic legacy BF16')
    parser.add_argument('--chunk-size', type=int, choices=(16,32,64), default=64)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run-id', default=None, help='collector-generated unique ID; omit for manual NVTX runs')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.length,args.batch_size,args.loops,args.dim,args.heads,args.key_dim,args.value_dim,
           args.conv_size,args.window_size) < 1 or args.warmup < 1:
        parser.error('dimensions/windows must be positive and warmup must be >=1 for a warmed profile')
    if args.run_id is not None and not re.fullmatch(r'[a-f0-9]{32}', args.run_id):
        parser.error('run-id must be a 32-character lowercase hexadecimal identifier')
    from shared_gdn.core import Config
    from .fla_schedule import schedule_plan
    from .fla_schedule_experiment import (make_workload, prepare_phase, source_identity,
                                         workload_metadata, runtime_metadata, configure_runtime, configure_precision, write_report)
    cfg = Config(args.dim,args.heads,args.key_dim,args.value_dim,args.loops,args.conv_size)
    range_name = RANGE_PREFIX + ('_'+args.run_id if args.run_id else '')
    workload_description = workload_metadata(cfg,args.batch_size,args.length,args.seed,args.window_size,args.chunk_size,
                                             gradient_policy=args.gradient_policy)
    result = {'schema_version': 2, 'status': 'starting', 'gpu_executed': False,
              'run_id': args.run_id, 'nvtx_range': range_name, 'steady_samples': 0,
              'schedule': args.schedule, 'checkpoint': args.checkpoint, 'phase': args.phase,
              'effective_checkpoint': 'none' if args.phase == 'prefill' else args.checkpoint,
              'accuracy_status': 'not_evaluated_by_profiler; match identity to a passing benchmark row',
              'arguments': {key: str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
              'workload': workload_description, **workload_role(workload_description),
              'source_identity': source_identity(),
              'plan': schedule_plan(cfg,args.length,args.window_size,args.schedule,args.checkpoint,chunk_size=args.chunk_size),
              'contract': {'counter_scope': 'one warmed phase; setup, warmup, and backward graph preparation excluded',
                           'backward': 'checkpoint recomputation is inside backward range; fresh forward graph is outside',
                           'weights': 'same shared BF16 forward storage for all loops; gradient policy is explicit in workload/runtime',
                           'state': 'FP32 recurrent/convolution cache; normal PyTorch/FLA autograd across windows',
                           'gradients': 'FP32 per-use projection dW and cross-window/loop accumulation by default; bf16 diagnostic only',
                           'latency': 'use unprofiled benchmark_fla_schedule; no profiler-derived speed result',
                           'storage': 'ordinary CUDA tensors; no guaranteed SRAM/L2 residency or zero-HBM claim'}}
    try:
        missing = [name for name in ('torch','fla') if importlib.util.find_spec(name) is None]
        if missing:
            result.update(status='unavailable',missing_dependencies=missing,
                          reason='Required local packages absent; nothing installed or built.')
            return_code = 2
        else:
            import torch
            if not torch.cuda.is_available():
                result.update(status='unavailable',reason='CUDA unavailable; no GPU profile ran.')
                return_code = 2
            else:
                device = torch.device(args.device)
                if device.type != 'cuda':
                    raise ValueError('This experiment requires a CUDA device')
                with torch.cuda.device(device):
                    configure_runtime(torch)
                    configure_precision(torch,device,args.gradient_policy)
                    result['runtime'] = runtime_metadata(torch,device,gradient_policy=args.gradient_policy)
                    workload = make_workload(torch,cfg,args.batch_size,args.length,args.seed,device,gradient_policy=args.gradient_policy)
                    options = dict(schedule=args.schedule,window_size=args.window_size,
                                   checkpoint_mode=args.checkpoint,chunk_size=args.chunk_size,phase=args.phase)
                    for _ in range(args.warmup):
                        call = prepare_phase(torch,workload,cfg,**options)
                        outputs = call()
                        torch.cuda.synchronize(device)
                        del outputs, call
                    # In backward-only mode this builds a fresh graph before profiling.
                    call = prepare_phase(torch,workload,cfg,**options)
                    torch.cuda.synchronize(device)
                    torch.cuda.nvtx.range_push(range_name)
                    try:
                        outputs = call()
                    finally:
                        torch.cuda.nvtx.range_pop()
                    torch.cuda.synchronize(device)
                    del outputs, call
                    result.update(status='ok',gpu_executed=True,steady_samples=1)
                    return_code = 0
    except Exception as exc:
        result.update(status='error',reason=str(exc),traceback=traceback.format_exc())
        return_code = 1
    write_report(args.report,result)
    print(json.dumps({'status': result['status'], 'report': str(args.report),
                      'gpu_executed': result['gpu_executed'], 'nvtx_range': range_name,
                      'reason': result.get('reason')},allow_nan=False),flush=True)
    return return_code


if __name__ == '__main__':
    raise SystemExit(main())
