"""Shared workload/phase contract for the FLA-only scheduling experiment.

No torch/FLA import at module import time, native extension, or automatic install.
A workload owns one BF16 forward weight buffer and a matching FP32 master leaf.
The default uses FP32 local dW and FP32 shared accumulation for EVERY control.
The legacy BF16-gradient policy remains explicit for diagnosing the old error.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

from shared_gdn.core import make_parameters
from .fla_reference import parameter_shapes, parameter_count, state_size
from .fla_schedule import fla_schedule
from .fla_reference import fla_loop
from .fla_schedule_precision import configure_precision, precision_metadata, GRADIENT_POLICIES

PHASES = ('prefill', 'backward', 'forward_backward')
SCHEMA_VERSION = 2


def source_identity():
    root = Path(__file__).resolve().parents[2]
    names = ('shared_gdn/core.py', 'shared_gdn_cuda/torch/fla_reference.py',
             'shared_gdn_cuda/torch/fla_schedule.py',
             'shared_gdn_cuda/torch/fla_schedule_precision.py',
             'shared_gdn_cuda/torch/test_fla_schedule_gradients.py',
             'shared_gdn_cuda/torch/fla_schedule_experiment.py',
             'shared_gdn_cuda/torch/accuracy_metrics.py',
             'shared_gdn_cuda/torch/benchmark_fla_schedule.py',
             'shared_gdn_cuda/torch/profile_fla_schedule.py',
             'shared_gdn_cuda/torch/fla_schedule_traffic.py')
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    return {'sha256': hashes, 'combined_sha256': hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def workload_metadata(cfg, batch_size, length, seed, window_size, chunk_size, *, gradient_policy="fp32"):
    return {'schema_version': SCHEMA_VERSION, 'config': asdict(cfg),
            'batch_size': batch_size, 'length': length, 'seed': seed,
            'window_size': window_size, 'chunk_size': chunk_size,
            'dtype': 'bfloat16', 'state_dtype': 'float32',
            'parameter_count': parameter_count(cfg),
            'shared_parameter_storage_bytes': parameter_count(cfg)*2,
            'initial_state_bytes': cfg.loops*batch_size*state_size(cfg)*4,
            'hidden_bytes': batch_size*length*cfg.dim*2,
            'data_generation': 'independent CPU generators; x=randn/4; initial=randn/100; dy,dstate=unit-RMS randn (unscaled)',
            'gradient_policy': gradient_policy,
            'shared_parameter_gradient_dtype': 'float32' if gradient_policy=='fp32' else 'bfloat16 (legacy autograd leaf)',
            'master_parameter_bytes': parameter_count(cfg)*4 if gradient_policy=='fp32' else 0,
            'projection_dweight_dtype': 'float32' if gradient_policy=='fp32' else 'bfloat16',
            'state_gradient_dtype': 'float32', 'weight_copies_per_workload': 1}


def make_workload(torch, cfg, batch_size, length, seed, device, *, gradient_policy="fp32"):
    """Same x/W for every loop count; no candidate-specific/random loss scaling."""
    if gradient_policy not in GRADIENT_POLICIES:
        raise ValueError('unknown gradient policy')
    if batch_size < 1 or length < 1:
        raise ValueError('batch_size and length must be positive')
    def normal(shape, offset, dtype, scale=1.):
        generator = torch.Generator(device='cpu').manual_seed(seed+offset)
        return (torch.randn(shape, generator=generator, dtype=torch.float32)*scale).to(
            device=device, dtype=dtype)
    weights = make_parameters(cfg, seed=seed)
    flat = [value for name in parameter_shapes(cfg) for value in weights[name]]
    storage = torch.tensor(flat, device=device, dtype=torch.bfloat16)
    params = (storage.float() if gradient_policy=='fp32' else storage).requires_grad_(True)
    storage = storage.detach()
    return {
        'gradient_policy': gradient_policy, 'weight_storage': storage,
        'parameter_versions': (params._version,storage._version),
        'x': normal((batch_size,length,cfg.dim), 11, torch.bfloat16, .25).requires_grad_(True),
        'params': params,
        'initial': normal((cfg.loops,batch_size,state_size(cfg)), 23, torch.float32, .01).requires_grad_(True),
        'dy': normal((batch_size,length,cfg.dim), 37, torch.bfloat16),
        'dstate': normal((cfg.loops,batch_size,state_size(cfg)), 41, torch.float32),
    }


def _precision_options(workload):
    policy = workload.get('gradient_policy','bf16')
    if policy == 'bf16':
        return {}
    params,storage = workload['params'],workload['weight_storage']
    if workload['parameter_versions'] != (params._version,storage._version):
        raise RuntimeError('Shared master/storage changed; recreate the workload after a parameter update')
    return dict(gradient_policy=policy,weight_storage=storage)


def reference_forward(torch, workload, cfg, chunk_size):
    """Full-sequence reference with precisely the same gradient arithmetic."""
    return fla_loop(workload['x'],workload['params'],cfg,workload['initial'],
                    mode='chunk',chunk_size=chunk_size,**_precision_options(workload))


def schedule_forward(torch, workload, cfg, *, schedule, window_size, checkpoint_mode, chunk_size):
    return fla_schedule(workload['x'],workload['params'],cfg,workload['initial'],
                        schedule=schedule,window_size=window_size,
                        checkpoint_mode=checkpoint_mode,chunk_size=chunk_size,
                        **_precision_options(workload))


def prepare_phase(torch, workload, cfg, *, schedule, window_size,
                  checkpoint_mode, chunk_size, phase):
    """Return a ONE-SHOT callable. Backward's fresh forward is outside its timer.

    Reuses identical leaf objects, with autograd.grad (never accumulated .grad).
    No clones, device copies, cache flushing, or synchronization inside the call.
    Outputs/gradients must be released before preparing the next sample.
    """
    if phase not in PHASES:
        raise ValueError('unknown phase: '+str(phase))
    x, params, initial = (workload[k] for k in ('x','params','initial'))
    def forward():
        return schedule_forward(torch,workload,cfg,schedule=schedule,
                                window_size=window_size,checkpoint_mode=checkpoint_mode,
                                chunk_size=chunk_size)
    def backward(outputs):
        return torch.autograd.grad(outputs, (x,params,initial),
                                   (workload['dy'],workload['dstate']))
    if phase == 'backward':
        with torch.enable_grad():
            outputs = forward()
        def run_backward():
            with torch.enable_grad():
                return backward(outputs)
        return run_backward
    if phase == 'forward_backward':
        def train():
            with torch.enable_grad():
                return backward(forward())
        return train
    def inference():
        with torch.no_grad():
            return forward()
    return inference


def measure_once(torch, prepare, device, *, timed=True):
    """Prepare outside timer; include checkpoint replay inside the phase.

    Peak is absolute PyTorch allocation, including any prebuilt backward graph.
    Reserved bytes are allocator capacity, NOT DRAM/L2 traffic. Events and wall
    measure the same phase; neither result comes from a profiler replay.
    """
    call = prepare()
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    if timed:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        began = time.perf_counter()
        start.record()
    result = call()
    if timed:
        end.record()
    torch.cuda.synchronize(device)
    host_ms = (time.perf_counter()-began)*1000 if timed else None
    row = {'resident_allocated_bytes': allocated,
           'resident_reserved_bytes': reserved,
           'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
           'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
    row['incremental_peak_allocated_bytes'] = max(0, row['peak_allocated_bytes']-allocated)
    if timed:
        row.update(host_ms=host_ms,
                   event_ms=start.elapsed_time(end))
    del result, call
    return row


def configure_runtime(torch):
    """One explicit shell GEMM policy, shared by timing and profiling processes."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    if hasattr(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def runtime_metadata(torch, device, gradient_policy="fp32"):
    from .fla_reference import fla_metadata
    props = torch.cuda.get_device_properties(device)
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'cuda_runtime': torch.version.cuda, 'device': str(device),
            'gpu_name': props.name, 'compute_capability': [props.major,props.minor],
            'total_device_bytes': props.total_memory,
            'multiprocessors': props.multi_processor_count,
            'fla': fla_metadata('bfloat16'),
            'tf32_matmul_allowed': bool(torch.backends.cuda.matmul.allow_tf32),
            'tf32_cudnn_allowed': bool(torch.backends.cudnn.allow_tf32),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'bf16_reduced_precision_reduction': getattr(torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction', None),
            'gradient_policy': precision_metadata(torch,device,gradient_policy),
            'fla_metadata_scope': 'installed core provenance plus legacy baseline contract; selected shell gradient policy is recorded separately',
            'precision_policy': 'official FLA BF16 core; shared shell gradient policy and backend identical across schedules'}


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
