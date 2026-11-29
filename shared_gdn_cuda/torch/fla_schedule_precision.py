"""Common precision contract for FLA-only scheduling, with lazy torch imports.

BF16 forward weights are stored once. A matching FP32 master leaf receives
FP32 projection dW and FP32 shared reductions. Casting a shared BF16 leaf's
already accumulated gradient to float would NOT fix repeated BF16 rounding.
This changes backward arithmetic equally for all controls, not GDN mathematics
or the official BF16 FLA core. No optimizer/cache update API is implied here.
"""
from __future__ import annotations

import importlib
from functools import lru_cache

GRADIENT_POLICIES = ('fp32', 'bf16')
_BACKENDS = {}


def _device_key(torch, device):
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('precision probe requires a CUDA device')
    return str(torch.device('cuda', torch.cuda.current_device() if device.index is None else device.index))


def configure_precision(torch, device, gradient_policy='fp32'):
    """Probe outside measurement; never switch backend after a runtime failure.

    Older PyTorch may lack BF16 mm with FP32 output. The explicit common fallback
    converts the two backward operands to FP32 and uses strict FP32 GEMM. Its
    conversions/compute remain inside the measured backward, not setup time.
    """
    if gradient_policy not in GRADIENT_POLICIES:
        raise ValueError('unknown gradient policy: '+str(gradient_policy))
    if gradient_policy == 'bf16':
        return {'gradient_policy':'bf16', 'projection_dweight':'official_bf16_output',
                'shared_dweight_accumulation':'bfloat16', 'probe':'not_required'}
    key = _device_key(torch, device)
    if key not in _BACKENDS:
        with torch.no_grad(), torch.cuda.device(device):
            a = torch.ones((16,16),device=device,dtype=torch.bfloat16)
            # Test low bits that would be lost by a BF16 output conversion.
            a[0,0] = 1.0078125
            expected = a.float() @ a.float()
            reason = None
            try:
                result = torch.mm(a,a,out_dtype=torch.float32)
                if result.dtype != torch.float32 or not torch.equal(result,expected):
                    raise RuntimeError('BF16 GEMM probe returned incorrect FP32 values')
                backend = 'bf16_mm_fp32_output'
            except (TypeError, NotImplementedError) as error:
                backend, reason = 'fp32_gemm_fallback', str(error)
            except RuntimeError as error:
                # Only known unsupported-API messages permit fallback. OOM/device
                # errors and a wrong result are fatal, not hidden in measurements.
                text = str(error).lower()
                if not any(word in text for word in ('not implemented','not supported','unsupported')):
                    raise
                backend, reason = 'fp32_gemm_fallback', str(error)
            if backend == 'fp32_gemm_fallback':
                result = torch.mm(a.float(),a.float())
                if result.dtype != torch.float32 or not torch.equal(result,expected):
                    raise RuntimeError('FP32 GEMM fallback probe failed')
            torch.cuda.synchronize(device)
            _BACKENDS[key] = {'gradient_policy':'fp32', 'projection_dweight':backend,
                              'shared_dweight_accumulation':'float32',
                              'probe':'passed', 'fallback_reason':reason}
    return dict(_BACKENDS[key])


def precision_metadata(torch, device, gradient_policy='fp32'):
    if gradient_policy == 'bf16':
        return configure_precision(torch,device,gradient_policy)
    key = _device_key(torch, device)
    if key not in _BACKENDS:
        raise RuntimeError('Call configure_precision before timing/profiling')
    return dict(_BACKENDS[key])


def dweight_product(torch, grad_output, inputs, backend):
    """Reduce all batch/token rows BEFORE any BF16 dW output conversion."""
    left = grad_output.reshape(-1,grad_output.shape[-1]).transpose(0,1)
    right = inputs.reshape(-1,inputs.shape[-1])
    if backend == 'bf16_mm_fp32_output':
        return torch.mm(left,right,out_dtype=torch.float32)
    if backend == 'fp32_gemm_fallback':
        return torch.mm(left.float(),right.float())
    raise ValueError('unknown FP32 projection dW backend: '+str(backend))


@lru_cache(maxsize=1)
def _linear_function():
    torch = importlib.import_module('torch')
    functional = importlib.import_module('torch.nn.functional')
    class BF16ForwardFP32WeightGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, master, storage, backend):
            if (inputs.dtype != torch.bfloat16 or master.dtype != torch.float32 or
                    storage.dtype != torch.bfloat16 or master.shape != storage.shape):
                raise ValueError('linear requires BF16 input/storage and matching FP32 master')
            # Saving master additionally checks its version if changed before VJP;
            # save_for_backward holds references, not copied full weight buffers.
            ctx.save_for_backward(inputs,storage,master)
            ctx.backend = backend
            return functional.linear(inputs,storage)

        @staticmethod
        def backward(ctx, grad_output):
            inputs,storage,master = ctx.saved_tensors
            dx = dw = None
            if ctx.needs_input_grad[0]:
                # Same BF16 input-gradient boundary as the ordinary BF16 shell.
                dx = torch.matmul(grad_output,storage)
            if ctx.needs_input_grad[1]:
                dw = dweight_product(torch,grad_output,inputs,ctx.backend)
            return dx,dw,None,None
    return BF16ForwardFP32WeightGradient


def linear_fp32_dweight(inputs, master, storage, backend):
    torch = importlib.import_module('torch')
    if not torch.is_grad_enabled():
        functional = importlib.import_module('torch.nn.functional')
        return functional.linear(inputs,storage)
    return _linear_function().apply(inputs,master,storage,backend)
