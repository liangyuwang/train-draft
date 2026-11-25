"""CUDA-only PyTorch autograd wrapper for the unchanged NVlabs GDN contract.

Build explicitly with ``python -m shared_gdn_cuda.torch.build``. Import/build
never installs dependencies, and there is no CPU fallback for native_forward.
The first binding synchronizes at its boundary; internal copy/compute overlap
is optional. Higher-order derivatives, autocast and CUDA Graphs are unsupported.
"""
from __future__ import annotations

from functools import lru_cache
import importlib

try:
    import torch
    from torch.autograd.function import once_differentiable
except ImportError as exc:
    raise RuntimeError("PyTorch is required for the CUDA binding; nothing was installed.") from exc

from shared_gdn.core import Config, make_parameters

PARAMETER_ORDER = (
    "in_norm", "out_norm", "q", "k", "v", "gate", "out", "dt_proj", "beta",
    "beta_bias", "A_log", "D", "dt_bias", "conv_q", "conv_k", "conv_v",
)


def cache_shape(cfg):
    return (cfg.loops, cfg.heads*cfg.key_dim*cfg.value_dim +
            (cfg.conv_size-1)*cfg.heads*(2*cfg.key_dim+cfg.value_dim))


def parameter_count(cfg):
    d, h, k, v, c = cfg.dim, cfg.heads, cfg.key_dim, cfg.value_dim, cfg.conv_size
    return d+v+2*d*h*k+3*d*h*v+2*d*h+4*h+c*h*(2*k+v)


def make_flat_parameters(cfg, device=None, dtype=None, seed=7):
    values = make_parameters(cfg, seed=seed)
    return torch.tensor([value for name in PARAMETER_ORDER for value in values[name]],
                        device=device, dtype=dtype or torch.float32)


def pack_parameters(params, cfg):
    """Pack canonical parameter tensors, preserving their autograd connections."""
    packed = torch.cat([params[name].reshape(-1) for name in PARAMETER_ORDER])
    if packed.numel() != parameter_count(cfg):
        raise ValueError("parameter shapes do not match the configuration")
    return packed


@lru_cache(maxsize=1)
def load_extension():
    try:
        return importlib.import_module("shared_gdn_cuda._C")
    except ImportError as exc:
        raise RuntimeError(
            "Native CUDA extension is unavailable. On the GPU machine, run "
            "python -m shared_gdn_cuda.torch.build with existing PyTorch/CUDA/setuptools. "
            "No dependency is downloaded automatically."
        ) from exc


def _config(cfg):
    return [cfg.dim, cfg.heads, cfg.key_dim, cfg.value_dim, cfg.loops, cfg.conv_size]


class _NativeGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, params, initial, cfg, chunk_size, state_stride, overlap, cache_weights):
        y, final, hidden, checkpoints = load_extension().forward(
            x, params, initial, _config(cfg), cfg.norm_epsilon,
            chunk_size, state_stride, True, overlap, cache_weights)
        # x/initial are saved too: normal PyTorch version checks catch in-place
        # mutations between forward and backward, even though values were taped.
        ctx.save_for_backward(x, params, initial, hidden, checkpoints)
        ctx.options = (cfg, chunk_size, state_stride, overlap, cache_weights)
        ctx.set_materialize_grads(False)
        return y, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        x, params, initial, hidden, checkpoints = ctx.saved_tensors
        cfg, chunk_size, state_stride, overlap, cache_weights = ctx.options
        if dy is None:
            dy = torch.zeros_like(x)
        if dfinal is None:
            dfinal = torch.zeros_like(initial)
        dx, dp, di = load_extension().backward(
            params, hidden, checkpoints, dy.contiguous(), dfinal.contiguous(),
            _config(cfg), cfg.norm_epsilon, chunk_size, state_stride, overlap, cache_weights)
        return (dx if ctx.needs_input_grad[0] else None,
                dp if ctx.needs_input_grad[1] else None,
                di if ctx.needs_input_grad[2] else None,
                None, None, None, None, None)


def native_forward(x, params, cfg, initial=None, *, chunk_size=64,
                   state_stride=1, overlap=False, cache_weights=False):
    """Return (output[N,D], cache[L,S]); gradients flow through both outputs.

    Initial caches are fixed-size chronological histories with left zero
    padding. Each loop has its own matrix/conv state; weights are shared.
    Use torch.no_grad()/inference_mode() for prefill/decode without a tape.
    chunk_size=1 is one-token decode. Call repeatedly with the returned cache
    to keep requests on device; this API never serializes tensor values to CPU.
    """
    if x.ndim != 2 or x.shape[1] != cfg.dim:
        raise ValueError("x must have shape [tokens, hidden_dim]")
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("native GDN needs CUDA FP32/FP64 tensors (BF16 is not implemented)")
    if params.ndim != 1 or params.numel() != parameter_count(cfg):
        raise ValueError("params must be the canonical flat shared parameter tensor")
    if params.device != x.device or params.dtype != x.dtype:
        raise ValueError("params and x must have identical device/dtype")
    if chunk_size < 1 or state_stride < 1:
        raise ValueError("chunk_size and state_stride must be positive")
    if initial is None:
        initial = torch.zeros(cache_shape(cfg), device=x.device, dtype=x.dtype)
    if tuple(initial.shape) != cache_shape(cfg) or initial.device != x.device or initial.dtype != x.dtype:
        raise ValueError("initial cache must match [loops, state_size], device and dtype")
    x, params, initial = x.contiguous(), params.contiguous(), initial.contiguous()
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, params, initial)):
        return _NativeGDN.apply(x, params, initial, cfg, int(chunk_size), int(state_stride),
                                bool(overlap), bool(cache_weights))
    y, cache, _, _ = load_extension().forward(
        x, params, initial, _config(cfg), cfg.norm_epsilon,
        int(chunk_size), int(state_stride), False, bool(overlap), bool(cache_weights))
    return y, cache


class SharedGDN(torch.nn.Module):
    """One Parameter object shared by all logical loops; cache is caller-owned."""
    def __init__(self, cfg=None, *, device=None, dtype=None, seed=7,
                 chunk_size=64, state_stride=1, overlap=False, cache_weights=False):
        super().__init__()
        self.cfg = cfg or Config()
        self.weight = torch.nn.Parameter(make_flat_parameters(self.cfg, device, dtype, seed))
        self.options = dict(chunk_size=chunk_size, state_stride=state_stride,
                            overlap=overlap, cache_weights=cache_weights)

    def forward(self, x, initial=None, **options):
        return native_forward(x, self.weight, self.cfg, initial, **(self.options | options))

    def decode(self, x, cache=None):
        if x.shape[0] != 1:
            raise ValueError("decode expects exactly one token; batch requests are not implemented")
        return self.forward(x, cache, chunk_size=1)
