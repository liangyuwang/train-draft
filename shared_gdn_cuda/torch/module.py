"""CUDA PyTorch wrapper for the unchanged NVlabs GDN model contract.

Build explicitly with ``python -m shared_gdn_cuda.torch.build``; no dependency is
installed automatically. WeightCacheSession reuses a borrowed PyTorch stream,
cuBLAS handle, transfer streams and scratch tensors. Its scope must include
backward. One-shot calls synchronize on temporary-session teardown; scoped calls
only join transfers onto the current stream. Higher-order gradients, autocast,
concurrent use of one session and CUDA Graph capture are unsupported.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import importlib
import math
import operator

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
_BACKEND_DEFAULTS = dict(
    overlap=False, cache_weights=False, prewarm_weights=False, stage_weights=False,
    gemm="cublas", parallel_recurrence=True, allow_tf32=False, matmul_precision="auto",
    recurrence="auto", wy_chunk_size=32, wy_min_tokens=256,
    wy_precision="fp32", wy_core_precision="bf16x6", parallel_param_grads=True, parallel_shell=False,
    wy_tensor_backward=False, wy_tensor_boundary=False, wy_parallel_solve=False,
    wy_value_tile=0, wy_tensor_warps=1, param_grad_rows=256,
    l2_fraction=0.5, l2_window_bytes=0, l2_offset_bytes=0,
)


def cache_shape(cfg, batch_size=None):
    """Flat per-loop state, with an explicit batch axis only when requested."""
    state = (cfg.heads*cfg.key_dim*cfg.value_dim +
             (cfg.conv_size-1)*cfg.heads*(2*cfg.key_dim+cfg.value_dim))
    if batch_size is None:
        return (cfg.loops, state)
    batch_size = operator.index(batch_size)
    if not 0 <= batch_size <= 2**31-1:
        raise ValueError("batch_size must be a nonnegative int32")
    return (cfg.loops, batch_size, state)


def cache_dtype(activation_dtype):
    """Recurrent AND convolution caches stay FP32 for BF16 activations."""
    return torch.float32 if activation_dtype == torch.bfloat16 else activation_dtype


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
        extension = importlib.import_module("shared_gdn_cuda._C")
    except ImportError as exc:
        raise RuntimeError(
            "Native CUDA extension is unavailable. On the GPU machine, run "
            "python -m shared_gdn_cuda.torch.build with existing PyTorch/CUDA/setuptools. "
            "No dependency is downloaded automatically."
        ) from exc
    if getattr(extension, "binding_api_version", lambda: 0)() != 10:
        raise RuntimeError(
            "The installed native GDN extension is stale. Rebuild with "
            "python -m shared_gdn_cuda.torch.build using existing dependencies."
        )
    return extension


def _config(cfg):
    return [cfg.dim, cfg.heads, cfg.key_dim, cfg.value_dim, cfg.loops, cfg.conv_size]


def _backend_options(values, base=None):
    unknown = values.keys() - _BACKEND_DEFAULTS.keys()
    if unknown:
        raise TypeError("unknown backend options: " + ", ".join(sorted(unknown)))
    options = dict(_BACKEND_DEFAULTS if base is None else base)
    options.update((key, value) for key, value in values.items() if value is not None)
    for key in ("overlap", "cache_weights", "prewarm_weights", "stage_weights",
                "parallel_recurrence", "allow_tf32", "parallel_param_grads", "parallel_shell",
                "wy_tensor_backward", "wy_tensor_boundary", "wy_parallel_solve"):
        options[key] = bool(options[key])
    if options["gemm"] not in ("scalar", "tiled", "cublas"):
        raise ValueError("gemm must be scalar, tiled or cublas")
    if options["allow_tf32"] and options["gemm"] != "cublas":
        raise ValueError("allow_tf32 requires gemm='cublas'")
    if options["matmul_precision"] not in ("auto", "fp32", "tf32", "bf16"):
        raise ValueError("matmul_precision must be auto, fp32, tf32 or bf16")
    if options["allow_tf32"] and options["matmul_precision"] not in ("auto", "tf32"):
        raise ValueError("allow_tf32 conflicts with matmul_precision")
    if options["gemm"] != "cublas" and options["matmul_precision"] not in ("auto", "fp32"):
        raise ValueError("reduced matmul precision requires gemm='cublas'")
    if options["wy_precision"] not in ("fp32", "bf16x6", "bf16"):
        raise ValueError("wy_precision must be fp32, bf16x6 or bf16")
    if options["wy_core_precision"] not in ("bf16x6", "bf16"):
        raise ValueError("wy_core_precision must be bf16x6 or bf16")
    if options["recurrence"] not in ("auto", "recurrent", "wy"):
        raise ValueError("recurrence must be auto, recurrent or wy")
    for key in ("wy_chunk_size", "wy_min_tokens"):
        options[key] = operator.index(options[key])
        if not 1 <= options[key] <= 2**31-1:
            raise ValueError(key + " must be a positive int32")
    if options["wy_chunk_size"] not in (16, 32, 64):
        raise ValueError("wy_chunk_size must be 16, 32 or 64")
    for key, allowed in (("wy_value_tile", (0, 1, 2, 4, 8, 16, 32)),
                         ("wy_tensor_warps", (1, 2, 4)), ("param_grad_rows", (128, 256, 512))):
        options[key] = operator.index(options[key])
        if options[key] not in allowed:
            raise ValueError(key + " must be one of " + str(allowed))
    options["l2_fraction"] = float(options["l2_fraction"])
    if not math.isfinite(options["l2_fraction"]) or not 0 < options["l2_fraction"] <= 1:
        raise ValueError("l2_fraction must be in (0, 1]")
    for key in ("l2_window_bytes", "l2_offset_bytes"):
        options[key] = operator.index(options[key])
        if not 0 <= options[key] <= 2**63-1:
            raise ValueError(key + " must be a nonnegative int64")
    if options["l2_offset_bytes"] % 4:
        raise ValueError("l2_offset_bytes must be 4-byte aligned")
    return options


def _window_schedule(chunk_size, window_size, state_stride):
    """Resolve legacy chunk capacity versus a finite multi-microchunk window."""
    chunk_size, state_stride = operator.index(chunk_size), operator.index(state_stride)
    window_size = operator.index(window_size)
    if not 1 <= chunk_size <= 2**31-1 or not 1 <= state_stride <= 2**31-1:
        raise ValueError("chunk_size and state_stride must be positive int32")
    if not 0 <= window_size <= 2**31-1:
        raise ValueError("window_size must be a nonnegative int32 (0 uses chunk_size)")
    return window_size or chunk_size, state_stride


def _batch_schedule(batch_tile):
    batch_tile = operator.index(batch_tile)
    if not 0 <= batch_tile <= 2**31-1:
        raise ValueError("batch_tile must be a nonnegative int32 (0 processes all samples)")
    return batch_tile


def _parameter_version(params):
    try:
        return params._version
    except RuntimeError:
        # An inference tensor has no version counter. The backend then warms on
        # every call, including after an in-place update inside inference_mode.
        return -1


class WeightCacheSession:
    """Reuse one parameter allocation, execution stream and scratch pool.

    Backend switches are independent: cache_weights sets the L2 access policy,
    prewarm_weights launches real cache reads, stage_weights controls shared
    staging, and gemm selects projections. None guarantees physical residency.
    Unspecified native_forward options inherit this session's options. A session
    is bound to the CUDA stream on which it is created; include its backward and
    decode work in the scope. close() synchronizes once and restores L2 policy.
    Normal optimizer updates invalidate prewarming via PyTorch's version counter.
    """
    def __init__(self, params, **options):
        if (not params.is_cuda or params.ndim != 1 or not params.is_contiguous() or
                params.dtype not in (torch.float32, torch.float64, torch.bfloat16)):
            raise ValueError("a weight session needs contiguous flat CUDA BF16/FP32/FP64 parameters")
        self.options = _backend_options(options)
        if params.dtype == torch.bfloat16 and self.options["allow_tf32"]:
            raise ValueError("BF16 storage uses matmul_precision explicitly; allow_tf32 is a legacy FP32 switch")
        if params.dtype == torch.float64 and (self.options["wy_precision"] != "fp32" or
                                              self.options["wy_tensor_backward"] or self.options["wy_tensor_boundary"]):
            raise ValueError("FP64 tensors require wy_precision=fp32 and disabled WY Tensor Core options (FP64 arithmetic)")
        self.parameters = params  # retain allocation for the whole CUDA lifetime
        self._closed = False
        self._handle = load_extension().WeightSession(params, self.options)

    @property
    def closed(self):
        return self._closed

    def _native_handle(self, params, options):
        if self._closed:
            raise RuntimeError("weight session is closed; include backward inside the session context")
        if options != self.options:
            raise ValueError("backend options differ from this weight session")
        if (params.device != self.parameters.device or params.dtype != self.parameters.dtype or
                params.numel() != self.parameters.numel() or params.data_ptr() != self.parameters.data_ptr()):
            raise ValueError("weight session belongs to a different parameter allocation/device/dtype")
        return self._handle

    def stats(self):
        """Host metadata only; prewarmed_bytes counts enqueued reads, not cache hits."""
        return dict(self._handle.stats())

    def workspace_size(self, cfg, tokens, training, batches=1):
        """Required local workspace ELEMENTS; no tensor allocation or kernels."""
        if self._closed:
            raise RuntimeError("weight session is closed")
        return self._handle.workspace_size(_config(cfg), cfg.norm_epsilon,
                                           operator.index(tokens), bool(training), operator.index(batches))

    def synchronize(self):
        if self._closed:
            raise RuntimeError("weight session is closed")
        self._handle.synchronize()

    def close(self):
        if not self._closed:
            self._handle.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("weight session is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def _session_handle(session, params, options):
    if session is None:
        return None
    if not isinstance(session, WeightCacheSession):
        raise TypeError("session must be a WeightCacheSession")
    return session._native_handle(params, options)


class _NativeGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, params, initial, cfg, chunk_size, state_stride, options, session, batch_tile):
        handle = _session_handle(session, params, options)
        y, final, hidden, checkpoints = load_extension().forward(
            x, params, initial, _config(cfg), cfg.norm_epsilon,
            chunk_size, state_stride, True, options, _parameter_version(params), handle, batch_tile)
        # Version checks cover original inputs even when values were taped. The
        # retained session lets forward/backward share weights, handles and pools.
        ctx.save_for_backward(x, params, initial, hidden, checkpoints)
        ctx.options = (cfg, chunk_size, state_stride, options, session, batch_tile)
        ctx.set_materialize_grads(False)
        return y, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        x, params, initial, hidden, checkpoints = ctx.saved_tensors
        cfg, chunk_size, state_stride, options, session, batch_tile = ctx.options
        if dy is None:
            dy = torch.zeros_like(x)
        if dfinal is None:
            dfinal = torch.zeros_like(initial)
        dx, dp, di = load_extension().backward(
            params, hidden, checkpoints, dy.contiguous(), dfinal.contiguous(),
            _config(cfg), cfg.norm_epsilon, chunk_size, state_stride,
            options, _parameter_version(params), _session_handle(session, params, options), batch_tile)
        # The native loop/group accumulation buffer is FP32 for BF16 weights.
        # Cast exactly once at the autograd leaf boundary; torch .grad follows
        # the parameter dtype. Separate backward calls accumulate in leaf dtype.
        if dp.dtype != params.dtype:
            dp = dp.to(params.dtype)
        return (dx if ctx.needs_input_grad[0] else None,
                dp if ctx.needs_input_grad[1] else None,
                di if ctx.needs_input_grad[2] else None,
                None, None, None, None, None, None)


def native_forward(x, params, cfg, initial=None, *, chunk_size=64, window_size=0, state_stride=1,
                   overlap=None, cache_weights=None, prewarm_weights=None,
                   stage_weights=None, gemm=None, parallel_recurrence=None,
                   allow_tf32=None, matmul_precision=None, l2_fraction=None, l2_window_bytes=None,
                   l2_offset_bytes=None, recurrence=None, wy_chunk_size=None,
                   wy_min_tokens=None, wy_precision=None, wy_core_precision=None, parallel_param_grads=None, parallel_shell=None,
                   wy_value_tile=None, wy_tensor_warps=None, param_grad_rows=None,
                   wy_tensor_backward=None, wy_tensor_boundary=None, wy_parallel_solve=None,
                   session=None, batch_tile=0):
    """Return output shaped like x and per-loop caches, with gradients through both.

    Inputs may be [T,D] with cache [L,S], or [B,T,D] with cache [L,B,S].
    Samples have independent recurrent/convolution states and share parameters;
    parameter gradients sum over all samples. FP32/FP64 B=1 uses the legacy path.
    batch_tile=0 computes all samples together; a positive value bounds the
    active group and its scratch space. Groups are dense and have equal length;
    padding tokens are real tokens, not an implicit mask.

    window_size>0 selects a finite outer window, processed through every loop
    before advancing to the next window; 0 uses legacy chunk_size. WY microchunks
    use the independent wy_chunk_size. state_stride counts outer windows. Every
    window carries the true recurrent/conv caches, so history reaches each loop.

    Without a session, backend defaults are cuBLAS, strict FP32, recurrence=auto
    (WY for windows of at least wy_min_tokens, recurrent for shorter windows),
    no overlap/cache/prewarm/staging, and L2 fraction 0.5. None-valued backend
    options inherit an explicit session. Singleton decode always uses recurrence.
    BF16 x/parameters keep loop outputs, dx and hidden tapes BF16; caches,
    WY/state contractions and factors, and shared dW accumulation stay FP32.
    BF16 GEMM outputs and other internal pointwise arrays stay FP32. This is
    intentionally a higher-precision internal policy than all-BF16 activations.
    matmul_precision controls projections only: auto (BF16 for BF16 storage,
    strict FP32 otherwise), fp32, tf32 or bf16. FP64 always remains FP64.
    wy_precision=bf16x6 opts selected WY local matrix products into six BF16
    Tensor Core products of FP32 residual components; state contractions,
    boundary propagation, triangular solves and accumulation stay FP32 by default.
    wy_precision=bf16 instead rounds each local dot operand once to BF16 and
    uses one MMA per tile, with different rounding from the compensated policy.
    wy_core_precision=bf16x6|bf16 independently selects compensated or direct
    dot arithmetic for the following two stages. It never changes state storage.
    wy_tensor_backward enables Tensor Core state/local gradient products;
    wy_tensor_boundary enables fused boundary products with a fixed
    16-column value tile independent of wy_value_tile. State/adjoints and accumulated
    dW remain FP32. wy_parallel_solve enables cooperative FP32 triangular solves.
    These options are explicit and are not claims of GPU speed or equal rounding.
    parallel_shell enables FP32 warp-cooperative normalization/gating for multi-token
    FP32/BF16 execution; singleton decode and FP64 retain their existing paths.
    parallel_param_grads uses deterministic two-stage FP32 reduction for long
    windows; False retains the serial parameter reduction for comparisons.
    no_grad()/inference_mode() avoids a tape. BF16 parameter .grad is BF16,
    converted once after FP32 accumulation across loops/groups of one call.
    """
    if x.ndim not in (2, 3) or x.shape[-1] != cfg.dim:
        raise ValueError("x must have shape [tokens, hidden_dim] or [batch, tokens, hidden_dim]")
    batched = x.ndim == 3
    expected_cache = cache_shape(cfg, x.shape[0] if batched else None)
    batch_tile = _batch_schedule(batch_tile)
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float64, torch.bfloat16):
        raise ValueError("native GDN needs CUDA BF16/FP32/FP64 tensors")
    if params.ndim != 1 or params.numel() != parameter_count(cfg):
        raise ValueError("params must be the canonical flat shared parameter tensor")
    if params.device != x.device or params.dtype != x.dtype:
        raise ValueError("params and x must have identical device/dtype")
    effective_window, state_stride = _window_schedule(chunk_size, window_size, state_stride)
    if session is not None and not isinstance(session, WeightCacheSession):
        raise TypeError("session must be a WeightCacheSession")
    options = _backend_options(dict(
        overlap=overlap, cache_weights=cache_weights, prewarm_weights=prewarm_weights,
        stage_weights=stage_weights, gemm=gemm, parallel_recurrence=parallel_recurrence,
        allow_tf32=allow_tf32, matmul_precision=matmul_precision, l2_fraction=l2_fraction, l2_window_bytes=l2_window_bytes,
        l2_offset_bytes=l2_offset_bytes, recurrence=recurrence, wy_chunk_size=wy_chunk_size,
        wy_min_tokens=wy_min_tokens, wy_precision=wy_precision, wy_core_precision=wy_core_precision,
        wy_tensor_backward=wy_tensor_backward, wy_tensor_boundary=wy_tensor_boundary, wy_parallel_solve=wy_parallel_solve,
        parallel_param_grads=parallel_param_grads, parallel_shell=parallel_shell, wy_value_tile=wy_value_tile,
        wy_tensor_warps=wy_tensor_warps, param_grad_rows=param_grad_rows), None if session is None else session.options)
    if x.dtype == torch.bfloat16 and options["allow_tf32"]:
        raise ValueError("BF16 storage uses matmul_precision explicitly; allow_tf32 is a legacy FP32 switch")
    if x.dtype == torch.float64 and options["matmul_precision"] not in ("auto", "fp32"):
        raise ValueError("FP64 tensors require auto/fp32 policy and always use FP64 arithmetic")
    if x.dtype == torch.float64 and (options["wy_precision"] != "fp32" or
                                   options["wy_tensor_backward"] or options["wy_tensor_boundary"]):
        raise ValueError("FP64 tensors require wy_precision=fp32 and disabled WY Tensor Core options (FP64 arithmetic)")
    state_dtype = cache_dtype(x.dtype)
    if initial is None:
        initial = torch.zeros(expected_cache, device=x.device, dtype=state_dtype)
    if tuple(initial.shape) != expected_cache or initial.device != x.device or initial.dtype != state_dtype:
        raise ValueError("initial cache must match " + str(expected_cache) + ", device and " + str(state_dtype))
    # Preserve the established singleton launch/scratch path without copying;
    # autograd propagates through these views back to the explicit batch axes.
    mixed_legacy = not batched and x.dtype == torch.bfloat16
    singleton = batched and x.shape[0] == 1 and x.dtype != torch.bfloat16
    if mixed_legacy:
        x, initial = x.unsqueeze(0), initial.unsqueeze(1)
    if singleton:
        x, initial = x.squeeze(0), initial.squeeze(1)
    x, params, initial = x.contiguous(), params.contiguous(), initial.contiguous()
    handle = _session_handle(session, params, options)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, params, initial)):
        y, cache = _NativeGDN.apply(x, params, initial, cfg, effective_window,
                                   state_stride, options, session, batch_tile)
    else:
        y, cache, _, _ = load_extension().forward(
            x, params, initial, _config(cfg), cfg.norm_epsilon,
            effective_window, state_stride, False, options, _parameter_version(params), handle, batch_tile)
    if mixed_legacy:
        return y.squeeze(0), cache.squeeze(1)
    return (y.unsqueeze(0), cache.unsqueeze(1)) if singleton else (y, cache)


class SharedGDN(torch.nn.Module):
    """Shared full hidden-state module; request caches remain caller-owned.

    Default finite windows contain up to 2048 tokens; WY microchunks contain 32.
    Automatic dispatch keeps short windows and singleton decode recurrent.
    window_size=0 restores legacy chunk_size scheduling.
    Cache policy and prewarming are enabled by default. For reuse across calls,
    wrap prefill, loss.backward() and/or decode in ``with model.weight_cache():``.
    A scope restores its L2 policy at exit; residency is always best effort.
    """
    def __init__(self, cfg=None, *, device=None, dtype=None, seed=7,
                 chunk_size=64, window_size=2048, state_stride=1, overlap=False, cache_weights=True,
                 prewarm_weights=True, stage_weights=False, gemm="cublas",
                 parallel_recurrence=True, allow_tf32=False, matmul_precision="auto", l2_fraction=0.5,
                 l2_window_bytes=0, l2_offset_bytes=0, recurrence="auto",
                 wy_chunk_size=32, wy_min_tokens=256, wy_precision="fp32", wy_core_precision="bf16x6",
                 parallel_param_grads=True, parallel_shell=False, wy_value_tile=0, wy_tensor_warps=1,
                 param_grad_rows=256, batch_tile=0, wy_tensor_backward=False,
                 wy_tensor_boundary=False, wy_parallel_solve=False):
        super().__init__()
        self.cfg = cfg or Config()
        self.weight = torch.nn.Parameter(make_flat_parameters(self.cfg, device, dtype, seed))
        self.options = dict(chunk_size=chunk_size, window_size=window_size, state_stride=state_stride,
                            batch_tile=_batch_schedule(batch_tile), **_backend_options(dict(
            overlap=overlap, cache_weights=cache_weights, prewarm_weights=prewarm_weights,
            stage_weights=stage_weights, gemm=gemm, parallel_recurrence=parallel_recurrence,
            allow_tf32=allow_tf32, matmul_precision=matmul_precision, l2_fraction=l2_fraction, l2_window_bytes=l2_window_bytes,
            l2_offset_bytes=l2_offset_bytes, recurrence=recurrence, wy_chunk_size=wy_chunk_size,
            wy_min_tokens=wy_min_tokens, wy_precision=wy_precision, wy_core_precision=wy_core_precision,
            wy_tensor_backward=wy_tensor_backward, wy_tensor_boundary=wy_tensor_boundary, wy_parallel_solve=wy_parallel_solve,
            parallel_param_grads=parallel_param_grads, parallel_shell=parallel_shell, wy_value_tile=wy_value_tile,
            wy_tensor_warps=wy_tensor_warps, param_grad_rows=param_grad_rows)))
        self._weight_session = None

    def autotune(self, x, initial=None, *, phase="prefill", **tuning_options):
        """Calibrate on isolated copies before entering weight_cache().

        Installs one measured plan for this model. The plan records its shape
        and phase; recalibrate for other workloads, or use plan.run() to enforce
        its exact shape contract. A later calibration cannot alter an existing
        autograd graph's saved execution options. Original tensors and .grad
        buffers are never used as tuning destinations.
        """
        if self._weight_session is not None:
            raise RuntimeError("autotune before entering weight_cache(); its backend options are fixed")
        from .autotune import autotune
        plan = autotune(x, self.weight, self.cfg, initial, phase=phase,
                        base_options=self.options, **tuning_options)
        self.options = plan.options
        self.autotune_report = plan.report
        return plan

    def forward(self, x, initial=None, **options):
        options = self.options | options
        options.setdefault("session", self._weight_session)
        return native_forward(x, self.weight, self.cfg, initial, **options)

    @contextmanager
    def weight_cache(self, **options):
        """Keep the same execution/cache scope through forward and backward."""
        if self._weight_session is not None:
            raise RuntimeError("a SharedGDN weight-cache scope is already active")
        original_options = self.options
        base = {key: original_options[key] for key in _BACKEND_DEFAULTS}
        backend_options = _backend_options(options, base)
        scope = WeightCacheSession(self.weight, **backend_options)
        self._weight_session = scope
        self.options = self.options | backend_options
        try:
            yield scope
        finally:
            self._weight_session = None
            self.options = original_options
            scope.close()

    def decode(self, x, cache=None, **options):
        if x.ndim not in (2, 3) or x.shape[-2] != 1:
            raise ValueError("decode expects [1, hidden_dim] or [batch, 1, hidden_dim]")
        return self.forward(x, cache, **(options | {"chunk_size": 1, "window_size": 1}))
