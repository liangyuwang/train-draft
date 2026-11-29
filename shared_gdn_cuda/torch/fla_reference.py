"""Official FLA operators inside the unchanged NVlabs attention shell.

This is not a scalar/PyTorch recurrence masquerading as FLA. Token mixing calls
fla.ops.gated_delta_rule's real chunk/fused_recurrent CUDA operators. The shell
uses PyTorch projections, depthwise shortconv, norms, gates and residual so its
parameter contract is identical to our pinned NVlabs model (including beta
bias, which current fla.layers.GatedDeltaNet does not register).

No dependencies are installed or fetched. Imports are lazy for --help/probes on
machines without PyTorch/FLA. FP32 and BF16 storage are supported, with FP32
recurrent caches. FLA's internal Triton dot precision is not controlled by
torch.allow_tf32 alone; BF16 shell rounding is explicitly reported.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib
import importlib.metadata
import inspect
import math
import os
from pathlib import Path
import subprocess


REVIEWED_UPSTREAM_COMMIT = "7e68f3d9ae3a511884eb82b29d5b4f15ef632e10"
UPSTREAM = "https://github.com/fla-org/flash-linear-attention"
BASELINE_LABEL = "official FLA GDN operators + identical NVlabs attention shell"


def parameter_shapes(cfg):
    """Canonical native layout; matrices are output-major, conv taps oldest first."""
    d, h, k, v, c = cfg.dim, cfg.heads, cfg.key_dim, cfg.value_dim, cfg.conv_size
    qn, vn = h*k, h*v
    return {
        "in_norm": (d,), "out_norm": (v,), "q": (qn, d), "k": (qn, d),
        "v": (vn, d), "gate": (vn, d), "out": (d, vn),
        "dt_proj": (h, d), "beta": (h, d), "beta_bias": (h,),
        "A_log": (h,), "D": (h,), "dt_bias": (h,),
        "conv_q": (qn, c), "conv_k": (qn, c), "conv_v": (vn, c),
    }


def parameter_count(cfg):
    count = 0
    for shape in parameter_shapes(cfg).values():
        size = 1
        for dimension in shape:
            size *= dimension
        count += size
    return count


def state_size(cfg):
    return cfg.heads*cfg.key_dim*cfg.value_dim + (cfg.conv_size-1)*cfg.heads*(2*cfg.key_dim+cfg.value_dim)


def unpack_parameters(params, cfg):
    if params.ndim != 1 or params.numel() != parameter_count(cfg):
        raise ValueError("flat parameter tensor does not match Config")
    result, start = {}, 0
    for name, shape in parameter_shapes(cfg).items():
        count = 1
        for dimension in shape:
            count *= dimension
        result[name] = params[start:start+count].view(shape)
        start += count
    return result


@lru_cache(maxsize=1)
def _dependencies():
    try:
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        fla = importlib.import_module("fla")
        chunk_module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
        recurrent_module = importlib.import_module("fla.ops.gated_delta_rule.fused_recurrent")
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "Official FLA comparison needs an existing PyTorch CUDA + flash-linear-attention "
            "installation. No dependency is installed automatically. Missing import: " + str(error)
        ) from error
    chunk = chunk_module.chunk_gated_delta_rule
    recurrent = recurrent_module.fused_recurrent_gated_delta_rule
    for name, function in (("chunk_gated_delta_rule", chunk), ("fused_recurrent_gated_delta_rule", recurrent)):
        signature = inspect.signature(function)
        required = {"q", "k", "v", "g", "beta", "scale", "initial_state", "output_final_state",
                    "use_qk_l2norm_in_kernel"}
        missing = required.difference(signature.parameters)
        if missing:
            raise RuntimeError("Installed official FLA %s has unsupported signature; missing %s. "
                               "No substitute recurrence will be used." % (name, sorted(missing)))
    return torch, functional, fla, chunk_module, recurrent_module, chunk, recurrent


def _source_details(module):
    location = getattr(module, "__file__", None)
    path = Path(location).resolve() if location else None
    return {"module": module.__name__, "path": str(path) if path else None,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None}


def _git_details(source):
    """Only report a checkout SHA when this installed source is tracked by it."""
    if not source:
        return None
    path = Path(source).resolve()
    try:
        root = Path(subprocess.check_output(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()).resolve()
        relative = str(path.relative_to(root))
        subprocess.check_output(["git", "-C", str(root), "ls-files", "--error-unmatch", relative],
                                text=True, stderr=subprocess.DEVNULL, timeout=5)
        sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"],
                                            text=True, stderr=subprocess.DEVNULL, timeout=5).strip())
        try:
            remote = subprocess.check_output(["git", "-C", str(root), "remote", "get-url", "origin"],
                                             text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except subprocess.SubprocessError:
            remote = None
        return {"checkout": str(root), "sha": sha, "dirty": dirty, "origin": remote}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def fla_precision_contract(dtype="float32"):
    """Describe storage and rounding without importing torch or claiming a GPU run."""
    dtype = str(dtype).removeprefix("torch.")
    if dtype not in ("float32", "bfloat16"):
        raise ValueError("official full-module FLA reference supports float32 or bfloat16")
    mixed = dtype == "bfloat16"
    return {
        "storage_dtype": dtype,
        "input_weight_output_dtype": dtype,
        "recurrent_and_conv_cache_dtype": "float32",
        "norm_conv_gate_arithmetic": "float32",
        "projection_operand_dtype": dtype,
        "projection_output_dtype": dtype,
        "operator_qkv_dtype": dtype,
        "operator_g_beta_dtype": "float32",
        "operator_readout_dtype": dtype,
        "residual": "FP32 add then BF16 loop boundary" if mixed else "FP32 add",
        "native_rounding_differences": [
            "native BF16 projection GEMMs return FP32; torch BF16 linear returns BF16",
            "native keeps normalized Q/K/V and readout FP32; official operator consumes/returns BF16",
            "native Q normalization includes scale in FP32 before the core; FLA applies scale inside its operator",
            "native accumulates shared dW FP32 across loops; autograd returns BF16 leaf gradients once",
        ] if mixed else [],
        "upstream_state_precision": {
            "live_accumulator_and_final_state": "FP32 in reviewed FLA implementation",
            "chunk_boundary_storage": "k.dtype, hence BF16 for BF16 input",
            "state_dot_operands": "live FP32 h is cast to w.dtype in reviewed chunk code",
            "solve": "reviewed chunk triangular block products select TF32 when available",
            "public_global_dot_precision_control": False,
            "torch_tf32_flag_controls_triton": False,
            "sources": [
                UPSTREAM + "/blob/main/fla/ops/common/chunk_delta_h.py",
                UPSTREAM + "/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py",
                UPSTREAM + "/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py",
            ],
        },
        "claim": "same GDN mathematical structure and supplied weights/inputs; internal rounding need not match native",
    }


def fla_metadata(dtype="float32"):
    """JSON-serializable provenance of the actually imported FLA installation."""
    torch, _, fla, cm, rm, chunk, recurrent = _dependencies()
    versions = {}
    for name in ("flash-linear-attention", "fla-core", "fla", "triton"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    sources = [_source_details(cm), _source_details(rm)]
    # Include kernels behind chunk dispatch so the wrapper's hash alone does
    # not conceal a locally edited implementation used by the comparison.
    for name in ("fla.ops.gated_delta_rule.chunk_fwd", "fla.ops.gated_delta_rule.wy_fast",
                 "fla.ops.common.chunk_delta_h", "fla.ops.common.chunk_o"):
        try:
            sources.append(_source_details(importlib.import_module(name)))
        except ImportError:
            sources.append({"module": name, "path": None, "sha256": None})
    return {
        "baseline": BASELINE_LABEL,
        "upstream": UPSTREAM,
        "installed_versions": versions,
        "fla_module_version": getattr(fla, "__version__", None),
        "fla_module_path": getattr(fla, "__file__", None),
        "installed_git": _git_details(sources[0]["path"]),
        "source_files": sources,
        "operator_signatures": {"chunk": str(inspect.signature(chunk)),
                                "fused_recurrent": str(inspect.signature(recurrent))},
        "reviewed_upstream_commit_not_installed_version": REVIEWED_UPSTREAM_COMMIT,
        "torch_version": str(torch.__version__),
        "comparison_dtype": fla_precision_contract(dtype)["storage_dtype"],
        "precision_contract": fla_precision_contract(dtype),
        "torch_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "torch_cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "shell": "PyTorch RMSNorm/projections/causal depthwise conv/SiLU/gates/residual; unchanged NVlabs contract",
        "decode_backward": "not supported by the reviewed official fused_recurrent; decode here is inference only",
        "precision_note": "FLA Triton kernels choose internal dot/solve precision (including TF32 in reviewed source); "
                          "torch.backends.cuda.matmul.allow_tf32 does not control every Triton tl.dot",
        "selected_environment": {key: os.environ[key] for key in
                                 ("FLA_BACKEND", "FLA_GDN_BACKEND", "FLA_INTRACARD_CP", "TRITON_F32_DEFAULT")
                                 if key in os.environ},
    }


def _state_parts(row, cfg):
    h, k, v, history = cfg.heads, cfg.key_dim, cfg.value_dim, cfg.conv_size-1
    recurrent_size = h*k*v
    start = recurrent_size
    histories = []
    for width in (h*k, h*k, h*v):
        histories.append(row[start:start+history*width].view(history, width))
        start += history*width
    return row[:recurrent_size].view(1, h, k, v), histories


def _shortconv(torch, functional, raw, history, weights):
    past = history.shape[0]
    complete = torch.cat((history, raw), dim=0)
    # conv1d is cross-correlation: the last tap multiplies the current token.
    convolved = functional.conv1d(complete.transpose(0, 1).unsqueeze(0),
                                  weights.unsqueeze(1), groups=raw.shape[1])
    activated = functional.silu(convolved.squeeze(0).transpose(0, 1)).contiguous()
    following = complete[-past:] if past else complete[:0]
    return activated, following


@lru_cache(maxsize=8)
def _operator_flags(function, chunk_size, decode):
    # Resolve compatibility once, outside steady-state per-token timing.
    # The cached dictionary contains only flags, never tensors or autograd graphs.
    signature = inspect.signature(function)
    kwargs = {"output_final_state": True, "use_qk_l2norm_in_kernel": False}
    for flag in ("use_beta_sigmoid_in_kernel", "allow_neg_eigval", "use_gate_in_kernel"):
        if flag in signature.parameters:
            kwargs[flag] = False
    if "head_first" in signature.parameters:
        kwargs["head_first"] = False
    if "state_v_first" in signature.parameters:
        kwargs["state_v_first"] = False
    if not decode:
        if "chunk_size" in signature.parameters:
            kwargs["chunk_size"] = chunk_size
        else:
            try:
                body = inspect.getsource(inspect.unwrap(function))
            except (OSError, TypeError):
                body = ""
            if "kwargs.pop('chunk_size'" in body or 'kwargs.pop("chunk_size"' in body:
                kwargs["chunk_size"] = chunk_size
            elif chunk_size != 64:
                raise RuntimeError("Installed FLA does not expose verified chunk_size control; use its default 64")
    return kwargs


def _operator_call(function, q, k, v, g, beta, state, cfg, chunk_size, decode, scale=None):
    actual_scale = cfg.key_dim**-0.5 if scale is None else float(scale)
    result = function(q=q, k=k, v=v, g=g, beta=beta, scale=actual_scale,
                      initial_state=state.contiguous(),
                      **_operator_flags(function, chunk_size, decode))
    if not isinstance(result, (tuple, list)) or len(result) != 2 or result[1] is None:
        raise RuntimeError("Official FLA operator did not return (output, final_state); unsupported installed API")
    if tuple(result[0].shape) != tuple(v.shape) or tuple(result[1].shape) != tuple(state.shape):
        raise RuntimeError("Official FLA output/state layout does not match [B,T,H,V] and [B,H,K,V]")
    if result[0].dtype != q.dtype or result[1].dtype != state.dtype:
        raise RuntimeError("Official FLA must return output in QKV dtype and final cache in the supplied FP32 state dtype")
    return result


def _loop(torch, functional, function, x, weights, cfg, initial, chunk_size, decode):
    n, h, k, v = x.shape[0], cfg.heads, cfg.key_dim, cfg.value_dim
    final = []
    for loop in range(cfg.loops):
        recurrent, histories = _state_parts(initial[loop], cfg)
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["in_norm"]
        raw = [functional.linear(normalized, weights[name]) for name in ("q", "k", "v")]
        projected, next_history = [], []
        for values, history, name in zip(raw, histories, ("conv_q", "conv_k", "conv_v")):
            convolved, following = _shortconv(torch, functional, values, history, weights[name])
            projected.append(convolved)
            next_history.append(following)
        q, key, value = [values.view(1, n, h, dim) for values, dim in zip(projected, (k, k, v))]
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True)+1e-6)).contiguous()
        key = (key * torch.rsqrt(key.square().sum(-1, keepdim=True)+1e-6)).contiguous()
        log_decay = -weights["A_log"].exp() * functional.softplus(
            functional.linear(normalized, weights["dt_proj"])+weights["dt_bias"], beta=1, threshold=20)
        beta = (functional.linear(normalized, weights["beta"])+weights["beta_bias"]).sigmoid()
        readout, last = _operator_call(function, q, key, value.contiguous(),
                                       log_decay.unsqueeze(0).contiguous(), beta.unsqueeze(0).contiguous(),
                                       recurrent, cfg, chunk_size, decode)
        readout = readout.view(n, h, v)
        scaled = readout * torch.rsqrt(readout.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["out_norm"]
        gate = functional.silu(functional.linear(normalized, weights["gate"])).view(n, h, v)
        x = x + functional.linear((scaled*gate).reshape(n, h*v), weights["out"])
        final.append(torch.cat([last.reshape(-1)]+[history.reshape(-1) for history in next_history]))
    return x, torch.stack(final)



def _batch_state_parts(rows, cfg):
    b, h, k, v = rows.shape[0], cfg.heads, cfg.key_dim, cfg.value_dim
    past, start, histories = cfg.conv_size-1, h*k*v, []
    for width in (h*k, h*k, h*v):
        histories.append(rows[:, start:start+past*width].reshape(b, past, width))
        start += past*width
    return rows[:, :h*k*v].reshape(b, h, k, v), histories


def _batch_shortconv(torch, functional, raw, history, weights):
    past = history.shape[1]
    complete = torch.cat((history, raw), dim=1)
    convolved = functional.conv1d(complete.transpose(1, 2), weights.unsqueeze(1),
                                  groups=raw.shape[2])
    activated = functional.silu(convolved.transpose(1, 2)).contiguous()
    following = complete[:, -past:] if past else complete[:, :0]
    return activated, following


def _batch_loop(torch, functional, function, x, weights, cfg, initial, chunk_size, decode):
    # Native B axis in each official operator call, never a Python loop over B.
    b, n, h, k, v = x.shape[0], x.shape[1], cfg.heads, cfg.key_dim, cfg.value_dim
    final = []
    for loop in range(cfg.loops):
        recurrent, histories = _batch_state_parts(initial[loop], cfg)
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["in_norm"]
        raw = [functional.linear(normalized, weights[name]) for name in ("q", "k", "v")]
        projected, next_history = [], []
        for values, history, name in zip(raw, histories, ("conv_q", "conv_k", "conv_v")):
            convolved, following = _batch_shortconv(torch, functional, values, history, weights[name])
            projected.append(convolved); next_history.append(following)
        q, key, value = [values.reshape(b, n, h, dim) for values, dim in zip(projected, (k, k, v))]
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True)+1e-6)).contiguous()
        key = (key * torch.rsqrt(key.square().sum(-1, keepdim=True)+1e-6)).contiguous()
        log_decay = -weights["A_log"].exp() * functional.softplus(
            functional.linear(normalized, weights["dt_proj"])+weights["dt_bias"], beta=1, threshold=20)
        beta = (functional.linear(normalized, weights["beta"])+weights["beta_bias"]).sigmoid()
        readout, last = _operator_call(function, q, key, value.contiguous(),
                                       log_decay.contiguous(), beta.contiguous(),
                                       recurrent, cfg, chunk_size, decode)
        readout = readout.reshape(b, n, h, v)
        scaled = readout * torch.rsqrt(readout.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["out_norm"]
        gate = functional.silu(functional.linear(normalized, weights["gate"])).reshape(b, n, h, v)
        x = x + functional.linear((scaled*gate).reshape(b, n, h*v), weights["out"])
        # Public cache remains the canonical per-loop flat record. The FLA
        # operator's contiguous initial-state packing is included in timing.
        final.append(torch.cat([last.reshape(b, -1)]+[history.reshape(b, -1) for history in next_history],dim=-1))
    return x, torch.stack(final)

def _mixed_loop(torch, functional, function, x, weights, cfg, initial, chunk_size, decode, precision=None):
    """Real BF16 FLA, with explicit FP32 scalar work and BF16 tensor boundaries.

    The native mixed backend keeps projection results/QKV/readout in FP32.
    This baseline deliberately exercises official BF16 kernels, so those extra
    BF16 boundaries are disclosed by fla_precision_contract instead of hidden.
    """
    b, n, h, k, v = x.shape[0], x.shape[1], cfg.heads, cfg.key_dim, cfg.value_dim
    def project(values, name):
        if precision is None:
            return functional.linear(values, weights[name])
        from .fla_schedule_precision import linear_fp32_dweight
        storage, backend = precision
        return linear_fp32_dweight(values, weights[name], storage[name], backend)
    final = []
    for loop in range(cfg.loops):
        recurrent, histories = _batch_state_parts(initial[loop], cfg)
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["in_norm"].float()
        operands = normalized.to(torch.bfloat16)
        raw = [project(operands, name).float() for name in ("q", "k", "v")]
        projected, next_history = [], []
        for values, history, name in zip(raw, histories, ("conv_q", "conv_k", "conv_v")):
            convolved, following = _batch_shortconv(torch, functional, values, history, weights[name].float())
            projected.append(convolved); next_history.append(following)
        q, key, value = [values.reshape(b, n, h, dim) for values, dim in zip(projected, (k, k, v))]
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True)+1e-6)).to(torch.bfloat16).contiguous()
        key = (key * torch.rsqrt(key.square().sum(-1, keepdim=True)+1e-6)).to(torch.bfloat16).contiguous()
        value = value.to(torch.bfloat16).contiguous()
        log_decay = -weights["A_log"].float().exp() * functional.softplus(
            project(operands, "dt_proj").float()+weights["dt_bias"].float(), beta=1, threshold=20)
        beta = (project(operands, "beta").float()+weights["beta_bias"].float()).sigmoid()
        readout, last = _operator_call(function, q, key, value,
                                      log_decay.contiguous(), beta.contiguous(),
                                      recurrent, cfg, chunk_size, decode)
        readout = readout.float().reshape(b, n, h, v)
        scaled = readout * torch.rsqrt(readout.square().mean(-1, keepdim=True)+cfg.norm_epsilon) * weights["out_norm"].float()
        gate = functional.silu(project(operands, "gate").float()).reshape(b, n, h, v)
        mixed = (scaled*gate).reshape(b, n, h*v).to(torch.bfloat16)
        projected_output = project(mixed, "out")
        x = (xf + projected_output.float()).to(torch.bfloat16)
        final.append(torch.cat([last.reshape(b, -1)]+[history.reshape(b, -1) for history in next_history],dim=-1))
    return x, torch.stack(final)


def fla_loop(x, params, cfg, initial=None, mode="chunk", chunk_size=64, *,
             gradient_policy="bf16", weight_storage=None):
    """FP32/BF16 full module: [T,D]/[L,S] or [B,T,D]/[L,B,S].

    gradient_policy='fp32' is the scheduling experiment's explicit common shell:
    forward uses a once-prepared BF16 weight_storage, projection dW and shared
    accumulation use a matching FP32 params leaf. No per-loop weight casts.
    Caller owns immutable matching master/storage values for this workload.
    Default 'bf16' retains all existing baseline behavior.

    BF16 input/weights/output use FP32 caches. See fla_precision_contract for
    the intentional rounding differences from the native mixed backend.

    ``chunk`` executes each logical loop through the official FLA chunk op.
    ``decode`` executes one token at a time with its official fused recurrent
    op, under no_grad/inference_mode; gradients are deliberately not emulated.
    Both preserve all loop-specific matrix and raw-shortconv history states.
    """
    torch, functional, _, _, _, chunk, recurrent = _dependencies()
    if mode not in ("chunk", "decode"):
        raise ValueError("FLA mode must be 'chunk' or 'decode'")
    if chunk_size not in (16, 32, 64):
        raise ValueError("official FLA chunk_size must be 16, 32 or 64")
    if x.ndim not in (2, 3) or x.shape[-1] != cfg.dim:
        raise ValueError("input must be [tokens, dim] or [batch, tokens, dim]")
    batched = x.ndim == 3
    batch, tokens = (x.shape[0], x.shape[1]) if batched else (1, x.shape[0])
    expected_cache = (cfg.loops, batch, state_size(cfg)) if batched else (cfg.loops, state_size(cfg))
    if not x.is_cuda or not params.is_cuda or x.device != params.device:
        raise ValueError("official FLA comparison requires input/parameters on the same CUDA device")
    precision = None
    if gradient_policy not in ('bf16','fp32'):
        raise ValueError('unknown gradient policy')
    if gradient_policy == 'fp32':
        if (x.dtype != torch.bfloat16 or params.dtype != torch.float32 or weight_storage is None or
                weight_storage.dtype != torch.bfloat16 or weight_storage.device != x.device or
                weight_storage.shape != params.shape or weight_storage.requires_grad):
            raise ValueError('FP32 dW policy requires BF16 input/storage, non-grad storage and FP32 master')
        from .fla_schedule_precision import precision_metadata
        precision = (unpack_parameters(weight_storage,cfg),
                     precision_metadata(torch,x.device)['projection_dweight'])
    elif x.dtype not in (torch.float32, torch.bfloat16) or params.dtype != x.dtype:
        raise ValueError("official FLA comparison requires matching FP32 or BF16 input/weights")
    if initial is None:
        initial = x.new_zeros(expected_cache, dtype=torch.float32)
    if tuple(initial.shape) != expected_cache or initial.device != x.device or initial.dtype != torch.float32:
        raise ValueError("initial cache must be FP32 [loops,S] or [loops,batch,S] on the input CUDA device")
    if mode == "decode" and torch.is_grad_enabled():
        raise RuntimeError("official FLA fused recurrent decode is inference only; use torch.no_grad()")
    weights = unpack_parameters(params, cfg)
    if not batch or not tokens:
        return x + params.sum()*0, initial
    if x.dtype == torch.bfloat16:
        # The mixed shell uses an explicit B axis, including legacy 2D input.
        xx, cache = (x, initial) if batched else (x.unsqueeze(0), initial.unsqueeze(1))
        precision_options = {} if precision is None else {"precision":precision}
        if mode == "chunk":
            y, cache = _mixed_loop(torch, functional, chunk, xx, weights, cfg, cache, chunk_size, False, **precision_options)
        else:
            outputs = []
            for token in xx.split(1, dim=1):
                y, cache = _mixed_loop(torch, functional, recurrent, token, weights, cfg, cache, chunk_size, True, **precision_options)
                outputs.append(y)
            y = torch.cat(outputs, dim=1)
        return (y, cache) if batched else (y.squeeze(0), cache.squeeze(1))
    if batched and batch == 1:
        # Preserve the legacy B=1 shell without introducing batch packing.
        y, cache = fla_loop(x[0], params, cfg, initial=initial[:, 0], mode=mode, chunk_size=chunk_size)
        return y.unsqueeze(0), cache.unsqueeze(1)
    execute = _batch_loop if batched else _loop
    if mode == "chunk":
        return execute(torch, functional, chunk, x, weights, cfg, initial, chunk_size, False)
    outputs, cache = [], initial
    token_axis = 1 if batched else 0
    for token in x.split(1, dim=token_axis):
        y, cache = execute(torch, functional, recurrent, token, weights, cfg, cache, chunk_size, True)
        outputs.append(y)
    return torch.cat(outputs, dim=token_axis), cache


def official_rule(q, k, v, g, beta, initial=None, scale=None, mode="chunk", chunk_size=64):
    """Direct official FLA GDN rule, without projections/norms/gates/residual.

    q/k: [B,T,H,K], v: [B,T,H,V], g/beta: [B,T,H], state: [B,H,K,V].
    ``g`` is already log decay and ``beta`` is already the actual write gate.
    No Q/K normalization, sigmoid, or decay preprocessing is performed here.
    FLA's fused recurrent path (mode='decode') has no backward implementation;
    use the official chunk path for training and no_grad for decode benchmarks.
    """
    torch, _, _, _, _, chunk, recurrent = _dependencies()
    if mode not in ("chunk", "decode", "fused_recurrent"):
        raise ValueError("official_rule mode must be 'chunk' or 'decode'/'fused_recurrent'")
    if chunk_size not in (16, 32, 64):
        raise ValueError("official FLA chunk_size must be 16, 32 or 64")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("direct FLA rule expects q/k [B,T,H,K], v [B,T,H,V] with equal head counts")
    if tuple(g.shape) != tuple(q.shape[:3]) or tuple(beta.shape) != tuple(q.shape[:3]):
        raise ValueError("g and beta must have shape [B,T,H]")
    if any(dimension < 1 for dimension in (*q.shape, v.shape[-1])):
        raise ValueError("direct official FLA comparison requires positive B,T,H,K,V dimensions")
    tensors = (q, k, v, g, beta)
    if any(tensor.dtype != torch.float32 or not tensor.is_cuda or tensor.device != q.device for tensor in tensors):
        raise ValueError("direct official FLA comparison requires FP32 tensors on one CUDA device")
    state_shape = (q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    if initial is None:
        initial = q.new_zeros(state_shape)
    if tuple(initial.shape) != state_shape or initial.device != q.device or initial.dtype != torch.float32:
        raise ValueError("initial must be FP32 [B,H,K,V] on the same CUDA device")
    actual_scale = q.shape[-1]**-0.5 if scale is None else float(scale)
    if not math.isfinite(actual_scale):
        raise ValueError("scale must be finite")
    decode = mode != "chunk"
    return _operator_call(recurrent if decode else chunk,
                          *(tensor.contiguous() for tensor in tensors), initial,
                          None, chunk_size, decode, scale=actual_scale)
