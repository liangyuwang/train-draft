"""Scheduling-only experiment using the installed official FLA GDN core.

All execution orders call the same full one-loop attention module with the same
flat parameter tensor. This module does not load the native CUDA extension and
makes no claim that PyTorch allocations reside in SRAM/L2. Windowing preserves
causal matrix/shortconv state and its complete autograd graph, not detached TBPTT.

``loop_major_windowed`` is the matched-call-shape control for ``window_major``.
Comparing the latter with ``loop_major`` also changes operator call sizes and
checkpoint granularity, so that comparison alone cannot isolate schedule order.
"""
from __future__ import annotations

from dataclasses import replace
import importlib

from .fla_reference import fla_loop, parameter_count, state_size

SCHEDULES = ("loop_major", "loop_major_windowed", "window_major")
CHECKPOINT_MODES = ("none", "module")


def _positive_integer(value, name, *, allow_zero=False):
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(name + (" must be a nonnegative integer" if allow_zero
                                 else " must be a positive integer"))


def _validate_options(cfg, length, window_size, schedule, checkpoint_mode, chunk_size):
    _positive_integer(cfg.loops, "cfg.loops")
    _positive_integer(length, "length", allow_zero=True)
    _positive_integer(window_size, "window_size")
    if schedule not in SCHEDULES:
        raise ValueError("schedule must be one of " + repr(SCHEDULES))
    if checkpoint_mode not in CHECKPOINT_MODES:
        raise ValueError("checkpoint_mode must be one of " + repr(CHECKPOINT_MODES))
    if isinstance(chunk_size, bool) or chunk_size not in (16, 32, 64):
        raise ValueError("official FLA chunk_size must be 16, 32 or 64")


def schedule_plan(cfg, length, window_size=2048, schedule="loop_major",
                  checkpoint_mode="none", *, chunk_size=64):
    """JSON-ready plan without importing torch/FLA or allocating any tensors.

    Counts are per nonempty batch; empty batches dispatch zero units. Checkpoint
    counts describe a grad-enabled call. Under no_grad, checkpoints are bypassed.
    ``chunk_aligned_windows`` warns when window cuts also change FLA chunk cuts;
    arbitrary window sizes remain supported for correctness/tail testing.
    """
    _validate_options(cfg, length, window_size, schedule, checkpoint_mode, chunk_size)
    width = length if schedule == "loop_major" else window_size
    windows = [(start, min(start + width, length))
               for start in range(0, length, max(width, 1))]
    calls = cfg.loops * len(windows)
    return {
        "schedule": schedule,
        "length": length,
        "loops": cfg.loops,
        "requested_window_size": window_size,
        "effective_window_size": width,
        "windows": [[start, stop] for start, stop in windows],
        "windows_per_loop": len(windows),
        "unit_calls": calls,
        "unit_token_lengths": [stop - start for start, stop in windows],
        "unit_order": "window_then_loop" if schedule == "window_major" else "loop_then_window",
        "chunk_size": chunk_size,
        "chunk_aligned_windows": all(start % chunk_size == 0 for start, _ in windows),
        "checkpoint_mode": checkpoint_mode,
        "checkpoint_unit": "one_loop_full_sequence" if schedule == "loop_major" else "one_loop_one_window",
        "checkpoint_calls_if_grad_enabled": calls if checkpoint_mode == "module" else 0,
        "checkpoint_use_reentrant": False if checkpoint_mode == "module" else None,
        "checkpoint_early_stop": False if checkpoint_mode == "module" else None,
        "state_elements_per_batch": cfg.loops * state_size(cfg),
        "state_dtype": "float32",
        "shared_parameters": "same_tensor_all_units",
        "state_gradients": "connected_across_all_windows",
        "native_extension": False,
        "input_packing": "contiguous_per_unit_on_demand",
        "output_assembly": "one_final_concatenation_for_windowed_orders",
    }


def _runtime():
    # Kept lazy so plans/help/host tests require neither torch nor FLA installed.
    return importlib.import_module("torch")


def _checkpoint_api():
    checkpoint_module = importlib.import_module("torch.utils.checkpoint")
    try:
        return checkpoint_module.checkpoint, checkpoint_module.set_checkpoint_early_stop
    except AttributeError as error:
        raise RuntimeError("module checkpointing requires installed PyTorch with "
                           "non-reentrant checkpoint and set_checkpoint_early_stop") from error


def fla_schedule(x, params, cfg, initial=None, *, schedule="loop_major", window_size=2048,
                 checkpoint_mode="none", chunk_size=64, gradient_policy="bf16", weight_storage=None):
    """Run [T,D] or [B,T,D] through shared full GDN loops, returning (y, cache).

    Cache is FP32 [L,S] or [L,B,S], exactly as in ``fla_reference.fla_loop``.
    Each logical loop owns a distinct cache; every unit consumes/returns that
    loop's cache without any detach, copy-to-host, state reset, or tensor mutation.
    The final cache participates in autograd too (including initial-state VJPs).

    ``module`` uses one non-reentrant checkpoint per unit and disables early-stop
    recomputation, for a comparable complete-module replay contract. The two
    windowed orders share exactly the same unit shapes and checkpoint boundaries.
    The full-sequence baseline deliberately has larger units. In inference under
    ``torch.no_grad``/``inference_mode`` checkpoint creation is bypassed.

    This is the official chunk operator for both prefill and training. It is not
    FLA's inference-only fused recurrent decode operator.
    """
    if x.ndim not in (2, 3) or x.shape[-1] != cfg.dim:
        raise ValueError("input must be [tokens, dim] or [batch, tokens, dim]")
    batched = x.ndim == 3
    axis = 1 if batched else 0
    length = x.shape[axis]
    _validate_options(cfg, length, window_size, schedule, checkpoint_mode, chunk_size)
    torch = _runtime()
    if not x.is_cuda or not params.is_cuda or x.device != params.device:
        raise ValueError("FLA schedules require input/parameters on the same CUDA device")
    if gradient_policy == 'fp32':
        if (x.dtype != torch.bfloat16 or params.dtype != torch.float32 or weight_storage is None or
                weight_storage.dtype != torch.bfloat16 or weight_storage.shape != params.shape or
                weight_storage.device != x.device or weight_storage.requires_grad):
            raise ValueError('FP32 gradient policy requires matching FP32 master and fixed BF16 storage')
    elif gradient_policy != 'bf16' or x.dtype not in (torch.float32,torch.bfloat16) or params.dtype != x.dtype:
        raise ValueError("FLA schedules require a supported gradient policy and matching storage")
    if params.ndim != 1 or params.numel() != parameter_count(cfg):
        raise ValueError("flat parameter shape does not match configuration")
    batch = x.shape[0] if batched else 1
    expected_cache = ((cfg.loops, batch, state_size(cfg)) if batched
                      else (cfg.loops, state_size(cfg)))
    if initial is None:
        initial = x.new_zeros(expected_cache, dtype=torch.float32)
    if (tuple(initial.shape) != expected_cache or initial.device != x.device
            or initial.dtype != torch.float32):
        raise ValueError("initial cache must be FP32 [loops,S] or [loops,batch,S] on the input device")
    if not batch or not length:
        return x + params.sum() * 0, initial

    one_cfg = replace(cfg, loops=1)
    states = [initial[loop] for loop in range(cfg.loops)]
    checkpoint = early_stop = None
    if checkpoint_mode == "module" and torch.is_grad_enabled():
        checkpoint, early_stop = _checkpoint_api()

    precision_options = (dict(gradient_policy=gradient_policy,weight_storage=weight_storage)
                         if gradient_policy == 'fp32' else {})
    storage_version = weight_storage._version if gradient_policy == 'fp32' else None
    # The replay closure captures immutable configuration only. In particular it
    # never reads the mutable states/windows lists during a backward recompute.
    def one_loop(tokens, shared_params, entry_state):
        if storage_version is not None and weight_storage._version != storage_version:
            raise RuntimeError('BF16 shared weight storage changed before execution/checkpoint replay')
        output, last = fla_loop(tokens, shared_params, one_cfg, entry_state.unsqueeze(0),
                                mode="chunk", chunk_size=chunk_size, **precision_options)
        return output, last[0]

    def unit(tokens, entry_state):
        tokens = tokens.contiguous()
        if checkpoint is None:
            return one_loop(tokens, params, entry_state)
        with early_stop(False):
            return checkpoint(one_loop, tokens, params, entry_state, use_reentrant=False)

    if schedule == "loop_major":
        output = x
        for loop in range(cfg.loops):
            output, states[loop] = unit(output, states[loop])
    else:
        # Both controls pack windows on demand and concatenate only the
        # final outputs. No extra full-sequence copy between loop levels obscures
        # the scheduling comparison. Autograd retains what each unit needs.
        windows = [x.narrow(axis, start, min(window_size, length - start))
                   for start in range(0, length, window_size)]
        if schedule == "loop_major_windowed":
            for loop in range(cfg.loops):
                for window in range(len(windows)):
                    windows[window], states[loop] = unit(windows[window], states[loop])
        else:
            for window in range(len(windows)):
                for loop in range(cfg.loops):
                    windows[window], states[loop] = unit(windows[window], states[loop])
        output = torch.cat(windows, dim=axis)
    return output, torch.stack(states, dim=0)
