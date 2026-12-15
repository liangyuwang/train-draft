"""Bind the LLM examples to a new registry without registering anything globally."""
from __future__ import annotations

from pathlib import Path

from tierweave import communication
from tierweave.benchmarking import BenchmarkRegistry, register_benchmarks
from tierweave.benchmarking.modules import operation_candidates
from tierweave.inference import prepare_attention_cache
from tierweave.modeling import gpt
from tierweave.modeling.gpt.components.attention.softmax import CAUSAL_SOFTMAX_OPERATION
from tierweave.training import optimizers

from .workloads.gradient_accumulation import gradient_accumulation_case
from .workloads.handoff import register_handoff
from .workloads.inference_stages import decode_candidates, decode_case, kv_cache_case, prefill_case
from .workloads.nanogpt import nanogpt_training_case, prefix_model
from .workloads.online import register_online
from .workloads.optimizer import adamw_case
from .workloads.overlap import register_overlap
from .workloads.parallel_training import register_parallel_training
from .workloads.training_step import training_step_case
from .workloads.transformer_block import transformer_block_case

DEFAULTS = Path(__file__).with_name("defaults.json")
_SHAPE = ("batch_size", "sequence_length", "hidden_size")


def _parameters(point, fields):
    params = dict(point.definition.parameters)
    if set(params) != set(fields):
        raise ValueError(f"Expected exactly {sorted(fields)}")
    for key, value in params.items():
        if key in ("dtype", "activation"):
            if type(value) is not str:
                raise ValueError(f"{key} must be a string")
        elif key == "bias":
            if type(value) is not bool:
                raise ValueError("bias must be a boolean")
        elif type(value) is not int or value < {"branches": 2, "steps": 0}.get(key, 1):
            raise ValueError(f"Invalid integer for {key}")
    return params


def build_registry() -> BenchmarkRegistry:
    """Combine built-in comparisons and example workloads without allocating models."""
    registry = BenchmarkRegistry()
    register_benchmarks(registry, gpt, resources={"attention.causal.inference": prepare_attention_cache})
    register_benchmarks(registry, optimizers)
    register_benchmarks(registry, communication)

    def named(workload, factory, fields, *, candidate=None, registered=None, baseline=None):
        def build(point, *, seed, device):
            params = _parameters(point, fields)
            if all(key in params for key in _SHAPE):
                params["shape"] = tuple(params.pop(k) for k in _SHAPE)
            return factory(**params, seed=seed, device=device)

        def validate(point):
            spec = point.definition
            if spec.variable is not None:
                raise ValueError(f"{workload} requires named implementations")
            if candidate is not None and spec.candidates != (candidate,):
                raise ValueError(f"Expected candidate {candidate!r}")
            # Context-managed workloads specify the reference up front so listing never opens an engine.
            if baseline is None:
                expected = build(point, seed=0, device="cpu").reference
            else:
                _parameters(point, fields)
                expected = baseline
            if spec.baseline != expected:
                raise ValueError(f"{workload} requires baseline {expected!r}")

        registry.register(workload, build, validate=validate, candidates=registered)

    named("nanogpt.training", nanogpt_training_case, ("batch_size",), candidate="sdpa")
    named("transformer_block.training", transformer_block_case,
          (*_SHAPE, "dtype", "num_heads", "intermediate_size", "activation", "bias"),
          registered=operation_candidates(gpt, "attention", CAUSAL_SOFTMAX_OPERATION, mode="training"))
    named("training.gradient_accumulation", gradient_accumulation_case, ("elements", "contributions"),
          candidate="bfloat16")
    named("optimizer.adamw", adamw_case, ("matrices", "rows", "columns"), candidate="tierweave_adamw")
    named("inference.prefill", prefill_case, ("batch_size", "prompt_length", "chunk_size", "page_size"),
          candidate="chunked")
    named("inference.decode", decode_case, ("batch_size", "prompt_length", "steps", "page_size"),
          registered=decode_candidates())
    named("inference.kv_cache", kv_cache_case,
          ("batch_size", "prompt_length", "steps", "reference_page_size", "candidate_page_size"),
          candidate="candidate")
    named("inference.prefix_reuse", prefix_model, ("branches", "prompt_length", "steps", "page_size"),
          candidate="fork", baseline="independent")

    def training(model, fields):
        def build(point, *, seed, device):
            params = _parameters(point, ("batch_size", "microbatches", *fields))
            if model == "gpt":
                params["width"] = params.pop("hidden_size")
            reference, candidate = point.settings()
            return training_step_case(workload=model, reference=reference, candidate=candidate,
                                      **params, seed=seed, device=device)

        def validate(point):
            if point.definition.variable is None:
                raise ValueError("Training steps require a single configuration variable")
            # Resolve the existing training, precision and offload registries before any timed call.
            build(point, seed=0, device="cpu")

        registry.register(f"training.{model}.adamw_step", build, validate=validate)

    training("gpt", ("hidden_size", "num_layers"))
    training("linear", ("width",))
    register_parallel_training(registry)
    register_online(registry)
    register_handoff(registry)
    register_overlap(registry)
    return registry
