"""Bind the LLM examples to a new registry without registering anything globally."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from tierweave.benchmarking import BenchmarkRegistry

from .workloads.attention import attention_training_candidates, attention_training_case
from .workloads.dense_ffn import dense_ffn_candidates, dense_ffn_case
from .workloads.embedding import embedding_candidates, embedding_case
from .workloads.gated_delta import gated_delta_candidates, gated_delta_case
from .workloads.gradient_accumulation import gradient_accumulation_case
from .workloads.inference_stages import decode_candidates, decode_case, kv_cache_case, prefill_case
from .workloads.lm_head import lm_head_candidates, lm_head_case
from .workloads.moe import moe_candidates, moe_case
from .workloads.nanogpt import nanogpt_training_case, prefix_model
from .workloads.optimizer import adamw_case
from .workloads.rms_norm import rms_norm_candidates, rms_norm_case
from .workloads.training_step import training_step_case
from .workloads.transformer_block import transformer_block_case

DEFAULTS = Path(__file__).with_name("defaults.json")
_SHAPE = ("batch_size", "sequence_length", "hidden_size")


def _parameters(point, fields):
    params = dict(point.definition.parameters)
    if set(params) != set(fields):
        raise ValueError(f"Expected exactly {sorted(fields)}")
    for key, value in params.items():
        if key in ("mode", "dtype", "index_dtype", "activation"):
            if type(value) is not str:
                raise ValueError(f"{key} must be a string")
        elif key == "bias":
            if type(value) is not bool:
                raise ValueError("bias must be a boolean")
        elif type(value) is not int or value < {"branches": 2, "steps": 0}.get(key, 1):
            raise ValueError(f"Invalid integer for {key}")
    return params


def build_registry() -> BenchmarkRegistry:
    """Register only this example's factories. Discovery allocates no models."""
    registry = BenchmarkRegistry()

    def named(workload, factory, fields, *, candidate=None, discover=None, baseline=None):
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

        registry.register(workload, build, validate=validate,
                          candidates=discover() if discover is not None else None)

    named("nanogpt.training", nanogpt_training_case, ("batch_size",), candidate="sdpa")
    named("norm.rms", rms_norm_case, (*_SHAPE, "dtype", "mode"), discover=rms_norm_candidates)
    named("attention.causal.training", attention_training_case, (*_SHAPE, "dtype", "num_heads"),
          discover=attention_training_candidates)
    named("attention.gated_delta", gated_delta_case, (*_SHAPE, "dtype", "num_heads", "mode", "bias"),
          discover=gated_delta_candidates)
    named("embedding.learned", embedding_case, (*_SHAPE, "dtype", "mode", "vocab_size", "index_dtype"),
          discover=embedding_candidates)
    named("head.linear", lm_head_case, (*_SHAPE, "dtype", "mode", "vocab_size"), discover=lm_head_candidates)
    for activation in ("gelu", "swiglu"):
        named(f"ffn.dense.{activation}", partial(dense_ffn_case, activation=activation),
              (*_SHAPE, "dtype", "mode", "intermediate_size", "bias"),
              discover=partial(dense_ffn_candidates, activation))
        named(f"ffn.moe.{activation}", partial(moe_case, activation=activation),
              (*_SHAPE, "dtype", "mode", "intermediate_size", "bias", "num_experts", "top_k"),
              discover=partial(moe_candidates, activation))
    named("transformer_block.training", transformer_block_case,
          (*_SHAPE, "dtype", "num_heads", "intermediate_size", "activation", "bias"),
          discover=attention_training_candidates)
    named("training.gradient_accumulation", gradient_accumulation_case, ("elements", "contributions"),
          candidate="bfloat16")
    named("optimizer.adamw", adamw_case, ("matrices", "rows", "columns"), candidate="tierweave_adamw")
    named("inference.prefill", prefill_case, ("batch_size", "prompt_length", "chunk_size", "page_size"),
          candidate="chunked")
    named("inference.decode", decode_case, ("batch_size", "prompt_length", "steps", "page_size"),
          discover=decode_candidates)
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
    return registry
