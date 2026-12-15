"""Bind the LLM examples to a new registry without registering anything globally."""
from __future__ import annotations

from pathlib import Path

from tierweave.benchmarking import BenchmarkRegistry

from .workloads.attention import attention_training_candidates, attention_training_case
from .workloads.gradient_accumulation import gradient_accumulation_case
from .workloads.nanogpt import nanogpt_training_case, prefix_model
from .workloads.rms_norm import rms_norm_candidates, rms_norm_case
from .workloads.training_step import training_step_case

DEFAULTS = Path(__file__).with_name("defaults.json")
_SHAPE = ("batch_size", "sequence_length", "hidden_size")


def _parameters(point, fields):
    params = dict(point.definition.parameters)
    if set(params) != set(fields):
        raise ValueError(f"Expected exactly {sorted(fields)}")
    for key, value in params.items():
        if key in ("mode", "dtype"):
            if type(value) is not str:
                raise ValueError(f"{key} must be a string")
        elif type(value) is not int or value < {"branches": 2, "steps": 0}.get(key, 1):
            raise ValueError(f"Invalid integer for {key}")
    return params


def build_registry() -> BenchmarkRegistry:
    """Register only this example's factories. Discovery allocates no models."""
    registry = BenchmarkRegistry()

    def named(workload, factory, fields, *, candidate=None, discover=None, baseline=None):
        def build(point, *, seed, device):
            params = _parameters(point, fields)
            if discover is not None:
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
    named("training.gradient_accumulation", gradient_accumulation_case, ("elements", "contributions"),
          candidate="bfloat16")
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
