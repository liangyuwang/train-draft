"""Closed bindings from experiment IDs to real workloads. Listing never creates a model."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

from tierweave.benchmarking import BenchmarkDefinition, parse_manifest
from tierweave.benchmarking.torch_support import device_metadata, target_device


@dataclass(frozen=True)
class Comparison:
    """One independent reference/candidate comparison, with a fresh baseline for each sweep point."""

    name: str
    workload: str
    arguments: dict
    candidates: tuple[str, ...] | None = None

    @property
    def label(self):
        if "candidate" not in self.arguments:
            return self.name
        left, right = self.arguments["reference"], self.arguments["candidate"]
        key, = (k for k in left if left[k] != right[k])
        return f"{self.name}  {key} {left[key]} -> {right[key]}"


# Pin every supported training control for v1 declarations. Changing a
# target registry default must not silently change the measured workload.
_TRAINING_DEFAULTS = {
    "offload.weight": False,
    "offload.grad": False,
    "precision.grad_storage_dtype": "float32",
    "engine.prefetch_depth": 2,
    "engine.optimizer_window": 2,
    "engine.grad_transfer_window": 2,
}

# A declaration cannot pass arbitrary keywords to a factory. Each row fixes
# the complete workload geometry, including its non-numerical fields.
_SHAPE = {"batch_size", "sequence_length", "hidden_size", "dtype"}
_FIELDS = {
    "training.linear.adamw_step": {"batch_size", "microbatches", "width"},
    "training.gpt.adamw_step": {"batch_size", "microbatches", "hidden_size", "num_layers"},
    "training.gradient_accumulation": {"elements", "contributions"},
    "inference.prefix_reuse": {"branches", "steps", "prompt_length", "page_size"},
    "attention.causal.training": _SHAPE | {"num_heads"},
    "norm.rms": _SHAPE | {"mode"},
}


def _component(kind):
    if kind == "norm.rms":
        from .workloads.rms_norm import rms_norm_candidates, rms_norm_case
        return rms_norm_case, rms_norm_candidates()
    if kind == "attention.causal.training":
        from .workloads.attention import attention_training_candidates, attention_training_case
        return attention_training_case, attention_training_candidates()
    raise ValueError(f"Unknown component workload {kind!r}")


def _expand(spec: BenchmarkDefinition):
    kind, params = spec.workload, dict(spec.parameters)
    if kind not in _FIELDS:
        raise ValueError(f"Unknown workload {kind!r}")
    if set(params) != _FIELDS[kind]:
        raise ValueError(f"{kind} requires exactly {sorted(_FIELDS[kind])}")
    for key, value in params.items():
        if key in ("mode", "dtype"):
            if type(value) is not str:
                raise ValueError(f"{key} must be a string")
        elif type(value) is not int or value < {"branches": 2, "steps": 0}.get(key, 1):
            raise ValueError(f"Invalid integer for {key}")

    if kind in ("training.linear.adamw_step", "training.gpt.adamw_step"):
        from .workloads.training_step import training_step_case
        if spec.variable is None:
            raise ValueError("Training steps require a variable and its baseline")
        if "hidden_size" in params:
            params["width"] = params.pop("hidden_size")
        key = spec.variable
        settings = {**_TRAINING_DEFAULTS, **spec.fixed}
        for value in spec.candidates:
            options = dict(params, workload=kind.split(".")[1],
                           reference={**settings, key: spec.baseline},
                           candidate={**settings, key: value})
            # Resolve registry constraints and effective changes before any
            # member of the sweep allocates a model or starts a timer.
            training_step_case(**options)
            yield Comparison(spec.name, kind, options)
        return

    if spec.variable is not None:
        raise ValueError(f"{kind} requires named implementations")
    if spec.candidates is None and kind not in ("norm.rms", "attention.causal.training"):
        raise ValueError("Only component workloads support registered candidates")
    if kind == "inference.prefix_reuse":
        baseline, allowed = "independent", ("fork",)
    elif kind == "training.gradient_accumulation":
        baseline, allowed = "float32", ("bfloat16",)
    else:
        params["shape"] = tuple(params.pop(k) for k in ("batch_size", "sequence_length", "hidden_size"))
        factory, registered = _component(kind)
        baseline = factory(**params).reference
        allowed = tuple(k for k in registered if k != baseline)
    if spec.baseline != baseline:
        raise ValueError(f"{kind} requires baseline {baseline!r}")
    names = allowed if spec.candidates is None else spec.candidates
    if not names or any(k not in allowed for k in names):
        raise ValueError(f"{kind} candidates must come from {allowed}")
    yield Comparison(spec.name, kind, params, names)


def load_comparisons(path: Path, *, name: str | None = None) -> tuple[Comparison, ...]:
    definitions = parse_manifest(Path(path).read_text(encoding="utf-8"))
    comparisons = []
    for definition in definitions:
        try:
            points = tuple(_expand(definition))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path} [{definition.name}] {error}") from error
        if name is None or definition.name == name:
            comparisons.extend(points)
    if not comparisons:
        raise ValueError(f"Unknown benchmark {name!r} in {path}")
    return tuple(comparisons)


@contextmanager
def open_case(kind, *, candidates=None, **options):
    """Share exactly the same workload factories with the interactive CLI."""
    if kind in ("training.gpt.adamw_step", "training.linear.adamw_step"):
        from .workloads.training_step import training_step_case
        case = training_step_case(**options)
        yield case, (case.variable,)
    elif kind == "training.gradient_accumulation":
        from .workloads.gradient_accumulation import gradient_accumulation_case
        yield gradient_accumulation_case(**options), ("bfloat16",)
    elif kind == "inference.prefix_reuse":
        with _prefix(**options) as case:
            yield case, ("fork",)
    else:
        factory, registered = _component(kind)
        yield factory(**options), registered if candidates is None else candidates


@contextmanager
def _prefix(*, branches, prompt_length, steps, page_size, device, seed, **tolerances):
    import torch
    from tierweave.inference import InferenceEngine, gpt_adapter
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
    from .workloads.inference import prefix_reuse_case

    device = target_device(torch, device)
    config = GPTConfig(vocab_size=64, max_seq_len=prompt_length + steps, num_layers=1,
                       hidden_size=32, num_heads=4, intermediate_size=64, dropout=0.0)
    components = GPTComponents(attention="sdpa")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        model = build_gpt(config, components).float().eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prompt = torch.randint(config.vocab_size, (1, prompt_length), generator=generator, device="cpu")
    continuation = torch.randint(config.vocab_size, (branches, steps), generator=generator, device="cpu")
    pages = branches * math.ceil(config.max_seq_len / page_size)
    with InferenceEngine(gpt_adapter(model), device=device, max_batch_size=branches,
                         max_batch_tokens=branches * prompt_length, page_size=page_size, num_pages=pages) as engine:
        case = prefix_reuse_case(engine, prompt, continuation, **tolerances)
        yield replace(case, conditions={**case.conditions, **device_metadata(torch, device),
                                        "seed": seed, "model": asdict(config), "components": asdict(components),
                                        "initialization_dtype": str(torch.get_default_dtype())})
