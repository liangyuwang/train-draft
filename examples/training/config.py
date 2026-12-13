"""Training configuration loading, validation and the learning-rate schedule.

Model geometry is owned by model.NanoGPTConfig. Runtime choices here belong to
this example; configuration files contain data, never executable Python.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

from examples.parallel import ParallelConfig, load_role_config
from tierweave.training.policy.offload import OffloadPolicy
from tierweave.training.planning import DEFAULT_BUCKET_TARGET_BYTES, DEFAULT_OPTIMIZER_GROUP_BYTES


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 10
    batch_size: int = 4
    microbatches: int = 2
    optimizer: str = "adamw"
    muon_unit: str = "head"
    learning_rate: float = 6e-4
    weight_decay: float = .1
    beta1: float = .9
    beta2: float = .95
    lr_schedule: str = "cosine"
    warmup_steps: int = 10
    decay_steps: int = 1000
    min_lr: float = 6e-5
    grad_clip: float = 1.
    dtype: str = "float32"
    residency: str = "resident"
    activation_policy: str = "recompute"
    attention: str = "sdpa"
    compile_blocks: bool = False
    compile_backend: str = "inductor"
    compile_optimizer: bool = False
    optimizer_compile_backend: str = "inductor"
    seed: int = 1337
    eval_interval: int = 5
    eval_batches: int = 2
    save_interval: int = 0
    checkpoint_mode: str = "async"
    checkpoint_staging_mib: int = 0
    max_pinned_mib: int = 1024
    bucket_target_bytes: int = DEFAULT_BUCKET_TARGET_BYTES
    optimizer_group_bytes: int = DEFAULT_OPTIMIZER_GROUP_BYTES
    optimizer_matrix_batch_bytes: int = 0
    gradient_reduction_device: str = "device"

    parallel: ParallelConfig | None = None
    offload: tuple[str, ...] | None = None
    block_offload: dict[str, tuple[str, ...]] = field(default_factory=dict)
    optimizer_shard_size: int | None = None

    def __post_init__(self):
        if isinstance(self.parallel, dict):
            object.__setattr__(self, "parallel", ParallelConfig.from_dict(self.parallel))
        if self.parallel is not None and not isinstance(self.parallel, ParallelConfig):
            raise ValueError("parallel must describe the training rank layout")
        if self.optimizer_shard_size is not None and (type(self.optimizer_shard_size) is not int or self.optimizer_shard_size < 1):
            raise ValueError("optimizer_shard_size must be a positive integer")
        if not isinstance(self.block_offload, dict):
            raise ValueError("block_offload must map execution block names to component lists")
        selections = ([] if self.offload is None else [self.offload]) + list(self.block_offload.values())
        for selection in selections:
            OffloadPolicy.from_components(selection)
        if self.offload is not None:
            object.__setattr__(self, "offload", tuple(self.offload))
        object.__setattr__(self, "block_offload", {k: tuple(v) for k, v in self.block_offload.items()})
        for name in ("compile_blocks", "compile_optimizer"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")
        for name in ("compile_backend", "optimizer_compile_backend"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value.strip() != value:
                raise ValueError(f"{name} must be a nonempty backend name")
        positive = ("steps", "batch_size", "microbatches", "decay_steps", "eval_batches", "max_pinned_mib",
                    "bucket_target_bytes", "optimizer_group_bytes")
        nonnegative = ("warmup_steps", "seed", "eval_interval", "save_interval", "checkpoint_staging_mib",
                       "optimizer_matrix_batch_bytes")
        for name in (*positive, *nonnegative):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name in positive else 0):
                raise ValueError(f"{name} must be {'positive' if name in positive else 'nonnegative'}")
        choices = {"optimizer": ("adamw", "muon"), "muon_unit": ("head", "whole"),
                   "lr_schedule": ("constant", "cosine"), "dtype": ("float32", "bfloat16"),
                   "gradient_reduction_device": ("device", "cpu"),
                   "residency": ("resident", "streamed"), "activation_policy": ("retain", "recompute"),
                   "attention": ("sdpa", "eager", "flash_attn", "flash_attn4"),
                   "checkpoint_mode": ("async", "sync")}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        for name in ("learning_rate", "min_lr", "weight_decay", "grad_clip", "beta1", "beta2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if max(self.beta1, self.beta2) >= 1 or self.min_lr > self.learning_rate:
            raise ValueError("Betas must be below one and min_lr cannot exceed learning_rate")
        if self.lr_schedule == "cosine" and self.decay_steps <= self.warmup_steps:
            raise ValueError("decay_steps must exceed warmup_steps")

    def placement(self, parameter_key, *, block=None):
        if block is None:
            block = ".".join(parameter_key.split(".")[:2]) if parameter_key.startswith("blocks.") else parameter_key.split(".")[0]
        selection = self.block_offload.get(block, self.offload)
        if selection is None:
            policy = OffloadPolicy(weight=self.residency == "streamed")
        else:
            policy = OffloadPolicy.from_components(selection)
        return dict(residency="streamed" if policy.weight else "resident",
                    gradient_residency="cpu" if policy.grad else "device",
                    master_weight_residency="cpu" if policy.master_weight else "device",
                    optimizer_state_residency="cpu" if policy.optim_state else "device",
                    gradient_reduction_device="cpu" if policy.grad else self.gradient_reduction_device)

    @classmethod
    def from_json(cls, path: str | Path, **overrides) -> TrainConfig:
        """Read training fields and validate after applying CLI overrides."""
        values = load_role_config(path, "training")
        return cls(**{**values, **overrides})


def learning_rate(config: TrainConfig, step: int) -> float:
    """Zero-based update index; first warmup update already has a positive LR."""
    if config.lr_schedule == "constant":
        return config.learning_rate
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if step >= config.decay_steps:
        return config.min_lr
    progress = (step - config.warmup_steps) / (config.decay_steps - config.warmup_steps)
    return config.min_lr + .5 * (1 + math.cos(math.pi * progress)) * (config.learning_rate - config.min_lr)


def resume_contract(model, training: TrainConfig, dataset, world_size: int, device: str) -> dict:
    # Storage budgets, persistence controls and the stopping step may change on resume.
    # The store checkpoint descriptor checks the realized buckets and TP task plan.
    settings = asdict(training)
    if training.gradient_reduction_device == "device":
        settings.pop("gradient_reduction_device")
    for name in ("parallel", "offload", "block_offload", "optimizer_shard_size"):
        if settings[name] is None or settings[name] == {}:
            settings.pop(name)
    for name in ("steps", "eval_interval", "eval_batches", "save_interval", "max_pinned_mib",
                 "checkpoint_mode", "checkpoint_staging_mib", "optimizer_matrix_batch_bytes",
                 "bucket_target_bytes", "optimizer_group_bytes"):
        settings.pop(name)
    geometry = asdict(model)
    if model.num_experts == 0:
        # Keep the existing dense-model resume signature for saved training runs.
        geometry.pop("num_experts")
        geometry.pop("top_k")
    return json.loads(json.dumps({"model": geometry, "training": settings,
        "dataset": dataset.signature, "world_size": world_size, "device_type": device.split(":")[0]}))


__all__ = ["TrainConfig", "learning_rate", "resume_contract"]
