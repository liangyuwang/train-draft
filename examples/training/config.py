"""Training configuration loading, validation and the learning-rate schedule.

Model geometry is owned by model.NanoGPTConfig. Runtime choices here belong to
this example; configuration files contain data, never executable Python.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re

from examples.parallel import ParallelConfig, load_role_config
from tierweave.training.policy.offload import OffloadPolicy
from tierweave.training.planning import DEFAULT_BUCKET_TARGET_BYTES, DEFAULT_OPTIMIZER_GROUP_BYTES


def _nonnegative(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _group_name(name):
    if type(name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("Learning-rate group names must be ASCII identifiers")


def optimizer_lr_key(group: str | None) -> str:
    """Control shared by every optimizer bound to this schedule."""
    if group is None:
        return "optimizer.lr"
    _group_name(group)
    return f"optimizer.{group}.lr"


@dataclass(frozen=True)
class OptimizerRule:
    """Overrides for one logical name or pattern. Omitted fields inherit the model recipe."""

    pattern: str
    optimizer: str | None = None
    weight_decay: float | None = None
    muon_unit: str | None = None
    lr_group: str | None = None

    def __post_init__(self):
        if type(self.pattern) is not str or not self.pattern or self.pattern.strip() != self.pattern:
            raise ValueError("Optimizer rule pattern must be a nonempty trimmed string")
        if all(value is None for value in (self.optimizer, self.weight_decay, self.muon_unit, self.lr_group)):
            raise ValueError(f"Optimizer rule {self.pattern!r} needs at least one override")
        if self.optimizer not in (None, "adamw", "muon"):
            raise ValueError("Optimizer rule optimizer must be adamw or muon")
        if self.muon_unit not in (None, "head", "whole"):
            raise ValueError("Optimizer rule muon_unit must be head or whole")
        if self.optimizer == "adamw" and self.muon_unit is not None:
            raise ValueError("An AdamW rule cannot specify muon_unit")
        if self.weight_decay is not None:
            _nonnegative("weight_decay", self.weight_decay)
        if self.lr_group is not None:
            _group_name(self.lr_group)


@dataclass(frozen=True)
class LearningRateSchedule:
    """A named schedule has its own rates and uses the shared update index."""

    learning_rate: float
    lr_schedule: str = "constant"
    min_lr: float = 0.
    warmup_steps: int = 0
    decay_steps: int = 1000

    def __post_init__(self):
        _nonnegative("learning_rate", self.learning_rate)
        _nonnegative("min_lr", self.min_lr)
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr cannot exceed learning_rate")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be constant or cosine")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if type(self.decay_steps) is not int or self.decay_steps < 1:
            raise ValueError("decay_steps must be a positive integer")
        if self.lr_schedule == "cosine" and self.decay_steps <= self.warmup_steps:
            raise ValueError("decay_steps must exceed warmup_steps")


class _Schedules(dict):
    """Read-only mapping compatible with asdict, JSON and distributed object exchange."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("Learning-rate groups are immutable")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly

    def __reduce__(self):
        return type(self), (dict(self),)


def _optimizer_settings(rules, groups):
    if not isinstance(rules, (list, tuple)):
        raise ValueError("optimizer_rules must be an ordered list")
    if not isinstance(groups, Mapping):
        raise ValueError("lr_groups must map names to schedules")
    ordered = tuple(OptimizerRule(**rule) if isinstance(rule, dict) else rule for rule in rules)
    if any(not isinstance(rule, OptimizerRule) for rule in ordered):
        raise ValueError("Each optimizer rule must be an object")
    if len({rule.pattern for rule in ordered}) != len(ordered):
        raise ValueError("Duplicate optimizer rule pattern")
    schedules = {}
    for name, value in groups.items():
        _group_name(name)
        schedule = LearningRateSchedule(**value) if isinstance(value, dict) else value
        if not isinstance(schedule, LearningRateSchedule):
            raise ValueError(f"lr_groups.{name} must be a schedule object")
        schedules[name] = schedule
    used = {rule.lr_group for rule in ordered if rule.lr_group is not None}
    if used - schedules.keys():
        raise ValueError(f"Unknown learning-rate groups {sorted(used - schedules.keys())}")
    if schedules.keys() - used:
        raise ValueError(f"Unused learning-rate groups {sorted(schedules.keys() - used)}")
    return ordered, _Schedules(schedules)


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
    optimizer_rules: tuple[OptimizerRule, ...] = ()
    lr_groups: Mapping[str, LearningRateSchedule] = field(default_factory=dict)

    def __post_init__(self):
        rules, groups = _optimizer_settings(self.optimizer_rules, self.lr_groups)
        object.__setattr__(self, "optimizer_rules", rules)
        object.__setattr__(self, "lr_groups", groups)
        LearningRateSchedule(self.learning_rate, self.lr_schedule, self.min_lr, self.warmup_steps, self.decay_steps)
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
        positive = ("steps", "batch_size", "microbatches", "eval_batches", "max_pinned_mib",
                    "bucket_target_bytes", "optimizer_group_bytes")
        nonnegative = ("seed", "eval_interval", "save_interval", "checkpoint_staging_mib",
                       "optimizer_matrix_batch_bytes")
        for name in (*positive, *nonnegative):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name in positive else 0):
                raise ValueError(f"{name} must be {'positive' if name in positive else 'nonnegative'}")
        choices = {"optimizer": ("adamw", "muon"), "muon_unit": ("head", "whole"),
                   "dtype": ("float32", "bfloat16"),
                   "gradient_reduction_device": ("device", "cpu"),
                   "residency": ("resident", "streamed"), "activation_policy": ("retain", "recompute"),
                   "attention": ("sdpa", "eager", "flash_attn", "flash_attn4"),
                   "checkpoint_mode": ("async", "sync")}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        for name in ("weight_decay", "grad_clip", "beta1", "beta2"):
            _nonnegative(name, getattr(self, name))
        if max(self.beta1, self.beta2) >= 1:
            raise ValueError("Betas must be below one")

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


def learning_rate(config: TrainConfig | LearningRateSchedule, step: int) -> float:
    """Return the learning rate for a zero-based update index."""
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if config.lr_schedule == "constant":
        return float(config.learning_rate)
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if step >= config.decay_steps:
        return float(config.min_lr)
    progress = (step - config.warmup_steps) / (config.decay_steps - config.warmup_steps)
    return config.min_lr + .5 * (1 + math.cos(math.pi * progress)) * (config.learning_rate - config.min_lr)


def optimizer_controls(config: TrainConfig, step: int | None = None) -> dict[str, float]:
    """Bind every schedule to the same update index. Omit it for engine defaults."""
    def rate(schedule):
        return float(schedule.learning_rate) if step is None else learning_rate(schedule, step)

    return {optimizer_lr_key(None): rate(config),
            **{optimizer_lr_key(name): rate(schedule) for name, schedule in config.lr_groups.items()}}


def resume_contract(model, training: TrainConfig, dataset, world_size: int, device: str) -> dict:
    # Storage budgets, persistence controls and the stopping step may change on resume.
    # The store checkpoint descriptor checks the realized buckets and TP task plan.
    settings = asdict(training)
    if not training.optimizer_rules:
        settings.pop("optimizer_rules")
        settings.pop("lr_groups")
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


__all__ = ["TrainConfig", "OptimizerRule", "LearningRateSchedule", "learning_rate",
           "optimizer_lr_key", "optimizer_controls", "resume_contract"]
