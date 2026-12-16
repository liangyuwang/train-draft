"""nanoGPT optimizer defaults and named overrides on the unpartitioned model."""
from __future__ import annotations

from functools import partial

from tierweave.training import (
    LogicalParameter, OptimizerChoice, OptimizerUnitLayout, RuntimeOptimizerConfig, resolve_optimizer_policy,
)

from .config import TrainConfig, optimizer_lr_key


def _inventory(model):
    paths = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        paths.setdefault(id(parameter), []).append(name)
    for name, parameter in model.named_parameters():
        yield LogicalParameter(name, tuple(parameter.shape), tuple(paths[id(parameter)][1:]))


def model_optimizer_policy(model, config: TrainConfig):
    """Share immutable recipes within one session, retaining scalar types for resume."""
    recipes = {}

    def choose(parameter, *, rule=None):
        name = parameter.name
        matrix = len(parameter.shape) == 2
        # The original recipe includes the two-dimensional MoE router.
        kind = config.optimizer if matrix and name.startswith("blocks.") else "adamw"
        decay = config.weight_decay if len(parameter.shape) >= 2 else 0.
        group = unit = None
        if rule is not None:
            kind = rule.optimizer or kind
            decay = decay if rule.weight_decay is None else rule.weight_decay
            group, unit = rule.lr_group, rule.muon_unit

        layout = None
        attention = name.endswith((".attention.qkv.weight", ".attention.projection.weight"))
        if unit is not None and (kind != "muon" or (unit == "head" and not attention)):
            raise ValueError(f"Invalid optimizer unit {unit!r} for {kind} parameter {name!r}")
        if kind == "muon" and attention and (unit or config.muon_unit) == "head":
            axis = 0 if name.endswith(".qkv.weight") else 1
            layout = OptimizerUnitLayout(axis, model.config.n_embd // model.config.n_head)

        key = kind, type(decay), decay, group
        if key not in recipes:
            schedule = config if group is None else config.lr_groups[group]
            recipes[key] = RuntimeOptimizerConfig(
                kind=kind, lr=schedule.learning_rate, weight_decay=decay,
                beta1=config.beta1, beta2=config.beta2, bindings={"lr": optimizer_lr_key(group)},
            )
        return OptimizerChoice(recipes[key], layout)

    rules = {rule.pattern: partial(choose, rule=rule) for rule in config.optimizer_rules}
    return resolve_optimizer_policy(_inventory(model), rules, default=choose)
