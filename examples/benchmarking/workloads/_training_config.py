"""Validate the supported subset of training controls before allocating a workload."""
from __future__ import annotations

from tierweave.configuration import ConfigRegistry, EffectSpec, OptionSpec
from tierweave.training import get_offload_registry, get_precision_registry, get_training_registry


_SHORTCUTS = {
    "offload.weight": (False, True),
    "offload.grad": (False, True),
    "precision.grad_storage_dtype": ("float32", "bfloat16"),
}
WINDOWS = ("engine.prefetch_depth", "engine.optimizer_window", "engine.grad_transfer_window")
# gpt_invocations takes this argument directly. It is not an EngineConfig field.
_ACTIVATION = OptionSpec(
    "block.activation_policy", str, "recompute", choices=("retain", "recompute"),
    description="Select the same activation policy for every invocation in the measured step.",
    effects=(EffectSpec("memory", "changes", "Retaining the graph keeps forward tensors and weight readers alive."),
             EffectSpec("performance", "changes", "Recomputation replays the forward during backward.")),
)
_GPT_SETTINGS = {"offload.master_weight", "offload.optim_state", "precision.weight_dtype"}
_SUPPORTED = {*_SHORTCUTS, *WINDOWS, _ACTIVATION.name, *_GPT_SETTINGS}
# Use the original schemas, including all defaults needed by their constraints.
_OWNERS = (get_training_registry(), get_offload_registry(), get_precision_registry())
_OPTIONS = ConfigRegistry(
    tuple(option for owner in _OWNERS for option in owner.options.values()) + (_ACTIVATION,),
    tuple(constraint for owner in _OWNERS for constraint in owner.constraints),
    name="tierweave.training.step_comparison",
).freeze()


def compare_settings(workload, option, reference, candidate):
    if candidate is None:
        if reference is not None:
            raise ValueError("reference requires a candidate configuration")
        option = "offload.weight" if option is None else option
        if not isinstance(option, str) or option not in _SHORTCUTS:
            raise ValueError(f"Unknown training step shortcut {option!r}")
        before, after = _SHORTCUTS[option]
        reference, candidate = {option: before}, {option: after}
    elif option is not None:
        raise ValueError("Use either an option shortcut or explicit configurations")
    variable = option or "configuration"
    report = _OPTIONS.describe_changes({} if reference is None else reference, candidate)
    supported = _SUPPORTED if workload == "gpt" else _SUPPORTED - _GPT_SETTINGS
    sides = {}
    for key, name in (("reference", "baseline"), ("candidate", variable)):
        side = report[key]
        if not side["valid"]:
            errors = [issue["message"] for issue in side["issues"] if issue["severity"] == "error"]
            raise ValueError(f"Invalid {key}: " + ", ".join(errors))
        unsupported = {k for k, origin in side["origins"].items() if origin == "explicit"} - supported
        if unsupported:
            raise ValueError(f"Unsupported {key} settings for this workload: {sorted(unsupported)}")
        values = {k: side["resolved"][k] for k in sorted(_SUPPORTED)}
        # The fixture supplies FP32 parameter metadata when the policy inherits.
        values["precision.grad_storage_dtype"] = values["precision.grad_storage_dtype"] or "float32"
        values["precision.weight_dtype"] = values["precision.weight_dtype"] or "float32"
        if values["precision.weight_dtype"] not in ("float32", "bfloat16"):
            raise ValueError(f"{key}: compute weights must be FP32 or BF16")
        if values["precision.grad_storage_dtype"] == "bfloat16" and values["offload.grad"]:
            raise ValueError(f"{key}: CPU gradient accumulation requires FP32")
        sides[name] = values
    left, right = sides["baseline"], sides[variable]
    report["effective_changes"] = [key for key in left if left[key] != right[key]]
    if not report["effective_changes"]:
        raise ValueError("The two configurations resolve to identical workload settings")
    if ("engine.grad_transfer_window" in report["effective_changes"]
            and not (left["offload.grad"] or right["offload.grad"])):
        raise ValueError("Changing grad_transfer_window requires CPU gradient accumulation on at least one side")
    return variable, report, sides
