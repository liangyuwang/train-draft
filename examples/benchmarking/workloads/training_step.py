"""Compare complete local training steps on a common model, data and starting state."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import math
from typing import Any

from ..references.adamw import adamw_reference, gpt_workload, linear_workload
from ._training_config import WINDOWS, compare_settings
from tierweave.core.comparison import parameter_rate
from ._metrics import gpt_metrics
from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkUnavailable, PreparedBenchmark, compare_tensors,
)
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device
from tierweave.core import GroupSpec
from tierweave.modeling.gpt import GPTConfig
from tierweave.runtime import ExecutionResult, Executor, TorchBackend
from tierweave.training import (
    BlockConfig, EngineConfig, OffloadPolicy, OptimizerConfig, ParameterLayoutSpec, ParameterSpec,
    ParameterStore, PrecisionPolicy, StepResult, TrainingEngine, apply_block_config, get_optimizer,
)
from tierweave.training.adapters import collect_parameter_layouts, gpt_invocations
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.buffers import buffer_slot_bytes


class _StepExecutor(Executor):
    """Observe the immutable plans actually submitted, without retaining step bindings."""

    plan = None

    def run(self, graph, **options):
        result = super().run(graph, **options)
        current = graph.execution_plan()
        self.reused = current is self.plan
        self.plan = current
        return result


def _layout(initial, calls, config, settings):
    group = GroupSpec("world", "dp", (0,))
    uses = {call.id: call.block.parameter_keys for call in calls}
    ready = {key: len(calls) - i - 1 for i, keys in enumerate(uses.values()) for key in keys}
    optimizer = get_optimizer(config)
    layouts = [ParameterLayoutSpec(key, tuple(value.shape), 0, group.name, ready_order=ready[key],
                                   state_names=optimizer.plan(tuple(value.shape), config).state_names)
               for key, value in initial.items()]
    policy = BlockConfig(
        offload=OffloadPolicy(weight=settings["offload.weight"], grad=settings["offload.grad"],
                              master_weight=settings["offload.master_weight"],
                              optim_state=settings["offload.optim_state"]),
        precision=PrecisionPolicy(weight_dtype=settings["precision.weight_dtype"],
                                  grad_storage_dtype=settings["precision.grad_storage_dtype"]),
    )
    applied = apply_block_config(layouts, {key: ParameterSpec(key, optimizer=config) for key in initial},
                                 uses, {}, default=policy)
    plan = plan_bucket_layout(applied.parameters, (group,), rank_stages={0: 0}, rank_hosts={0: 0},
                              bucket_target_bytes=4096, parameter_layouts=collect_parameter_layouts(calls))
    return applied, plan


def _plan_evidence(engine, metadata):
    # Empty staging groups retain a count in slot_layouts. A change to that
    # count alone does not show a change in admitted capacity.
    slots = {}
    for location, groups in zip(("host", "device"), engine.slot_layouts(), strict=True):
        for name, (sizes, count) in groups.items():
            size = buffer_slot_bytes({name: (sizes, 1)})
            if size:
                slots[f"{location}.{name}"] = {"bytes_per_slot": size, "count": count}
    plan = engine.executor.plan
    metadata.update(staging_slots=slots, tasks=len(plan.order),
                    completion_edges=sum(map(len, plan.dependencies.values())),
                    launch_edges=sum(map(len, plan.launch_dependencies.values())))
    # Keep dependency identities for the comparison, without serializing the
    # bound graph or relying on a difference in the total edge count.
    return plan.dependencies, plan.launch_dependencies


def _cpu_adamw(settings):
    return settings["offload.master_weight"] and settings["offload.optim_state"]


def _required(settings, keys, calls, buckets):
    counts = {key: {"version": 2, "master_version": 2, "optimizer_step": 2} for key in keys}
    recompute = settings["block.activation_policy"] == "recompute"
    return {"version": 2, "update_counts": counts, "plan_reused": True,
            "backward_weight_loads": calls if recompute else 0,
            "weight_stages": 2 * calls if settings["offload.weight"] and recompute else 0,
            "retained_weight_stages": int(settings["offload.weight"] and not recompute),
            "component_updates": 0 if _cpu_adamw(settings) else buckets,
            "cpu_gradient_batches": calls if settings["offload.grad"] else 0,
            "windows": {key: settings[key] for key in WINDOWS}}


def _execution_evidence(engine, result, block_count):
    stages = tuple(f"/{phase}{i}/stage" for i in range(block_count) for phase in ("f", "b"))
    # Retained backwards reuse the forward lease. Recomputed blocks acquire a
    # new reader even when all weights are resident and no transfer occurs.
    loads = tuple(f"/b{i}/load" for i in range(block_count))
    tasks = [span.task_id for span in result.execution.spans]
    counts = {key: {"version": entry.version, "master_version": entry.master_version,
                    "optimizer_step": entry.optimizer_step}
              for key, entry in engine.store.entries.items()}
    return {"version": result.version, "update_counts": counts, "plan_reused": engine.executor.reused,
            "backward_weight_loads": sum(task.endswith(loads) for task in tasks),
            "weight_stages": sum(task.endswith(stages) for task in tasks),
            "retained_weight_stages": sum(task.endswith("retained_weights/stage") for task in tasks),
            "component_updates": sum(task.endswith("/component_apply") for task in tasks),
            "cpu_gradient_batches": sum(task.endswith("/gradient_accumulate") for task in tasks),
            "windows": {k: getattr(engine.config, k.removeprefix("engine.")) for k in WINDOWS}}


def _validate_storage(torch, store, settings, weight_dtype, grad_dtype):
    # CPU trials use host tensors for both logical locations. Check the policy
    # and actual devices separately so an ignored placement still fails.
    for entry in store.entries.values():
        if (entry.backing.dtype != weight_dtype
                or entry.gpu_weight is not None and entry.gpu_weight.dtype != weight_dtype):
            raise RuntimeError("Incorrect compute weight storage dtype")
        for option, residency, tensors, dtype in (
            ("offload.grad", entry.spec.gradient_residency, (entry.gradient,), grad_dtype),
            ("offload.master_weight", entry.spec.master_weight_residency, (entry.master,), torch.float32),
            ("offload.optim_state", entry.spec.optimizer_state_residency,
             entry.optimizer_state.values(), torch.float32),
        ):
            location = torch.device("cpu") if settings[option] else store.device
            if residency != ("cpu" if settings[option] else "device") or any(
                    value.device != location or value.dtype != dtype for value in tensors):
                raise RuntimeError(f"Incorrect placement or dtype for {option}")


def _observe(torch, store, result, start, metadata):
    """Read through the live publication lease. Copy views before retiring their arenas."""
    store.weights.require_drained()
    values = {**start, "loss": torch.tensor(result.local_loss, dtype=torch.float64, device="cpu")}
    with store.weights.export_weights(store.entries, result.version) as published:
        for key, tensor in published.items():
            values[f"{key}.published"] = tensor.detach().to("cpu", copy=True)
    sizes, devices, arenas = _storage(store, values)
    metadata.update(tensor_bytes=sizes, tensor_devices=devices, arena_bytes=arenas)
    return values


def _storage(store, values=None):
    sizes = {"backing": 0, "resident": 0}
    devices = {}
    for key, entry in store.entries.items():
        devices[key] = {"backing": str(entry.backing.device),
                        "resident": str(entry.gpu_weight.device) if entry.gpu_weight is not None else None}
        for field, tensor in (("gradient", store.gradient(key)), ("master", entry.master),
                              *entry.optimizer_state.items()):
            if tensor is None and field == "master":  # Non-owner.
                continue
            sizes[field] = sizes.get(field, 0) + tensor.nbytes
            devices[key][field] = str(tensor.device)
            if values is not None:
                values[f"{key}.{field}"] = tensor.detach().to("cpu", copy=True)
        sizes["backing"] += entry.backing.nbytes
        if entry.gpu_weight is not None:
            sizes["resident"] += entry.gpu_weight.nbytes
    # Arena tensors include padding. Their logical parameter views above
    # describe the same storage and must never be added to this total.
    arenas = {}
    for tensor in store.arenas.values():
        device = str(tensor.device)
        arenas[device] = arenas.get(device, 0) + tensor.nbytes
    return sizes, devices, arenas


def _training_bytes(store):
    sizes, _, arenas = _storage(store)
    return {"observed": {**{f"tensor.{name}": value for name, value in sizes.items()},
                         **{f"arena.{device}": value for device, value in arenas.items()}}}


def _checks(name, observation, settings, microbatches):
    import torch

    values, expected, metadata, _ = observation
    weight_dtype = getattr(torch, settings["precision.weight_dtype"])
    for key, value in expected.items():
        # A single absolute tolerance could mask a missing second moment.
        exact = key.endswith(".gradient") and settings["precision.grad_storage_dtype"] == "bfloat16"
        tolerance = 1e-12 if key.endswith(".second_moment") else 1e-7
        yield compare_tensors(f"{name}.{key}", value, values[key],
                              rtol=0 if exact else 1e-5, atol=0 if exact else tolerance)
    keys = []
    for field in expected:
        if field.startswith("start.") or not field.endswith(".master"):
            continue
        key = field.removesuffix(".master")
        keys.append(key)
        published = values[f"{key}.published"]
        yield compare_tensors(f"{name}.{key}.published", values[field].to(weight_dtype), published, rtol=0, atol=0)
    calls = microbatches * len(metadata["blocks"])
    for key, value in _required(settings, keys, calls, metadata["buckets"]).items():
        yield AccuracyCheck(f"{name}.{key}", metadata[key] == value,
                            "two completed updates using the selected storage path and scheduling settings",
                            {"expected": value, "observed": metadata[key]})


def training_step_case(*, workload: str = "linear", option: str | None = None,
                       reference: Mapping[str, Any] | str | None = None,
                       candidate: Mapping[str, Any] | str | None = None, microbatches: int = 4,
                       batch_size: int = 8, width: int = 16, num_layers: int = 2,
                       device: str = "cpu", seed: int = 2026,
                       rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Compare the second AdamW update on Linear or GPT using [case.variable].

    Use one storage shortcut or pass two mappings/JSON objects. An omitted
    reference uses fixture defaults. The candidate inherits no reference overrides.
    The GPT workload has num_layers transformer layers and requires FP32 initialization.
    """
    if workload not in ("linear", "gpt"):
        raise ValueError("workload must be linear or gpt")
    if any(type(n) is not int or n < 1 for n in (microbatches, batch_size, width)):
        raise ValueError("microbatches, batch_size and width must be positive integers")
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    if workload != "gpt" and num_layers != 2:
        raise ValueError("Changing num_layers requires the GPT workload")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    validate_device(device)
    variable, configuration, sides = compare_settings(workload, option, reference, candidate)
    policies = {name: settings["block.activation_policy"] for name, settings in sides.items()}
    changes = set(configuration["effective_changes"])
    precision = bool(changes.intersection(("precision.weight_dtype", "precision.grad_storage_dtype")))
    # CPU AdamW and component updates can round the priming moments differently.
    update_paths = {_cpu_adamw(side) for side in sides.values()}
    zero_prime = workload == "gpt" and (precision or len(update_paths) > 1)
    windows_only = changes.issubset(WINDOWS)
    rtol = (0.0 if precision else 1e-5) if rtol is None else rtol
    atol = (0.001 if precision else 1e-7) if atol is None else atol
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    config = OptimizerConfig(kind="adamw", lr=0.001, weight_decay=0.02)
    if workload == "gpt":
        model_config = GPTConfig(vocab_size=32, num_layers=num_layers, num_heads=4, max_seq_len=8, hidden_size=width,
                                 intermediate_size=2 * width, dropout=0.0)
        model_description = {**asdict(model_config), "attention": "sdpa"}
        build, loss_name = gpt_workload, "token cross entropy"
        priming_loss = "zero gradient" if zero_prime else loss_name
    else:
        model_config, model_description = width, "FP32 Linear with bias"
        build, loss_name, priming_loss = linear_workload, "mean squared error", "linear probe"

    @contextmanager
    def prepare(name):
        if name not in sides:
            raise ValueError(f"Unknown training step candidate {name!r}")
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        with (torch.cuda.device(target) if target.type == "cuda" else nullcontext(),
              torch.inference_mode(False), torch.autocast(target.type, enabled=False),
              prepare_step(torch, target, sides[name]) as step):
            yield step

    @contextmanager
    def prepare_step(torch, target, settings):
        weight_dtype = getattr(torch, settings["precision.weight_dtype"])
        if target.type == "cuda" and weight_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise BenchmarkUnavailable(f"{target} does not support BF16 weights")
        kwargs = {"zero_prime": zero_prime} if workload == "gpt" else {}
        model, prime, measured = build(torch, model_config, microbatches, batch_size, seed, **kwargs)
        initial = {key: tensor.detach().clone() for key, tensor in model.named_parameters()}
        calls = gpt_invocations(model, activation_policy=settings["block.activation_policy"])
        applied, plan = _layout(initial, calls, config, settings)
        required = _required(settings, initial, microbatches * len(calls), len(plan.buckets))
        grad_dtype = getattr(torch, settings["precision.grad_storage_dtype"])
        engine_config = EngineConfig(**{key.removeprefix("engine."): settings[key] for key in WINDOWS})
        metadata = {**device_metadata(torch, target), "blocks": [call.id for call in calls],
                    "buckets": len(plan.buckets), "settings": dict(settings),
                    "precision": {key: value.to_dict() for key, value in applied.precisions.items()}}
        backend = TorchBackend(target, cpu_workers=2)
        store = None

        def close():
            backend.close()
            if store is not None:
                store.close()

        try:
            store = ParameterStore.from_plan(plan, applied.parameter_specs, initial, device=target)
            original = store.state_dict()
            engine = None
            start = {}

            def reset():
                nonlocal engine
                # A restored store needs a new engine. Prime it with the same
                # payload shapes so the measured step reuses the compiled plan.
                engine = None
                store.load_state_dict(original)
                engine = TrainingEngine(store, calls, _StepExecutor(backend, trace=True), config=engine_config)
                engine.train_step(prime.batches, prime.loss, loss_scale=prime.scale)
                for key, entry in store.entries.items():
                    start[f"start.{key}.master"] = entry.master.detach().to("cpu", copy=True)
                    for field, tensor in entry.optimizer_state.items():
                        start[f"start.{key}.{field}"] = tensor.detach().to("cpu", copy=True)

            def snapshot(result):
                values = _observe(torch, store, result, start, metadata)
                metadata.update(_execution_evidence(engine, result, len(calls)))
                dependencies = _plan_evidence(engine, metadata)
                with torch.enable_grad():
                    expected = adamw_reference(torch, model, initial, prime, measured, target, config,
                                               grad_dtype, weight_dtype, start)
                return values, expected, dict(metadata), dependencies

            def peaks():
                return {"host_staging": store.pool.peak_bytes, "device_staging": store.weights.device_pool.peak_bytes}

            def run():
                return engine.train_step(measured.batches, measured.loss, loss_scale=measured.scale)

            def validate_sample(result):
                # Check this execution before reset can erase an incomplete update.
                if not isinstance(result, StepResult) or not isinstance(result.execution, ExecutionResult):
                    raise RuntimeError("Missing training step result")
                if (engine.version != 2 or result.version != engine.version
                        or type(result.local_loss) is not float or not math.isfinite(result.local_loss)
                        or tuple(result.execution.outputs.values()) != (result.local_loss,)):
                    raise RuntimeError("Invalid training step version or loss")
                store.weights.require_drained()
                store.weights.require_version(2)
                tasks = [span.task_id for span in result.execution.spans]
                ordered = engine.executor.plan.order
                if len(tasks) != len(ordered) or set(tasks) != set(ordered):
                    raise RuntimeError("Incomplete training step trace")
                observed = _execution_evidence(engine, result, len(calls))
                for field, value in required.items():
                    if observed[field] != value:
                        raise RuntimeError(f"Training step failed {field} validation")
                _validate_storage(torch, store, settings, weight_dtype, grad_dtype)

            yield PreparedBenchmark(before_each=reset, run=run, snapshot=snapshot,
                                    metadata=metadata, measure_peak_bytes=peaks, validate_sample=validate_sample,
                                    resource_bytes=lambda: _training_bytes(store))
        except BaseException as error:
            try:
                close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            close()

    def drift_checks(left, right, *, start_only=False):
        for key, value in left.items():
            exact = key.startswith("start.")
            if start_only and not exact:
                continue
            other = right[key]
            if key.endswith((".gradient", ".published")):
                value, other = value.float(), other.float()
            yield compare_tensors(f"drift.{key}", value, other,
                                  rtol=0 if exact else rtol, atol=0 if exact else atol)

    def compare_reference(baseline, actual):
        checks = list(_checks("baseline", actual, sides["baseline"], microbatches))
        # The eager AdamW tolerances cannot establish identical starting states.
        checks.extend(drift_checks(baseline[0], actual[0], start_only=True))
        return tuple(checks)

    def compare(baseline, actual):
        checks = list(_checks("baseline", baseline, sides["baseline"], microbatches))
        checks.extend(_checks(variable, actual, sides[variable], microbatches))
        left, _, left_metadata, left_plan = baseline
        right, _, right_metadata, right_plan = actual
        if windows_only:
            slots_changed = left_metadata["staging_slots"] != right_metadata["staging_slots"]
            dependencies_changed = left_plan != right_plan
            checks.append(AccuracyCheck("window_effect", slots_changed or dependencies_changed,
                "a window-only comparison must change nonempty slot capacity or graph dependencies",
                {"staging_slots_changed": slots_changed, "dependencies_changed": dependencies_changed}))
        checks.extend(drift_checks(left, right))
        return tuple(checks)

    return BenchmarkCase(
        name="training.step", reference="baseline", variable=variable,
        conditions={"configuration": configuration, "workload": workload, "microbatches": microbatches,
                    "batch_size": batch_size, "width": width, "seed": seed, "device": device,
                    "rtol": rtol, "atol": atol,
                    "model": model_description, "loss": loss_name,
                    "priming_loss": priming_loss,
                    "activation_policy": policies if len(set(policies.values())) > 1 else policies["baseline"],
                    "optimizer": {"kind": config.kind, "lr": config.lr, "weight_decay": config.weight_decay,
                                  "beta1": config.beta1, "beta2": config.beta2, "eps": config.eps},
                    "cpu_workers": 2, "trace": True},
        metrics=(gpt_metrics(model_config, batch_size * microbatches, mode="training") if workload == "gpt"
                 else (parameter_rate(width * (width + 1), "Linear weights and bias updated per training step"),)),
        timing_scope="second local TrainingEngine.train_step through completed AdamW update and weight publication, "
                     "including host tracing, excluding setup, reset, first step, export and reference checks",
        prepare=prepare, compare=compare, compare_reference=compare_reference,
    )


__all__ = ("training_step_case",)
