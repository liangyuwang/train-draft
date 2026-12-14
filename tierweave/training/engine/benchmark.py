"""Compare a second, complete AdamW step with one changed storage policy."""
from __future__ import annotations

from contextlib import contextmanager
import math

from ...benchmarking.runner import AccuracyCheck, BenchmarkCase, BenchmarkUnavailable, PreparedBenchmark, compare_tensors
from ...benchmarking.torch_support import device_metadata, target_device, validate_device
from ...runtime.backends.torch import TorchBackend
from ...runtime.executor import Executor
from ..adapters.contracts import Invocation
from ..adapters.functional import FunctionalBlock
from ..compilation.contracts import Microbatch
from ..optimizers.config import OptimizerConfig
from ..policy.contracts import PrecisionPolicy
from ..policy.offload import OffloadPolicy
from ..policy.options import get_offload_registry
from ..policy.precision import BlockConfig, apply_block_config, get_precision_registry
from ..state.layout import ParameterLayoutSpec
from ..state.records import ParameterSpec
from ..state.store import ParameterStore
from .engine import TrainingEngine


def _loss(output, target):
    return (output - target).square().sum()


def _prime_loss(output, target):
    return (output * target).sum()


def _batches(torch, shape, seed):
    # Keep the random data independent of the linear layer's initialization.
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    x, y = torch.empty((2, *shape), device="cpu", dtype=torch.float32).uniform_(-1, 1, generator=generator)
    # Exactly one nonzero row. The gradients are 1/128 for each weight and
    # 1/16 for each bias, representable in both storage formats at any size.
    inputs, targets = torch.zeros_like(x), torch.zeros_like(y)
    inputs[0, 0].fill_(1 / 8)
    targets[0, 0].fill_(1 / 16)
    return (tuple(Microbatch(a, b) for a, b in zip(inputs, targets)),
            tuple(Microbatch(a, b) for a, b in zip(x, y)))


def _reference(torch, initial, batches, target, config, dtype, scale):
    """Independent eager derivative, per-contribution rounding and unfused CPU AdamW."""
    parameters = {key: value.detach().clone() for key, value in initial.items()}
    optimizer = torch.optim.AdamW(parameters.values(), lr=config.lr, weight_decay=config.weight_decay,
                                  betas=(config.beta1, config.beta2), eps=config.eps, foreach=False, fused=False)
    for key, value in parameters.items():
        value.grad = torch.full_like(value, 1 / 128 if key == "weight" else 1 / 16)
    optimizer.step()
    expected = {}
    for key, value in parameters.items():
        state = optimizer.state[value]
        expected[f"start.{key}.master"] = value.clone()
        expected[f"start.{key}.first_moment"] = state["exp_avg"].clone()
        expected[f"start.{key}.second_moment"] = state["exp_avg_sq"].clone()
    operands = [value.to(target, copy=True).requires_grad_() for value in parameters.values()]
    gradients = {key: torch.zeros_like(value, dtype=dtype) for key, value in parameters.items()}
    loss = 0.0
    for batch in batches:
        prediction = torch.nn.functional.linear(batch.input.to(target), *operands)
        value = torch.nn.functional.mse_loss(prediction, batch.target.to(target), reduction="sum") * scale
        loss += value.item()
        for key, derivative in zip(parameters, torch.autograd.grad(value, operands), strict=True):
            gradients[key] = (gradients[key].float() + derivative.cpu()).to(dtype)
    for key, value in parameters.items():
        value.grad = gradients[key].float()
    optimizer.step()
    expected["loss"] = torch.tensor(loss, dtype=torch.float64, device="cpu")
    for key, value in parameters.items():
        state = optimizer.state[value]
        expected.update({f"{key}.gradient": gradients[key],
                         f"{key}.first_moment": state["exp_avg"], f"{key}.second_moment": state["exp_avg_sq"],
                         f"{key}.master": value})
    return expected


def _observe(torch, store, result, start, metadata):
    """Read the publication through its live version lease before materializing any host mirror."""
    store.weights.require_drained()
    values = {**start, "loss": torch.tensor(result.local_loss, dtype=torch.float64, device="cpu")}
    with store.weights.export_weights(store.entries, result.version) as published:
        for key, tensor in published.items():
            values[f"{key}.published"] = tensor.detach().to("cpu", copy=True)
    sizes = dict.fromkeys(("backing", "resident", "gradient", "master", "first_moment", "second_moment"), 0)
    counts, devices = {}, {}
    for key, entry in store.entries.items():
        devices[key] = {"backing": str(entry.backing.device),
                        "resident": str(entry.gpu_weight.device) if entry.gpu_weight is not None else None}
        for field, tensor in (("gradient", store.gradient(key)), ("master", entry.master),
                              *entry.optimizer_state.items()):
            sizes[field] += tensor.nbytes
            devices[key][field] = str(tensor.device)
            values[f"{key}.{field}"] = tensor.detach().to("cpu", copy=True)
        sizes["backing"] += entry.backing.nbytes
        if entry.gpu_weight is not None:
            sizes["resident"] += entry.gpu_weight.nbytes
        counts[key] = {"version": entry.version, "master_version": entry.master_version,
                       "optimizer_step": entry.optimizer_step}
    tasks = [span.task_id for span in result.execution.spans]
    metadata.update(tensor_bytes=sizes, tensor_devices=devices, version=result.version, update_counts=counts,
                    weight_stages=sum(task.endswith(("/f0/stage", "/b0/stage")) for task in tasks),
                    cpu_gradient_batches=sum(task.endswith("/gradient_accumulate") for task in tasks))
    return values


def training_step_case(*, option: str = "offload.weight", microbatches: int = 4, batch_size: int = 8,
                       width: int = 16, device: str = "cpu", seed: int = 2026,
                       rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Run with [case.variable] to compare the selected option against a resident FP32 baseline."""
    if option not in ("offload.weight", "offload.grad", "precision.grad_storage_dtype"):
        raise ValueError("Expected offload.weight, offload.grad or precision.grad_storage_dtype")
    shape = (microbatches, batch_size, width)
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("microbatches, batch_size and width must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    validate_device(device)
    precision = option == "precision.grad_storage_dtype"
    rtol = (0.0 if precision else 1e-5) if rtol is None else rtol
    atol = (0.001 if precision else 1e-7) if atol is None else atol
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    registry = get_precision_registry() if precision else get_offload_registry()
    configuration = registry.describe_changes({option: "float32" if precision else False},
                                               {option: "bfloat16" if precision else True})
    if configuration["changes"] is None:
        raise ValueError("Training step policies failed validation")
    config = OptimizerConfig(kind="adamw", lr=0.001, weight_decay=0.02)
    scale = 1 / math.prod(shape)

    @contextmanager
    def prepare(name):
        if name not in ("baseline", option):
            raise ValueError(f"Unknown training step candidate {name!r}")
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        with (torch.inference_mode(False), torch.autocast(target.type, enabled=False),
              prepare_step(torch, target, name) as step):
            yield step

    @contextmanager
    def prepare_step(torch, target, name):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = torch.nn.Linear(width, width, device="cpu", dtype=torch.float32)
        initial = {key: tensor.detach().clone() for key, tensor in model.named_parameters()}
        block = FunctionalBlock(model, {key: key for key in initial}, activation_policy="recompute")
        calls = (Invocation("linear", block),)
        grad_dtype = "bfloat16" if name == "precision.grad_storage_dtype" else "float32"
        policy = BlockConfig(offload=OffloadPolicy(weight=name == "offload.weight", grad=name == "offload.grad"),
                             precision=PrecisionPolicy(weight_dtype="float32", grad_storage_dtype=grad_dtype))
        applied = apply_block_config(
            [ParameterLayoutSpec(key, tuple(t.shape), 0, "local", state_names=("first_moment", "second_moment"))
             for key, t in initial.items()],
            {key: ParameterSpec(key, optimizer=config) for key in initial},
            {"linear": tuple(initial)}, {}, default=policy)
        prime, batches = _batches(torch, shape, seed)
        metadata = {**device_metadata(torch, target), "precision": applied.precisions["linear"].to_dict()}
        backend = TorchBackend(target, cpu_workers=2)
        store = None

        def close():
            backend.close()
            if store is not None:
                store.close()

        try:
            store = ParameterStore(target)
            for key, spec in applied.parameter_specs.items():
                store.register(spec, initial[key])
            original = store.state_dict()
            engine = None
            start = {}

            def reset():
                nonlocal engine
                # A restored store needs a new engine. Prime it with the same
                # payload shapes so the measured step reuses the compiled plan.
                engine = None
                store.load_state_dict(original)
                engine = TrainingEngine(store, calls, Executor(backend, trace=True))
                engine.train_step(prime, _prime_loss)
                for key, entry in store.entries.items():
                    start[f"start.{key}.master"] = entry.master.detach().clone()
                    for field, tensor in entry.optimizer_state.items():
                        start[f"start.{key}.{field}"] = tensor.detach().clone()

            def snapshot(result):
                values = _observe(torch, store, result, start, metadata)
                with torch.enable_grad():
                    expected = _reference(torch, initial, batches, target, config, getattr(torch, grad_dtype), scale)
                return values, expected, metadata

            def peaks():
                return {"host_staging": store.pool.peak_bytes, "device_staging": store.weights.device_pool.peak_bytes}

            yield PreparedBenchmark(before_each=reset, run=lambda: engine.train_step(batches, _loss, loss_scale=scale),
                                    snapshot=snapshot, metadata=metadata, measure_peak_bytes=peaks)
        except BaseException as error:
            try:
                close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            close()

    def compare(reference, actual):
        checks = []
        for name, (values, expected, metadata) in (("baseline", reference), (option, actual)):
            for key, value in expected.items():
                # A single absolute tolerance for all fields could mask a missing
                # second moment. BF16 rounding is checked independently of drift.
                exact = key.endswith(".gradient") and name == "precision.grad_storage_dtype"
                tolerance = 1e-12 if key.endswith(".second_moment") else 1e-7
                checks.append(compare_tensors(f"{name}.{key}", value, values[key],
                                              rtol=0 if exact else 1e-5, atol=0 if exact else tolerance))
            for key in ("weight", "bias"):
                checks.append(compare_tensors(f"{name}.{key}.published", values[f"{key}.master"],
                                              values[f"{key}.published"], rtol=0, atol=0))
            counts = {"version": 2, "master_version": 2, "optimizer_step": 2}
            required = {"version": 2, "update_counts": {"weight": counts, "bias": counts},
                        "weight_stages": 2 * microbatches if name == "offload.weight" else 0,
                        "cpu_gradient_batches": microbatches if name == "offload.grad" else 0}
            for key, value in required.items():
                checks.append(AccuracyCheck(f"{name}.{key}", metadata[key] == value,
                    "two completed updates using the selected storage path",
                    {"expected": value, "observed": metadata[key]}))
        for key, value in reference[0].items():
            exact = key.startswith("start.")
            other = actual[0][key]
            if key.endswith(".gradient"):
                value, other = value.float(), other.float()
            checks.append(compare_tensors(f"drift.{key}", value, other,
                                          rtol=0 if exact else rtol, atol=0 if exact else atol))
        return tuple(checks)

    return BenchmarkCase(
        name="training.step", reference="baseline", variable=option,
        conditions={"configuration": configuration, "microbatches": microbatches, "batch_size": batch_size,
                    "width": width, "seed": seed, "device": device, "rtol": rtol, "atol": atol,
                    "model": "FP32 Linear with bias", "activation_policy": "recompute", "loss": "mean squared error",
                    "optimizer": {"kind": config.kind, "lr": config.lr, "weight_decay": config.weight_decay,
                                  "beta1": config.beta1, "beta2": config.beta2, "eps": config.eps},
                    "cpu_workers": 2, "trace": True},
        timing_scope="second local TrainingEngine.train_step through completed AdamW update and weight publication, "
                     "including host tracing, excluding setup, reset, first step, export and reference checks",
        prepare=prepare, compare=compare,
    )


__all__ = ("training_step_case",)
