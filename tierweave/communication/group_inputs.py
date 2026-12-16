"""Bind operation plans to borrowed groups and registered implementations.

Collectives define payload geometry, logical results and completion. Share
only preparation, validation and buffer handling common to those plans here.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
import re

from ..core.communication import GroupSpec
from ..core.graph import wait_for_works
from .binding import bind_communication
from .collectives.common import DTYPES, FLOATS
from .comparisons import CommunicationBenchmark, Trial, _recipes
from .registry import list_communication_implementations, resolve_communication_implementation


def _candidate_name(name):
    # Provider names are free-form. Only expose unambiguous manifest identifiers.
    return (name not in ("functional", "functional.float32", "functional.float64")
            and re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", name) is not None)


def list_group_benchmarks() -> tuple[CommunicationBenchmark, ...]:
    """Join recipes with the current catalogue without importing a backend."""
    registered = [item for item in list_communication_implementations() if _candidate_name(item.name)]
    items = []
    for operation, (defaults, factory, requires_buffer, differentiable) in sorted(_recipes.items()):
        members = tuple(item for item in registered
                        if item.operation == operation and item.differentiable == differentiable)
        if not members:
            raise ValueError(f"No registered implementations for {operation!r}")
        backends = {condition.backend for item in members for condition in item.conditions}
        items.append(CommunicationBenchmark(
            name=operation, workload=f"communication.{operation}", operation=members[0].semantics,
            defaults=defaults, inputs=partial(_inputs, operation, factory, members, requires_buffer),
            requires_buffer=requires_buffer,
            candidates=tuple(item.name for item in members), backends=tuple(sorted(backends)),
        ))
    return tuple(items)


def _inputs(operation, factory, members, requires_buffer, *, buffer=None, **settings):
    differentiable = members[0].differentiable
    for key in ("rows", "columns"):
        if key in settings and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if "root" in settings and (type(settings["root"]) is not int or settings["root"] < 0):
        raise ValueError("root must be a nonnegative group index")
    if settings.get("dtype", "float32") not in (FLOATS if differentiable else DTYPES):
        raise ValueError("Invalid communication payload dtype")
    if type(settings.get("async_op", False)) is not bool:
        raise TypeError("async_op must be a bool")
    if buffer is not None and not requires_buffer:
        raise ValueError("This operation does not accept a caller-owned buffer")
    plan = factory(**settings)
    scope = "forward and backward" if differentiable else "call"
    return dict(
        conditions={**settings, "async_op": plan.async_op, "operation": operation},
        signatures={info.name: info.signature for info in members},
        timing_scope=f"completed group {scope} including Work waits, excluding setup, reset and validation",
        prepare=partial(_prepare, operation, plan, settings, buffer),
    )


def _prepare(operation, plan, settings, buffer, name, group, target, rank, size, precision, seed):
    import torch
    import torch.distributed as dist

    if settings.get("root", 0) >= size:
        raise ValueError("root must be an index in the group")
    dtype = settings.get("dtype", "float32")
    ctx = _Inputs(name, group, target, rank, size, precision, seed, dtype, plan.async_op, buffer)
    if ctx.high:
        return Trial(partial(plan.reference, ctx), formula=partial(plan.formula, ctx))
    if target.type == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        return "The selected CUDA device does not support BF16"
    ctx.spec = GroupSpec("comparison", "communication", tuple(dist.get_process_group_ranks(group)))
    if name == "functional":
        if plan.functional is None:
            return "No transport implementation of the logical reference"
        trial = plan.functional(ctx)
    else:
        backend = dist.get_backend(group)
        try:
            ctx.registration = resolve_communication_implementation(operation, backend, name=name, group_size=size)
        except ValueError as error:
            return str(error)
        info = ctx.registration.info
        if "dtype" not in settings:
            # A barrier has no tensor, layout or reduction to match.
            eligible = any(item.matches_group(backend, "unknown", size) and target.type in item.devices
                           and plan.async_op in item.async_modes for item in info.conditions)
        else:
            eligible = info.supports(backend=backend, device=target.type, dtype=dtype, group_size=size,
                                     async_op=plan.async_op, reduction=plan.reduction, split_mode=plan.split_mode)
        if not eligible:
            return f"{name} does not admit this device, dtype, reduction, split or completion mode"
        if plan.bind_group:
            ctx.bound = bind_communication(group, group_spec=ctx.spec, implementations={operation: name},
                                           operations=(operation,))
        trial = plan.prepare(ctx)
    if isinstance(trial, str):
        return trial

    def reset():
        with torch.no_grad():
            ctx.restore()
            trial.reset()

    def observe(sample):
        values = trial.observe(sample)
        for key, value in values.items():
            expected = plan.extra_dtypes.get(key, dtype)
            if type(value) is not torch.Tensor or value.dtype != getattr(torch, expected):
                raise ValueError(f"Communication result {key!r} must have dtype {expected}")
        ctx.check_inputs()
        return values

    metadata = dict(trial.metadata)
    if name != "functional":
        metadata.update(provider=info.provider, completion=info.completion, semantics=info.semantics)
    metrics = trial.metrics if plan.metrics is None else (*trial.metrics, *plan.metrics(ctx))
    return replace(trial, reset=reset, observe=observe, metadata=metadata, metrics=metrics,
                   resource_bytes=trial.resource_bytes or ctx.resource_bytes)


class _Inputs:
    """Every rank can reconstruct any logical source from its own private generator."""

    def __init__(self, name, group, target, rank, size, precision, seed, dtype, async_op, buffer):
        import torch

        self.name, self.group, self.device = name, group, target
        self.rank, self.size, self.seed = rank, size, seed
        self.buffer, self.async_op = buffer, async_op
        self.high = precision is not None
        self.storage_dtype = getattr(torch, dtype)
        self.dtype = getattr(torch, precision) if self.high and dtype in FLOATS else self.storage_dtype
        self._inputs, self._outputs = [], []

    def resource_bytes(self, results):
        # Local fixture inputs include cotangents and routing controls. Named
        # logical results exclude transport padding. Neither counts wire traffic.
        return {"observed": {"communication.prepared_inputs": sum(value.nbytes for value, *_ in self._inputs),
                             "communication.logical_results": sum(value.nbytes for value in results.values())}}

    def source_values(self, source, shape, stream=0):
        """Reconstruct logical data without retaining temporary operands for every rank."""
        import torch

        generator = torch.Generator(device="cpu").manual_seed((self.seed + stream * self.size + source) % 2**63)
        # Small integral payloads make a copy, permutation or ordinary reduction exactly checkable.
        lower, upper = (-4, 5)
        if self.storage_dtype in (torch.bool, torch.uint8):
            lower, upper = 0, 2 if self.storage_dtype == torch.bool else 5
        values = torch.randint(lower, upper, shape, generator=generator, device="cpu", dtype=self.storage_dtype)
        return values.to(device=self.device, dtype=self.dtype)

    def tensor(self, source, shape, stream=0, *, readonly=True):
        values = self.source_values(source, shape, stream)
        return values if self.high else self.track(values, readonly=readonly)

    def track(self, values, *, readonly=True):
        """Give the provider a private copy and retain the original for checks and resets."""
        active = values.clone()
        self._inputs.append((active, values, readonly, self._layout(active)))
        return active

    def inplace(self, shape, stream=0):
        return self.tensor(self.rank, shape, stream, readonly=False)

    def output(self, shape):
        import torch

        tensor = torch.empty(shape, dtype=self.dtype, device=self.device)
        self._outputs.append((tensor, self._layout(tensor)))
        return tensor

    @staticmethod
    def _layout(tensor):
        return tensor.dtype, tensor.device, tensor.shape, tensor.stride(), tensor.storage_offset(), tensor.data_ptr()

    def _check_layouts(self):
        for tensor, *_, layout in (*self._inputs, *self._outputs):
            if self._layout(tensor) != layout:
                raise ValueError("Communication changed a buffer's storage or layout")

    def check_inputs(self):
        import torch

        self._check_layouts()
        for value, original, readonly, _ in self._inputs:
            if readonly and not torch.equal(value, original):
                raise ValueError("Communication overwrote a read-only input")

    def restore(self):
        self._check_layouts()
        for value, original, _, _ in self._inputs:
            value.copy_(original)
        for output, _ in self._outputs:
            output.fill_(float("nan") if output.is_floating_point() else 1)

    def wait(self, work):
        if work is None:
            if self.async_op:
                raise RuntimeError("Asynchronous communication returned no Work")
        else:
            wait_for_works((work,))

    def gather(self, tensor):
        """Real transport for a timed reference, including the same completion boundary."""
        import torch
        import torch.distributed as dist

        values = [torch.empty_like(tensor) for _ in range(self.size)]
        self.wait(dist.all_gather(values, tensor, group=self.group, async_op=self.async_op))
        return values
