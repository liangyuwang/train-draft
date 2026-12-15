"""Common numerical lifecycle for optimizers composed from declared phases.

The framework owns placement, owner execution, leases, clipping statistics and
versioned commits. Algorithms only implement pure phase math and declare state
and payload contracts. Inputs to phase math must never be mutated in place.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .contracts import OptimizerBenchmark, OptimizerPhaseSpec, OptimizerPlan, OptimizerStateSpec
from .config import OptimizerConfig


_EMPTY_STATE = MappingProxyType({})


def tensor_byte_interval(value) -> tuple[int, int]:
    """Bounding byte interval for a nonempty, dense strided tensor."""
    start = value.data_ptr()
    span = (value.numel() if value.is_contiguous() else
            1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride())))
    return start, start + span * value.element_size()


def candidate_intervals(gradients, states, destinations, coefficient):
    """Address spans of inputs and candidate outputs on a single device."""
    inputs = (*gradients, *(value for state in states for value in state.values()),
              *((coefficient,) if coefficient is not None and coefficient.device == gradients[0].device else ()))
    outputs = (value for target, state in destinations for value in (target, *state.values()))
    intervals = []
    for writing, tensors in ((False, inputs), (True, outputs)):
        for value in tensors:
            if value.numel():
                intervals.append((*tensor_byte_interval(value), writing))
    return tuple(intervals)


def disjoint_candidates(intervals) -> bool:
    read_end = write_end = 0
    for start, end, writing in sorted(intervals):
        if start < write_end or (writing and start < read_end):
            return False
        if writing:
            write_end = max(write_end, end)
        else:
            read_end = max(read_end, end)
    return True


class Optimizer(ABC):
    kind: str
    recipe: str
    # Discovery reads only declarations owned by the concrete class.
    benchmarks: tuple[OptimizerBenchmark, ...] = ()
    plan_generation: int = 0
    # Explicit promise: leading dimensions batch independent matrices; every
    # phase, state field and normalization preserves those unit boundaries.
    # Algorithms that reduce across a whole tensor must leave this disabled.
    supports_independent_matrix_batches: bool = False
    # Scalar settings that may change between admitted steps without changing
    # persistent state, phase contracts, workspace or communication layouts.
    runtime_fields: frozenset[str] = frozenset()

    def eager_matrix_batch_bytes_per_element(self, config: OptimizerConfig) -> int:
        """Return the tensor scratch bound for one independent batch element.

        The bound covers live tensor scratch, packing and candidate outputs.
        Each state field must have the parameter shape. Native kernel workspace
        is separate. Zero keeps per-parameter math.
        """
        return 0

    def compile_dynamic_fields(self, config: OptimizerConfig) -> tuple[str, ...] | None:
        """Opt into grouped phase compilation with explicit scalar inputs.

        Listed floating fields and the update count become scalar tensor inputs.
        Other configuration fields select a specialization. Phase math must be
        pure, accept those tensor scalars, and obey its declared payload/state
        contract. Custom subclasses must opt in explicitly; state and lifecycle
        overrides are not inferred to be compatible with phase compilation.
        """
        return None

    def plan_cache_key(self, config: OptimizerConfig) -> Any:
        """Explicit structural-cache declaration; custom algorithms default to uncached.

        A key must cover every configuration field used by plan construction.
        Authors with mutable algorithm state must advance plan_generation when
        it changes. Returned plans contain metadata only, never tensor values.
        """
        return None

    def validate_config(self, config: OptimizerConfig) -> None:
        if config.kind != self.kind:
            raise ValueError("Optimizer configuration does not match its registered algorithm")

    def validate_shape(self, shape: Sequence[int], config: OptimizerConfig) -> None:
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError("Optimizer parameter shape must contain nonnegative dimensions")

    @abstractmethod
    def state_specs(self, shape: tuple[int, ...], config: OptimizerConfig) -> tuple[OptimizerStateSpec, ...]:
        """Declare each persistent FP32 field's independent shape."""

    @abstractmethod
    def phases(self, config: OptimizerConfig) -> tuple[OptimizerPhaseSpec, ...]:
        """Declare semantic phases independently of shape and physical placement."""

    def cpu_offload_boundary(self, config: OptimizerConfig) -> int | None:
        return None

    def workspace_bytes(self, shape: tuple[int, ...], config: OptimizerConfig) -> int | None:
        # Tensor kernels may allocate temporaries. Unknown must stay explicit;
        # allocation profiles or a separate memory reserve cover this workspace.
        return None

    def plan(self, shape: Sequence[int], config: OptimizerConfig) -> OptimizerPlan:
        shape = tuple(shape)
        self.validate_config(config)
        self.validate_shape(shape, config)
        declared = self.plan_cache_key(config)
        key = None
        if declared is not None:
            methods = tuple(getattr(method, "__func__", method) for method in (
                self.state_specs, self.phases, self.cpu_offload_boundary, self.workspace_bytes))
            key = (self.kind, self.recipe, self.plan_generation, shape, declared, methods)
            cache = getattr(self, "_plan_cache", None)
            if cache is None:
                cache = self._plan_cache = OrderedDict()
            cached = cache.get(key)
            if cached is not None:
                return cached
        states = tuple(self.state_specs(shape, config))
        result = OptimizerPlan(self.kind, self.recipe, states, tuple(self.phases(config)),
                               self.cpu_offload_boundary(config), self.workspace_bytes(shape, config), shape)
        if key is not None:
            cache[key] = result
            if len(cache) > 256:
                cache.popitem(last=False)
        return result

    def initial_state(self, master: Any, config: OptimizerConfig, *, device: Any = None) -> dict[str, Any]:
        import torch

        plan = self.plan(tuple(master.shape), config)
        state = {spec.name: torch.empty(spec.shape, dtype=torch.float32,
                                       device=master.device if device is None else device)
                 for spec in plan.states}
        self.initialize_state_(master, state, config)
        self._validate_state(state, plan)
        return state

    def initial_state_for_shape(
        self, shape: Sequence[int], config: OptimizerConfig, *, device: Any,
    ) -> dict[str, Any]:
        """Initialize state when an optimizer host has no complete weight tensor.

        The default zero initialization needs only declared geometry. An
        overridden weight-based initializer may depend on weight values and
        must explicitly implement this method to support such hosts.
        """
        import torch

        initializer = getattr(self.initialize_state_, "__func__", self.initialize_state_)
        if initializer is not Optimizer.initialize_state_:
            raise ValueError(
                "Optimizer overrides initialize_state_; implement initial_state_for_shape "
                "explicitly for initialization without complete parameter values"
            )
        plan = self.plan(shape, config)
        return {spec.name: torch.zeros(spec.shape, dtype=torch.float32, device=device)
                for spec in plan.states}

    def initialize_state_(
        self, master: Any, state: Mapping[str, Any], config: OptimizerConfig,
    ) -> None:
        """Initialize preallocated views without another full state allocation."""
        import torch

        self._validate_state(state, self.plan(tuple(master.shape), config))
        with torch.no_grad():
            for value in state.values():
                value.zero_()

    @staticmethod
    def scale_gradient(gradient: Any, coefficient: Any = 1.0) -> Any:
        """Apply clipping in FP32 without writing a rounded BF16 accumulator."""
        gradient = gradient.float()
        if isinstance(coefficient, (int, float)) and coefficient == 1.0:
            return gradient
        # Scalar parameters follow the same scalar-control promotion as vectors.
        return ((gradient.view(1) * coefficient).view(()) if gradient.ndim == 0
                else gradient * coefficient)

    @staticmethod
    def apply_master_(master: Any, direction: Any, config: OptimizerConfig) -> None:
        """Default decoupled weight decay and LR application after acceptance.

        The caller must validate ownership, versions and readers before invoking
        this mutating commit helper. Phase calculations remain pure.
        """
        import torch

        if master.dtype != getattr(torch, "float32", "torch.float32"):
            raise ValueError("Optimizer master updates require FP32 storage")
        with torch.no_grad():
            master.mul_(1 - config.lr * config.weight_decay)
            master.add_(direction, alpha=-config.lr)

    @abstractmethod
    def execute_phase(
        self, name: str, value: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, Mapping[str, Any]]:
        """Return the phase payload and state replacements without mutating inputs."""

    def _run(
        self, value: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
        plan: OptimizerPlan, start: int, stop: int,
    ) -> tuple[Any, dict[str, Any]]:
        import torch

        if type(step) is not int or step < 1:
            raise ValueError("Optimizer step numbering starts at one")
        states = dict(state)
        state_view = MappingProxyType(states)
        shape = tuple(value.shape)
        with torch.no_grad():
            for phase in plan.phases[start:stop]:
                self._check_payload(value, shape, phase.input_dtype, phase.name)
                if value.device.type not in phase.supported_devices:
                    raise ValueError(f"Optimizer phase {phase.name!r} does not support {value.device.type!r} execution")
                device = self._device_key(value)
                inputs = state_view if phase.reads_state else _EMPTY_STATE
                if any(self._device_key(tensor) != device for tensor in inputs.values()):
                    raise ValueError(f"Optimizer phase {phase.name!r} state is on another device")
                value, changes = self.execute_phase(phase.name, value, inputs, config, step)
                self._check_payload(value, shape, phase.output_dtype, phase.name)
                if self._device_key(value) != device:
                    raise ValueError(f"Optimizer phase {phase.name!r} changed its payload device")
                if changes and not phase.writes_state:
                    raise ValueError(f"Optimizer phase {phase.name!r} changed undeclared state")
                if any(name not in plan.state_name_set for name in changes):
                    raise ValueError(f"Optimizer phase {phase.name!r} returned undeclared state")
                for name, tensor in changes.items():
                    spec = plan.state_spec(name)
                    self._check_payload(tensor, spec.shape, spec.dtype, f"state {name}")
                    if self._device_key(tensor) != device:
                        raise ValueError(f"Optimizer phase {phase.name!r} changed state {name!r} to another device")
                states.update(changes)
        return value, states

    @staticmethod
    def _device_key(value: Any) -> tuple[str, int | None]:
        # Shape, dtype and device are tensor metadata; no data read or device
        # synchronization is needed to enforce the declared transfer boundary.
        return value.device.type, getattr(value.device, "index", None)

    @staticmethod
    def _check_payload(value: Any, shape: tuple[int, ...], dtype: str, name: str) -> None:
        import torch

        expected = getattr(torch, dtype, None)
        actual = value.dtype if expected is not None else str(value.dtype).removeprefix("torch.")
        if tuple(value.shape) != shape or actual != (expected if expected is not None else dtype):
            raise ValueError(f"Optimizer {name!r} payload differs from its declared shape/dtype")

    def _validate_state(self, state: Mapping[str, Any], plan: OptimizerPlan) -> None:
        if state.keys() != plan.state_name_set:
            raise ValueError("Optimizer state fields differ from the declared schema")
        for spec in plan.states:
            self._check_payload(state[spec.name], spec.shape, spec.dtype, f"state {spec.name}")

    def prepare(
        self, gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, dict[str, Any]]:
        plan = self.plan(tuple(gradient.shape), config)
        self._validate_state(state, plan)
        stop = plan.cpu_offload_boundary if plan.has_cpu_transform else len(plan.phases)
        return self._run(self.scale_gradient(gradient), state, config, step, plan, 0, stop)

    def finish(self, prepared: Any, config: OptimizerConfig, step: int) -> Any:
        plan = self.plan(tuple(prepared.shape), config)
        if not plan.has_cpu_transform:
            raise ValueError("Optimizer has no declared CPU-offload continuation")
        return self._run(prepared, {}, config, step, plan, plan.cpu_offload_boundary, len(plan.phases))[0]

    def update_direction(
        self, gradient: Any, state: Mapping[str, Any], config: OptimizerConfig, step: int,
    ) -> tuple[Any, dict[str, Any]]:
        plan = self.plan(tuple(gradient.shape), config)
        self._validate_state(state, plan)
        return self._run(self.scale_gradient(gradient), state, config, step, plan, 0, len(plan.phases))

    def legacy_precision(self, config: OptimizerConfig) -> str | None:
        """Compatibility metadata for the previous Muon-only precision option."""
        return None

    def apply_precision_overrides(
        self, config: OptimizerConfig, *, muon_orthogonal_dtype: str | None = None,
    ) -> OptimizerConfig:
        return config
