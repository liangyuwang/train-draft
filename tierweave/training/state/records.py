"""Parameter specifications, state views and transient update records.

Records describe one ParameterStore's persistent entries or bounded transfer
leases. They do not allocate stores, initialize process groups or execute math.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, TypeVar
from weakref import WeakMethod, ref

from ...core.precision import DEFAULT_WEIGHT_DTYPE
from ...core.cache import VersionedDict
from ..policy.contracts import DEFAULT_GRAD_STORAGE_DTYPE, _GradientReductionPlacement, validate_gradient_reduction_device
from ...runtime.memory import HostBatch, _IssuedHandle
from ...runtime.weights import Residency, WeightEntry, WeightSpec
from ..optimizers import OptimizerConfig
from ..optimizers.runtime import logical_shape


@dataclass(frozen=True)
class ParameterSpec(_GradientReductionPlacement):
    """One registered local parameter with this rank's master-weight owner.

    A block may register multiple parameters with different owners. Ownership
    and offload move whole local tensors. Explicit distributed optimizer task
    plans may map these tensors to shards of a larger logical matrix and assign
    its complete state to a separate compute host.
    A planned optimizer subgroup resolves this owner locally; the global layout
    retains every state replica and its canonical norm owner. The adapter is
    responsible for declaring those slices; an unreported local TP slice is
    never inferred to be a complete Muon matrix.
    """

    key: str
    owner_rank: int = 0
    residency: Residency = Residency.RESIDENT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    dtype: str = DEFAULT_WEIGHT_DTYPE
    gradient_residency: str = "device"
    master_weight_residency: str = "cpu"
    optimizer_state_residency: str = "cpu"
    grad_storage_dtype: str = DEFAULT_GRAD_STORAGE_DTYPE
    gradient_reduction_device: str | None = None

    def __post_init__(self) -> None:
        validate_gradient_reduction_device(self.gradient_reduction_device, self.gradient_residency,
                                           self.master_weight_residency, self.optimizer_state_residency)
        WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")
        if self.gradient_residency not in {"device", "cpu"}:
            raise ValueError("gradient_residency must be device or cpu")
        if self.master_weight_residency not in {"device", "cpu"}:
            raise ValueError("master_weight_residency must be device or cpu")
        if self.optimizer_state_residency not in {"device", "cpu"}:
            raise ValueError("optimizer_state_residency must be device or cpu")
        if self.grad_storage_dtype not in {"float32", "bfloat16"}:
            raise ValueError("grad_storage_dtype must be float32 or bfloat16")
        if self.gradient_residency == "cpu" and self.grad_storage_dtype != "float32":
            raise ValueError("CPU gradients require float32 storage")
        if self.master_weight_residency == "device" and self.residency is not Residency.RESIDENT:
            raise ValueError("Device master weights require resident compute weights")

    def weight_spec(self) -> WeightSpec:
        return WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)

@dataclass
class ParameterEntry:
    """Training state with an explicit view of its shared weight entry."""

    spec: ParameterSpec
    weight: WeightEntry
    gradient: Any
    master: Any = None
    optimizer_state: dict[str, Any] = field(default_factory=dict)
    optimizer_step: int = 0
    master_version: int = 0
    _logical_shape: tuple[int, ...] | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "optimizer_state" and not isinstance(value, VersionedDict):
            value = VersionedDict(value)
        structural = name in {"spec", "weight", "gradient", "master", "optimizer_state", "_logical_shape"}
        changed = structural and name in self.__dict__ and self.__dict__[name] is not value
        object.__setattr__(self, name, value)
        if changed:
            self._mark_structure_changed()

    def _mark_structure_changed(self) -> None:
        object.__setattr__(self, "structure_generation", getattr(self, "structure_generation", 0) + 1)
        reference = getattr(self, "_structure_changed", None)
        notify = None if reference is None else reference()
        if notify is not None:
            notify()

    def bind_structure_guard(self, notify: Any) -> None:
        """Attach store cache invalidation; data writes and version updates are dynamic."""
        object.__setattr__(self, "_structure_changed", WeakMethod(notify))
        self.weight.bind_storage_guard(self._mark_structure_changed)
        if "structure_generation" not in self.__dict__:
            object.__setattr__(self, "structure_generation", 0)

    @property
    def logical_shape(self) -> tuple[int, ...]:
        """The adapter's complete parameter shape, even without a full backing."""
        return tuple(self.backing.shape) if self._logical_shape is None else self._logical_shape

    @property
    def backing(self) -> Any:
        return self.weight.backing

    @backing.setter
    def backing(self, value: Any) -> None:
        self.weight.backing = value

    @property
    def version(self) -> int:
        return self.weight.version

    @version.setter
    def version(self, value: int) -> None:
        self.weight.version = value

    @property
    def gpu_version(self) -> int:
        return self.weight.gpu_version

    @gpu_version.setter
    def gpu_version(self, value: int) -> None:
        self.weight.gpu_version = value

    @property
    def gpu_weight(self) -> Any:
        return self.weight.gpu_weight

    @gpu_weight.setter
    def gpu_weight(self, value: Any) -> None:
        self.weight.gpu_weight = value

    @property
    def active_leases(self) -> int:
        return self.weight.active_leases

    @active_leases.setter
    def active_leases(self, value: int) -> None:
        self.weight.active_leases = value

@dataclass
class BucketUpdateRetirement:
    """One fallback per candidate bucket, shared by its transfer stages."""

    releases: list[Callable[[], None]]
    cancel_retirement: Callable[[], None] | None = None

    def discard(self) -> None:
        for release in self.releases:
            release()
        self.disarm()

    def disarm(self) -> None:
        self.releases.clear()
        if self.cancel_retirement is not None:
            self.cancel_retirement()
            self.cancel_retirement = None

_Packet = TypeVar("_Packet", bound="_StatePacket")


class _StatePacket(_IssuedHandle):
    """An original transfer for one parameter, gradient key set or immutable bucket view."""

    def _for_target(self: _Packet, store: Any, target: Any) -> _Packet:
        self._issued_by(store)
        self._target = target
        return self

    def _require_target(self, store: Any, kind: type, target: Any) -> None:
        self._require_owner(store)
        if type(self) is not kind or (self._target is not target and self._target != target):
            raise RuntimeError("State packet does not match its transfer stage or target")

    def _require_bucket(self, store: Any, kind: type, bucket: Any = None) -> Any:
        # Split optimizer branches share a bucket id but have different regions.
        # The common path reuses the prepared view and needs no region traversal.
        self._require_owner(store)
        target = self._target
        if (type(self) is not kind or isinstance(target, str) or target.id != self.key
                or (bucket is not None and target is not bucket and target != bucket)):
            raise RuntimeError("Optimizer packet does not match its transfer stage or bucket")
        return target


@dataclass
class OptimizerStaging(_StatePacket):
    key: str
    version: int
    step: int
    host: HostBatch
    retirement: BucketUpdateRetirement | None = None

    def release(self) -> None:
        self._require_owner()
        self.host.release()

@dataclass
class DeviceOptimizerState(_StatePacket):
    key: str
    version: int
    step: int
    states: dict[str, Any]
    buffers: HostBatch | None = None
    retirement: BucketUpdateRetirement | None = None

    def release(self) -> None:
        """CPU cleanup after the optimizer kernel no longer uses these states."""
        self._require_owner()
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()

@dataclass
class DeviceUpdate(_StatePacket):
    key: str
    version: int
    step: int
    direction: Any
    states: dict[str, Any]
    buffers: HostBatch | None = None
    retirement: BucketUpdateRetirement | None = None

    def _from_loaded(self, store: Any, loaded: DeviceOptimizerState) -> DeviceUpdate:
        self._for_target(store, loaded._target)
        self._loaded = ref(loaded)
        return self

    def release(self) -> None:
        """CPU cleanup after D2H copies finish."""
        self._require_owner()
        self.direction = None
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()

@dataclass
class HostUpdate(_StatePacket):
    key: str
    version: int
    step: int
    host: HostBatch
    consumed: bool = False
    retirement: BucketUpdateRetirement | None = None

@dataclass
class GradientTransfer(_StatePacket):
    version: int
    keys: tuple[str, ...]
    host: HostBatch
    gradients: dict[str, Any] = field(default_factory=dict)

@dataclass
class GradientReductionTransfer(_StatePacket):
    """A private download held through host reduction or owner update."""

    bucket_id: str
    version: int
    host: HostBatch
    cancel_retirement: Callable[[], None] | None = None
    keys: tuple[str, ...] = ()

    @property
    def tensor(self) -> Any:
        return self.host.tensors["gradient"]

    def discard(self) -> None:
        self._require_owner()
        self.host.release()
        if self.cancel_retirement is not None:
            self.cancel_retirement()
            self.cancel_retirement = None

@dataclass
class CpuOptimizerUpdate(_StatePacket):
    key: str
    version: int
    steps: dict[str, int]
    directions: dict[str, Any]
    states: dict[str, dict[str, Any]]
    host_input: HostBatch | None = None
    device_input: HostBatch | None = None
    device_output: HostBatch | None = None
    host_output: HostBatch | None = None
    consumed: bool = False
    slot_group: str = "optimizer_transform"
    cancel_retirement: Callable[[], None] | None = None

    def discard(self) -> None:
        """Release only after all device uses and output copies have completed."""
        self._require_owner()
        for batch in (self.host_input, self.device_input, self.device_output, self.host_output):
            if batch is not None:
                batch.release()
        self.directions.clear()
        self.states.clear()
        self.consumed = True
        if self.cancel_retirement is not None:
            self.cancel_retirement()
            self.cancel_retirement = None

@dataclass
class ComponentOptimizerUpdate(_StatePacket):
    """Bounded candidate update when master weights or state live on device.

    Authoritative tensors remain unchanged until commit_component_device and
    apply_component_update run after global acceptance and old-reader retirement.
    """

    key: str
    version: int
    step: int
    coefficient: float
    host_input: HostBatch | None = None
    device_input: HostBatch | None = None
    device_output: HostBatch | None = None
    host_output: HostBatch | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    loaded: bool = False
    computed: bool = False
    device_committed: bool = False
    copied: bool = False
    consumed: bool = False


@dataclass
class SlicedUpdate(_StatePacket):
    """One rank's valid intervals share a single bidirectional staging lease."""

    version: int
    coefficient: float
    controls: tuple[tuple[OptimizerConfig, int], ...]
    host: HostBatch
    bindings: Any
    phase: str = "staged"
    inputs: dict[str, Any] = field(default_factory=dict)
    results: tuple[Any, ...] = ()
    cancel_retirement: Callable[[], None] | None = None

    def discard(self) -> None:
        """Release after the final DMA or after the backend confirms a drain."""
        self._require_owner()
        self.host.release()
        self.inputs.clear()
        self.results = ()
        self.bindings = None
        self.phase = "released"
        if self.cancel_retirement is not None:
            self.cancel_retirement()
            self.cancel_retirement = None


@dataclass
class SlicedMuonUpdate(_StatePacket):
    """Tentative device fields for one local update and all of its matrix tasks."""

    version: int
    coefficient: float
    controls: tuple[tuple[OptimizerConfig, int], ...]
    bindings: Any
    inputs: dict[str, Any] = field(default_factory=dict)
    momentum: dict[str, Any] = field(default_factory=dict)
    directions: dict[str, Any] = field(default_factory=dict)
    received: dict[str, int] = field(default_factory=dict)
    consumed: bool = False
    _lock: Any = field(default_factory=Lock, repr=False)

    def record_direction(self, key: str, numel: int) -> None:
        """The plan proves disjoint coverage. Count submitted copies per local key."""
        with self._lock:
            if (self.consumed or key not in self.directions or type(numel) is not int or numel <= 0
                    or self.received.get(key, 0) + numel > self.directions[key].numel()):
                raise RuntimeError("Invalid sliced Muon direction return")
            self.received[key] = self.received.get(key, 0) + numel


__all__ = ('ParameterSpec', 'ParameterEntry', 'OptimizerStaging', 'DeviceOptimizerState', 'DeviceUpdate', 'HostUpdate', 'GradientTransfer', 'CpuOptimizerUpdate', 'ComponentOptimizerUpdate')
