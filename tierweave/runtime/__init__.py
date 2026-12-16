"""Shared execution, communication and weight storage; no training policy."""

from .executor import (
    ExecutionResult,
    Executor,
    ThreadBackend,
    TraceSpan,
)
from .fused import FusedImplementation
from .profiling import DeviceTiming, RuntimeSpan, profile_lock, profile_span
from .communication_policy import CommunicationCapability, prepare_nccl_environment
from .backends.coalescing import CoalescingCapability, probe_coalescing_capability
from .backends.torch import (
    TorchBackend,
)
from .distributed import (
    Communicator,
    ProcessGroups,
)
from .memory import (
    HostBatch,
    PinnedPool,
)
from .host_memory import PosixSharedMemoryBackend, SharedArena, SharedMemoryBackend
from .weights import (
    Residency,
    WeightEntry,
    WeightLease,
    WeightSpec,
    WeightStore,
)

__all__ = [
    "ExecutionResult",
    "Executor",
    "ThreadBackend",
    "TraceSpan",
    "RuntimeSpan",
    "DeviceTiming",
    "profile_lock",
    "profile_span",
    "CommunicationCapability",
    "CoalescingCapability",
    "probe_coalescing_capability",
    "prepare_nccl_environment",
    "FusedImplementation",
    "TorchBackend",
    "Communicator",
    "ProcessGroups",
    "HostBatch",
    "PinnedPool",
    "SharedArena",
    "SharedMemoryBackend",
    "PosixSharedMemoryBackend",
    "Residency",
    "WeightEntry",
    "WeightLease",
    "WeightSpec",
    "WeightStore",
]
