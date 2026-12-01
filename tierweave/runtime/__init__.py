"""Shared execution, communication and weight storage; no training policy."""

from .executor import (
    ExecutionResult,
    Executor,
    ThreadBackend,
    TraceSpan,
)
from .fused import FusedImplementation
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
