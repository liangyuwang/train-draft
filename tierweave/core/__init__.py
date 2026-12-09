"""Shared execution contracts, independent of training."""

from .graph import (
    Backend,
    Completion,
    GraphExecutionPlan,
    Lane,
    Task,
    TaskContext,
    TaskGraph,
)
from .weights import (
    WeightView,
)
from .task_values import TaskValue
from .model_state import AttentionState, KVCacheSpec
from .communication import (
    CommunicationCall,
    GroupRegistry,
    GroupSpec,
    P2PMessage,
    P2PTransfer,
    ParallelMesh,
    ParallelTopology,
    ParallelLayout,
    PipelinePath,
    as_parallel_topology,
    validate_manifests,
)
from .tensors import (
    TensorSpec,
)
from .pipeline_layout import (
    PipelineLayout,
    normalize_pipeline_chunks,
)
from .topology import (
    MemoryDomain,
    ResourceTopology,
    TopologyLink,
)
from .fused import (
    FusedOpContract,
    SchedulingPolicy,
    ordered_completion_predecessors,
)
from .precision import (
    AdapterCommunicationPrecision,
    AdapterComputePrecision,
    AdapterPhasePrecision,
)
from .storage import (
    ParameterRegion,
    StorageArena,
)
from .parameter_layout import (
    DirectParameterLayout,
    ParameterPack,
    ParameterLayoutContract,
    declare_parameter_layout,
    get_parameter_layout_contract,
    validate_parameter_layout_contract,
    get_parameter_view,
)
from .parameter_sharding import (
    ParameterShard,
    ParameterShardingContract,
    declare_parameter_sharding,
    get_parameter_sharding,
    validate_parameter_sharding,
    collect_parameter_sharding,
)
from .collectives import (
    CpuCommunicationPlan,
    SharedCollectiveRoute,
)
from .step_context import StepContext, bind_step_context, current_step_context


__all__ = [
    "Backend",
    "Completion",
    "GraphExecutionPlan",
    "Lane",
    "Task",
    "TaskContext",
    "TaskGraph",
    "TaskValue",
    "WeightView",
    "AttentionState",
    "KVCacheSpec",
    "CommunicationCall",
    "GroupRegistry",
    "GroupSpec",
    "P2PMessage",
    "P2PTransfer",
    "ParallelMesh",
    "ParallelTopology",
    "ParallelLayout",
    "PipelinePath",
    "as_parallel_topology",
    "validate_manifests",
    "TensorSpec",
    "PipelineLayout",
    "normalize_pipeline_chunks",
    "MemoryDomain",
    "ResourceTopology",
    "TopologyLink",
    "FusedOpContract",
    "SchedulingPolicy",
    "ordered_completion_predecessors",
    "AdapterCommunicationPrecision",
    "AdapterComputePrecision",
    "AdapterPhasePrecision",
    "ParameterRegion",
    "StorageArena",
    "ParameterPack",
    "DirectParameterLayout",
    "ParameterLayoutContract",
    "declare_parameter_layout",
    "get_parameter_layout_contract",
    "validate_parameter_layout_contract",
    "get_parameter_view",
    "ParameterShard",
    "ParameterShardingContract",
    "declare_parameter_sharding",
    "get_parameter_sharding",
    "validate_parameter_sharding",
    "collect_parameter_sharding",
    "CpuCommunicationPlan",
    "SharedCollectiveRoute",
    "StepContext",
    "bind_step_context",
    "current_step_context",
]
