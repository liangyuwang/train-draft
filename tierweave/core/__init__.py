"""Shared execution contracts; importing this module does not load training.

Training-specific names from older releases remain lazy compatibility aliases.
New code imports those contracts from tierweave.training.
"""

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
from .collectives import (
    CpuCommunicationPlan,
    SharedCollectiveRoute,
)
from ._compat import resolve


__compat_exports__ = {
    "Block": ("tierweave.training.block_contracts", "Block"),
    "BlockCommunication": ("tierweave.training.block_contracts", "BlockCommunication"),
    "BlockPlan": ("tierweave.training.block_contracts", "BlockPlan"),
    "ForwardState": ("tierweave.training.block_contracts", "ForwardState"),
    "GradientSink": ("tierweave.training.block_contracts", "GradientSink"),
    "Invocation": ("tierweave.training.block_contracts", "Invocation"),
    "ParameterPlacement": ("tierweave.training.parameter_contracts", "ParameterPlacement"),
    "PipelineScheduleView": ("tierweave.training.schedule_contracts", "PipelineScheduleView"),
    "ScheduledOperation": ("tierweave.training.schedule_contracts", "ScheduledOperation"),
    "VirtualPipelineScheduleView": ("tierweave.training.schedule_contracts", "VirtualPipelineScheduleView"),
    "normalize_stage_costs": ("tierweave.training.schedule_contracts", "normalize_stage_costs"),
    "OptimizerPhaseSpec": ("tierweave.training.optimizer_contracts", "OptimizerPhaseSpec"),
    "OptimizerPlan": ("tierweave.training.optimizer_contracts", "OptimizerPlan"),
    "OptimizerStateSpec": ("tierweave.training.optimizer_contracts", "OptimizerStateSpec"),
    "AdapterPrecisionProfile": ("tierweave.training.precision_contracts", "AdapterPrecisionProfile"),
    "ParameterPrecision": ("tierweave.training.precision_contracts", "ParameterPrecision"),
    "PrecisionPolicy": ("tierweave.training.precision_contracts", "PrecisionPolicy"),
    "ResolvedBlockPrecision": ("tierweave.training.precision_contracts", "ResolvedBlockPrecision"),
    "BucketHierarchy": ("tierweave.training.layout", "BucketHierarchy"),
    "BucketLayout": ("tierweave.training.layout", "BucketLayout"),
    "BucketLayoutPlan": ("tierweave.training.layout", "BucketLayoutPlan"),
    "OptimizerShardLayout": ("tierweave.training.layout", "OptimizerShardLayout"),
    "ParameterLayoutSpec": ("tierweave.training.layout", "ParameterLayoutSpec"),
    "PersistentBufferSpec": ("tierweave.training.layout", "PersistentBufferSpec"),
}


__all__ = [
    "Backend",
    "Completion",
    "GraphExecutionPlan",
    "Lane",
    "Task",
    "TaskContext",
    "TaskGraph",
    "Block",
    "BlockCommunication",
    "BlockPlan",
    "ForwardState",
    "GradientSink",
    "Invocation",
    "WeightView",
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
    "ParameterPlacement",
    "TensorSpec",
    "PipelineScheduleView",
    "ScheduledOperation",
    "VirtualPipelineScheduleView",
    "PipelineLayout",
    "normalize_pipeline_chunks",
    "normalize_stage_costs",
    "OptimizerPhaseSpec",
    "OptimizerPlan",
    "OptimizerStateSpec",
    "MemoryDomain",
    "ResourceTopology",
    "TopologyLink",
    "FusedOpContract",
    "SchedulingPolicy",
    "ordered_completion_predecessors",
    "AdapterCommunicationPrecision",
    "AdapterComputePrecision",
    "AdapterPhasePrecision",
    "AdapterPrecisionProfile",
    "ParameterPrecision",
    "PrecisionPolicy",
    "ResolvedBlockPrecision",
    "BucketHierarchy",
    "BucketLayout",
    "BucketLayoutPlan",
    "OptimizerShardLayout",
    "ParameterLayoutSpec",
    "ParameterRegion",
    "PersistentBufferSpec",
    "StorageArena",
    "CpuCommunicationPlan",
    "SharedCollectiveRoute",
]


def __getattr__(name: str):
    return resolve(name, __compat_exports__)
