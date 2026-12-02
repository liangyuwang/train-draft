"""Public contracts and metadata; independent of all execution and training packages."""

from .graph import (
    Backend,
    Completion,
    GraphExecutionPlan,
    Lane,
    Task,
    TaskContext,
    TaskGraph,
)
from .blocks import (
    Block,
    BlockCommunication,
    BlockPlan,
    ForwardState,
    GradientSink,
    Invocation,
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
from .parameters import (
    ParameterPlacement,
)
from .tensors import (
    TensorSpec,
)
from .schedules import PipelineScheduleView, ScheduledOperation, VirtualPipelineScheduleView
from .pipeline_layout import PipelineLayout, normalize_pipeline_chunks, normalize_stage_costs
from .optimizer import OptimizerPhaseSpec, OptimizerPlan, OptimizerStateSpec
from .topology import MemoryDomain, ResourceTopology, TopologyLink
from .fused import FusedOpContract, SchedulingPolicy, ordered_completion_predecessors
from .precision import (
    AdapterCommunicationPrecision, AdapterComputePrecision, AdapterPhasePrecision,
    AdapterPrecisionProfile, ParameterPrecision, PrecisionPolicy, ResolvedBlockPrecision,
)
from .layout import (
    BucketHierarchy, BucketLayout, BucketLayoutPlan, OptimizerShardLayout, ParameterLayoutSpec,
    ParameterRegion, PersistentBufferSpec,
)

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
    "PipelineLayout",
    "OptimizerPhaseSpec",
    "OptimizerPlan",
    "OptimizerStateSpec",
    "normalize_pipeline_chunks",
    "normalize_stage_costs",
    "as_parallel_topology",
    "validate_manifests",
    "ParameterPlacement",
    "TensorSpec",
    "PipelineScheduleView",
    "VirtualPipelineScheduleView",
    "ScheduledOperation",
    "FusedOpContract",
    "SchedulingPolicy",
    "ordered_completion_predecessors",
    "PrecisionPolicy",
    "ParameterPrecision",
    "ResolvedBlockPrecision",
    "AdapterComputePrecision",
    "AdapterCommunicationPrecision",
    "AdapterPhasePrecision",
    "AdapterPrecisionProfile",
    "BucketLayout",
    "BucketHierarchy",
    "BucketLayoutPlan",
    "OptimizerShardLayout",
    "ParameterLayoutSpec",
    "ParameterRegion",
    "PersistentBufferSpec",
    "MemoryDomain",
    "ResourceTopology",
    "TopologyLink",
]
