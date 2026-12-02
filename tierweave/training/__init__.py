"""Training orchestration, state, optimization and synchronous pipeline policies."""

from .block_contracts import Block, BlockCommunication, BlockPlan, ForwardState, GradientSink, Invocation
from .parameter_contracts import ParameterPlacement
from .optimizer_contracts import OptimizerPhaseSpec, OptimizerPlan, OptimizerStateSpec
from .schedule_contracts import PipelineScheduleView, ScheduledOperation, VirtualPipelineScheduleView
from .precision_contracts import AdapterPrecisionProfile, ParameterPrecision, ResolvedBlockPrecision
from .layout import (
    BucketHierarchy, BucketLayout, BucketLayoutPlan, OptimizerShardLayout,
    ParameterLayoutSpec, PersistentBufferSpec,
)
from .adapters import FunctionalBlock, ForwardRecord

from .contracts import (
    CompiledStep,
    EngineConfig,
    Microbatch,
    PipelineConfig,
    StepResult,
)
from .engine import TrainingEngine, suggested_parameter_order
from .state import (
    ParameterSpec,
    ParameterStore,
)
from .optim import (
    Optimizer,
    AdamWOptimizer,
    MuonOptimizer,
    OptimizerConfig,
    get_optimizer,
    register_optimizer,
)
from .pipeline import (
    PipelineGraphBuilder,
    PipelineGraphPlan,
    StageCallbacks,
    StageGraphLowerer,
)
from .schedules import (
    Phase,
    PipelineOperation,
    PipelineSchedule,
    make_1f1b_schedule,
    make_interleaved_1f1b_schedule,
)
from .updates import (
    UpdateGraphBuilder,
    UpdateGraphPlan,
)
from .joint_schedule import (
    JointCommunicationPlan,
    plan_joint_communication,
)
from .options import get_offload_registry, get_training_registry
from .offload import OffloadPolicy, apply_block_offload, resolve_block_offload
from .precision import BlockConfig, AppliedBlockConfig, PrecisionPolicy, apply_block_config, get_precision_registry
from .capabilities import get_training_capabilities
from .preview import (
    InvocationDescription,
    ParameterDescription,
    RankDescription,
    TrainingDescription,
    compile_training_preview,
)
from .configuration import (
    CandidateValidation,
    InvalidCandidateError,
    preview_training_candidate,
    validate_training_candidate,
)

__all__ = [
    "Block",
    "BlockCommunication",
    "BlockPlan",
    "ForwardState",
    "GradientSink",
    "Invocation",
    "ParameterPlacement",
    "OptimizerPhaseSpec",
    "OptimizerPlan",
    "OptimizerStateSpec",
    "PipelineScheduleView",
    "ScheduledOperation",
    "VirtualPipelineScheduleView",
    "AdapterPrecisionProfile",
    "ParameterPrecision",
    "ResolvedBlockPrecision",
    "BucketHierarchy",
    "BucketLayout",
    "BucketLayoutPlan",
    "OptimizerShardLayout",
    "ParameterLayoutSpec",
    "PersistentBufferSpec",
    "FunctionalBlock",
    "ForwardRecord",

    "CompiledStep",
    "EngineConfig",
    "Microbatch",
    "PipelineConfig",
    "StepResult",
    "TrainingEngine",
    "suggested_parameter_order",
    "ParameterSpec",
    "ParameterStore",
    "OptimizerConfig",
    "Optimizer",
    "AdamWOptimizer",
    "MuonOptimizer",
    "get_optimizer",
    "register_optimizer",
    "PipelineGraphBuilder",
    "PipelineGraphPlan",
    "StageCallbacks",
    "StageGraphLowerer",
    "Phase",
    "PipelineOperation",
    "PipelineSchedule",
    "make_1f1b_schedule",
    "make_interleaved_1f1b_schedule",
    "UpdateGraphBuilder",
    "UpdateGraphPlan",
    "JointCommunicationPlan",
    "plan_joint_communication",
    "get_training_registry",
    "get_offload_registry",
    "OffloadPolicy",
    "apply_block_offload",
    "resolve_block_offload",
    "BlockConfig",
    "AppliedBlockConfig",
    "PrecisionPolicy",
    "apply_block_config",
    "get_precision_registry",
    "get_training_capabilities",
    "InvocationDescription",
    "ParameterDescription",
    "RankDescription",
    "TrainingDescription",
    "compile_training_preview",
    "CandidateValidation",
    "InvalidCandidateError",
    "preview_training_candidate",
    "validate_training_candidate",
]
