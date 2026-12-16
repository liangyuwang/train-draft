"""Public training API; see README.md for the functional package source map.

Engine owns execution; state owns tensors; planning selects layouts; compilation
builds tasks; pipeline defines schedules; policy resolves options; inspection
previews plans; optimizers define updates; adapters bind model implementations;
checkpointing publishes and restores named states across the training world.
Internal imports use the owning leaf module, not this aggregate API.
"""

from .checkpointing import (CheckpointManager, CheckpointSave, CheckpointError, CheckpointInfo, CheckpointState,
                            StateDescriptor, MappingState, RNGState, StatefulState, ParameterStoreState)

from .adapters.contracts import Block, BlockCommunication, BlockPlan, ForwardState, GradientSink, Invocation
from .state.ownership import OptimizerOwnership, ParameterPlacement
from .state.hybrid import HybridShardGroups
from .optimizers.contracts import OptimizerPhaseSpec, OptimizerPlan, OptimizerStateSpec
from .optimizers.units import OptimizerUnitLayout
from .pipeline.schedule_contracts import PipelineScheduleView, ScheduledOperation, VirtualPipelineScheduleView
from .policy.contracts import AdapterPrecisionProfile, ParameterPrecision, ResolvedBlockPrecision
from .state.layout import BucketHierarchy, BucketLayout, BucketLayoutPlan, OptimizerShardLayout, ParameterLayoutSpec, PersistentBufferSpec
from .adapters import FunctionalBlock, ForwardRecord

from .compilation.contracts import CompiledStep, Microbatch, StepResult
from .policy.config import EngineConfig
from .policy.optimizer import LogicalParameter, OptimizerChoice, resolve_optimizer_policy
from .policy.step_behavior import StepBehavior, StepField
from .pipeline.config import PipelineConfig
from .engine.engine import TrainingEngine, suggested_parameter_order
from .state.store import ParameterSpec, ParameterStore
from .engine.weight_source import weight_source
from .optimizers import (
    Optimizer,
    AdamWOptimizer,
    MuonOptimizer,
    OptimizerConfig,
    RuntimeOptimizerConfig,
    OptimizerRuntimeAdmission,
    resolve_optimizer_config,
    get_optimizer,
    register_optimizer,
)
from .pipeline.builder import PipelineGraphBuilder, PipelineGraphPlan, StageCallbacks, StageGraphLowerer
from .pipeline.schedules import Phase, PipelineOperation, PipelineSchedule, make_1f1b_schedule, make_interleaved_1f1b_schedule
from .compilation.updates import UpdateGraphBuilder, UpdateGraphPlan
from .compilation.joint import JointCommunicationPlan, plan_joint_communication
from .policy.options import get_offload_registry, get_training_registry
from .policy.offload import OffloadPolicy
from .policy.precision import BlockConfig, AppliedBlockConfig, PrecisionPolicy, apply_block_config, get_precision_registry
from .inspection.capabilities import get_training_capabilities
from .inspection.field_map import TrainingFieldMap
from .inspection.preview import InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, compile_training_preview
from .inspection.configuration import CandidateValidation, InvalidCandidateError, preview_training_candidate, validate_training_candidate

__all__ = [
    "CheckpointManager", "CheckpointSave", "CheckpointError", "CheckpointInfo", "CheckpointState", "StateDescriptor",
    "MappingState", "RNGState", "StatefulState", "ParameterStoreState",
    "Block",
    "BlockCommunication",
    "BlockPlan",
    "ForwardState",
    "GradientSink",
    "Invocation",
    "ParameterPlacement",
    "HybridShardGroups",
    "OptimizerOwnership",
    "OptimizerPhaseSpec",
    "OptimizerPlan",
    "OptimizerStateSpec",
    "OptimizerUnitLayout",
    "PipelineScheduleView",
    "ScheduledOperation",
    "VirtualPipelineScheduleView",
    "AdapterPrecisionProfile",
    "ParameterPrecision",
    "ResolvedBlockPrecision",
    "BucketHierarchy",
    "BucketLayout",
    "BucketLayoutPlan",
    "TrainingFieldMap",
    "OptimizerShardLayout",
    "ParameterLayoutSpec",
    "PersistentBufferSpec",
    "FunctionalBlock",
    "ForwardRecord",

    "CompiledStep",
    "EngineConfig",
    "LogicalParameter",
    "OptimizerChoice",
    "resolve_optimizer_policy",
    "StepBehavior",
    "StepField",
    "Microbatch",
    "PipelineConfig",
    "StepResult",
    "TrainingEngine",
    "suggested_parameter_order",
    "ParameterSpec",
    "ParameterStore",
    "weight_source",
    "OptimizerConfig",
    "RuntimeOptimizerConfig",
    "OptimizerRuntimeAdmission",
    "resolve_optimizer_config",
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
