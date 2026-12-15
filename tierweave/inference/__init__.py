"""In-process cached inference; optional tensor/kernel imports stay lazy."""

from .state import PagedKVCache, prepare_attention_cache
from .contracts import (
    InferenceAdapter, WeightAdapter, ModelLimits, DistributedExecution, PipelineExecution,
    GenerationRows, ScoreSelection, TokenScores,
)
from .adapters.functional import TorchModelAdapter
from .adapters.gpt import gpt_adapter
from .adapters.pipeline import gpt_pipeline_adapter
from .engine.execution import InferenceEngine
from .engine.resources import InferencePlan, plan_inference
from .weights import load_weights, weight_target
from .weight_source import WeightReader, WeightSource
from .serving.generation import GenerationHandle, GenerationResult, SamplingParams, SessionNotFoundError, TokenEvent
from .serving.scheduler import InferenceServing
from .serving.worker import run_serving_worker
from .serving.routing import InferenceRouter
from .backends.connection import ServingClient, serve_connection

__all__ = ("InferenceAdapter", "WeightAdapter", "ModelLimits", "DistributedExecution", "PipelineExecution", "TorchModelAdapter",
           "gpt_adapter", "gpt_pipeline_adapter", "PagedKVCache", "prepare_attention_cache",
           "InferenceEngine", "InferencePlan", "plan_inference", "load_weights", "weight_target",
           "WeightReader", "WeightSource", "InferenceServing", "SamplingParams",
           "GenerationHandle", "GenerationResult", "GenerationRows", "ScoreSelection", "TokenScores",
           "SessionNotFoundError", "TokenEvent", "run_serving_worker", "InferenceRouter",
           "ServingClient", "serve_connection")
