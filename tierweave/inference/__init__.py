"""In-process cached inference; optional tensor/kernel imports stay lazy."""

from .cache import PagedKVCache
from .contracts import InferenceAdapter, ModelLimits, TensorParallelExecution
from .adapters.functional import TorchModelAdapter
from .adapters.gpt import gpt_adapter
from .engine import InferenceEngine
from .weights import load_weights
from .serving import GenerationHandle, GenerationResult, InferenceServing, SamplingParams, TokenEvent, run_serving_worker
from .routing import InferenceRouter
from .backends.serving import ServingClient, serve_connection

__all__ = ("InferenceAdapter", "ModelLimits", "TensorParallelExecution", "TorchModelAdapter", "gpt_adapter",
           "PagedKVCache", "InferenceEngine", "load_weights", "InferenceServing", "SamplingParams",
           "GenerationHandle", "GenerationResult", "TokenEvent", "run_serving_worker", "InferenceRouter",
           "ServingClient", "serve_connection")
