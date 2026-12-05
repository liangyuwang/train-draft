"""In-process cached inference; optional tensor/kernel imports stay lazy."""

from .cache import PagedKVCache
from .contracts import InferenceAdapter, ModelLimits
from .adapters.functional import TorchModelAdapter
from .adapters.gpt import gpt_adapter
from .engine import InferenceEngine
from .weights import load_weights
from .serving import GenerationHandle, GenerationResult, InferenceServing, SamplingParams, TokenEvent

__all__ = ("InferenceAdapter", "ModelLimits", "TorchModelAdapter", "gpt_adapter",
           "PagedKVCache", "InferenceEngine", "load_weights", "InferenceServing", "SamplingParams",
           "GenerationHandle", "GenerationResult", "TokenEvent")
