"""Measure batched prefill, fixed-history decode and KV page size with the generation example."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import partial
from dataclasses import asdict

from examples.inference.generate import make_engine
from examples.model.nanogpt import NanoGPTConfig
from ._metrics import gpt_metrics
from tierweave.benchmarking import BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark
from tierweave.benchmarking.modules import local_contract, operation_candidates
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device
from tierweave.core.parameter_layout import get_parameter_layout_contract
from tierweave.modeling import gpt
from tierweave.modeling.gpt import get_component_info
from tierweave.modeling.gpt.components.attention.softmax import CAUSAL_SOFTMAX_OPERATION

from .inference import _compare_logits, _eager_logits, _inference_bytes
from .nanogpt import _SMOKE, _initialized_model


def decode_candidates() -> tuple[str, ...]:
    """Discover causal attention implementations before checking their cached-mode contracts."""
    return operation_candidates(gpt, "attention", CAUSAL_SOFTMAX_OPERATION, mode="decode")


def prefill_case(*, batch_size: int, prompt_length: int, chunk_size: int, page_size: int,
                 seed: int = 2026, device: str = "cpu") -> BenchmarkCase:
    """Compare a full prefill with smaller appends of the same prompt, including its tail."""
    _positive(chunk_size=chunk_size, prompt_length=prompt_length)
    if chunk_size >= prompt_length:
        raise ValueError("chunk_size must be smaller than prompt_length")
    return _case("prefill", reference="full", variable="chunk_size",
                 batch_size=batch_size, prompt_length=prompt_length, steps=0, page_size=page_size,
                 seed=seed, device=device, chunk_size=chunk_size,
                 scope="batched prefill from empty sequences through all prompt logits on CPU")


def decode_case(*, batch_size: int, prompt_length: int, steps: int, page_size: int,
                seed: int = 2026, device: str = "cpu") -> BenchmarkCase:
    """Restore each backend's history with the same prompt before timing fixed one-token appends."""
    _positive(steps=steps)
    return _case("decode", reference="eager", variable="attention",
                 batch_size=batch_size, prompt_length=prompt_length, steps=steps, page_size=page_size,
                 seed=seed, device=device,
                 scope="fixed batched decode steps from a prefilled cache through all continuation logits on CPU")


def kv_cache_case(*, batch_size: int, prompt_length: int, steps: int, reference_page_size: int,
                  candidate_page_size: int, seed: int = 2026, device: str = "cpu") -> BenchmarkCase:
    """Vary physical page size with the minimum pool that can hold the same logical trace."""
    _positive(steps=steps, reference_page_size=reference_page_size, candidate_page_size=candidate_page_size)
    if reference_page_size == candidate_page_size:
        raise ValueError("KV page sizes must differ")
    return _case("kv_cache", reference="reference", variable="page_size",
                 batch_size=batch_size, prompt_length=prompt_length, steps=steps, page_size=reference_page_size,
                 seed=seed, device=device, candidate_page_size=candidate_page_size,
                 scope="batched prefill and fixed decode steps through all prompt and continuation logits on CPU")


def _positive(**values):
    for field, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer")


@contextmanager
def _engine(model, target, batch_size, page_size, chunk):
    """Retire all live sequences before the engine, preserving execution and cleanup failures."""
    config = model.config
    pages = batch_size * ((config.max_seq_len + page_size - 1) // page_size)
    with ExitStack() as resources:
        engine = resources.enter_context(make_engine(model, device=target, max_batch_size=batch_size,
                                                     page_size=page_size, num_pages=pages))
        sequences = resources.enter_context(ExitStack())
        try:
            cache = engine.cache
            if (cache is None or cache.page_size != page_size or cache.num_pages != pages
                    or engine.max_batch_size < batch_size or engine.max_batch_tokens < batch_size * chunk
                    or engine.limits.max_seq_len < config.max_seq_len or engine.limits.vocab_size != config.vocab_size):
                raise ValueError("Engine capacity does not match the requested inference trace")
            yield engine, sequences
        except BaseException as failure:
            try:
                resources.close()
            except BaseException as cleanup_error:
                raise failure from cleanup_error
            raise


def _case(stage, *, reference, variable, scope, batch_size, prompt_length, steps, page_size, seed, device,
          chunk_size=None, candidate_page_size=None):
    validate_device(device)
    _positive(batch_size=batch_size, prompt_length=prompt_length, page_size=page_size)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    length = prompt_length + steps
    config = NanoGPTConfig.from_json(_SMOKE, block_size=length)
    start = prompt_length if stage == "decode" else 0
    rtol, atol = 1e-5, 1e-5
    conditions = {"batch_size": batch_size, "prompt_length": prompt_length, "steps": steps,
                  "model": asdict(config), "device": device, "seed": seed, "dtype": "float32",
                  "rtol": rtol, "atol": atol}
    if stage == "kv_cache":
        conditions.update(reference_page_size=page_size, candidate_page_size=candidate_page_size)
    else:
        conditions.update(page_size=page_size)
    if stage == "prefill":
        conditions.update(chunk_size=chunk_size)
    if stage != "decode":
        conditions.update(attention="sdpa")

    @contextmanager
    def prepare(name, *, accuracy=True):
        candidates = {"prefill": ("full", "chunked"), "kv_cache": ("reference", "candidate")}
        if name not in (decode_candidates() if stage == "decode" else candidates[stage]):
            raise ValueError(f"Unknown {stage} implementation {name!r}")
        attention = name if stage == "decode" else "sdpa"
        page = candidate_page_size if stage == "kv_cache" and name != reference else page_size
        chunk = chunk_size if stage == "prefill" and name != reference else prompt_length
        info = get_component_info("attention", attention)
        if device.split(":")[0] not in info.devices:
            raise BenchmarkNotApplicable(f"{attention} has no declared implementation on {device}")
        if (info.parameter_schema != "attention.qkv_projection.v1"
                or info.parameter_layout_kind != "direct"
                or info.parameter_layout_recipe != "attention.qkv_projection.direct.v1"):
            raise BenchmarkNotApplicable("The nanoGPT comparison requires direct QKV projections")
        modes = ("prefill", "decode") if steps else ("prefill",)
        contracts = {mode: local_contract(info, mode, "float32").name for mode in modes}
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("The nanoGPT smoke model requires FP32 initialization")
        with torch.inference_mode(False), torch.no_grad(), torch.autocast(target.type, enabled=False):
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.default_generator.manual_seed(seed)
                try:
                    model = _initialized_model(config, attention).eval()
                except ImportError as error:
                    raise BenchmarkUnavailable(str(error)) from error
            if any(not callable(getattr(block.attention, "cache_spec", None)) for block in model.blocks):
                raise BenchmarkNotApplicable(f"{attention} does not declare an explicit KV cache interface")
            if any(getattr(block.attention, "cache_backend", None) is not None for block in model.blocks):
                raise BenchmarkNotApplicable("The generation example requires direct KV append and read")
            if any(get_parameter_layout_contract(block.attention) is None for block in model.blocks):
                raise BenchmarkNotApplicable(f"{attention} does not declare its parameter layout")
            tokens = torch.randint(config.vocab_size, (batch_size, length), device="cpu",
                                   generator=torch.Generator(device="cpu").manual_seed(seed))
            with _engine(model, target, batch_size, page, chunk) as (engine, sequences):
                # Read the reference weights once while its engine is live. The independent
                # CPU forward uses the whole context, with no paged cache or sampling.
                eager = torch.stack(_eager_logits(engine, tokens, start), dim=1) if accuracy and name == reference else None
                metadata = {**device_metadata(torch, target), "attention": attention, "contracts": contracts,
                            "backend": info.backend, "model_version": engine.model_version,
                            "chunk_size": chunk, "page_size": page, "num_pages": engine.cache.num_pages,
                            "kv_pool_bytes": engine.cache.nbytes, "cache_dtype": str(engine.adapter.cache_dtype)}
                yield _trace(torch, engine, tokens, sequences, metadata, eager, start, prompt_length, chunk)

    def compare(anchor, actual):
        expected, eager = anchor
        observed, _ = actual
        return tuple(_compare_logits(name, left, right, rtol=rtol, atol=atol)
                     for name, left, right in (("logits", expected, observed),
                                               ("eager.logits", eager, observed),
                                               ("eager.anchor.logits", eager, expected)))

    return BenchmarkCase(name=f"inference.{stage}", reference=reference, variable=variable,
                         metrics=gpt_metrics(config.to_gpt_config(), batch_size, mode=stage, history=start),
                         conditions=conditions, timing_scope=scope + ", excluding sequence creation and release",
                         prepare=prepare, prepare_timing=partial(prepare, accuracy=False),
                         compare=compare, compare_reference=compare)


def _trace(torch, engine, tokens, sequences, metadata, eager, start, prompt_length, chunk):
    """Use completed CPU outputs from the engine and keep resets and concatenation outside the timer."""
    batch, length = tokens.shape
    ids = tuple(f"sequence-{i}" for i in range(batch))
    prompt = tokens[:, :prompt_length].contiguous()
    calls = [] if start else [(engine.prefill, part.contiguous()) for part in prompt.split(chunk, dim=1)]
    calls.extend((engine.decode, tokens[:, i:i + 1].contiguous()) for i in range(prompt_length, length))
    cache = engine.cache

    def check_state(expected):
        for identifier in ids:
            committed = engine.cached_length(identifier)
            if committed != expected:
                raise ValueError(f"{identifier} committed {committed} tokens, expected {expected}")
        pages = batch * ((expected + cache.page_size - 1) // cache.page_size)
        if cache.used_pages != pages:
            raise ValueError(f"Expected {pages} committed KV pages, observed {cache.used_pages}")

    def before_each():
        sequences.close()
        for identifier in ids:
            engine.create(identifier)
            sequences.callback(engine.release, identifier)
        if start:
            engine.prefill(ids, prompt)
        check_state(start)
        metadata.update(initial_length=start, initial_kv_pages=cache.used_pages)

    def run():
        return tuple(append(ids, inputs) for append, inputs in calls)

    def validate_sample(outputs):
        for output, (_, inputs) in zip(outputs, calls, strict=True):
            shape = (*inputs.shape, engine.limits.vocab_size)
            if (not isinstance(output, torch.Tensor) or output.shape != shape or output.device.type != "cpu"
                    or output.dtype != torch.float32 or not output.isfinite().all().item()):
                raise ValueError(f"Expected finite FP32 CPU logits of shape {shape}")
        check_state(length)
        metadata.update(cached_length=length, kv_pages=cache.used_pages)

    def snapshot(outputs):
        return torch.cat(outputs, dim=1), eager

    return PreparedBenchmark(run=run, before_each=before_each, validate_sample=validate_sample,
                             snapshot=snapshot, metadata=metadata, resource_bytes=lambda: _inference_bytes(engine))
