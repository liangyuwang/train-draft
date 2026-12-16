"""Whole-model scoring and mixed greedy request bursts on one inference engine."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from time import perf_counter

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkUnavailable, Metric, PreparedBenchmark, compare_tensors,
)
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device
from tierweave.inference import (
    InferenceEngine, InferenceServing, SamplingParams, ScoreSelection, TokenScores, gpt_adapter,
)
from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt

from ._metrics import gpt_metrics
from .inference import _greedy_burst, _inference_bytes, compare_greedy_sequences
from .inference_stages import _positive


def _config(length, seed, device):
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    return GPTConfig(vocab_size=128, hidden_size=64, num_heads=4, num_layers=2, max_seq_len=length)


@contextmanager
def _models(config, seed, device, batch_size, page_size=None, *, accuracy=True):
    """Create identical FP32 weights for an uncached CPU oracle and the measured engine."""
    try:
        import torch
    except ImportError as error:
        raise BenchmarkUnavailable(str(error)) from error
    target = target_device(torch, device)
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The online comparison requires FP32 initialization")
    with (torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False),
          torch.autocast(target.type, enabled=False)):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            model = build_gpt(config, GPTComponents(attention="sdpa")).eval()
            eager = build_gpt(config, GPTComponents(attention="eager")).eval() if accuracy else None
            if eager is not None:
                eager.load_state_dict(model.state_dict())
        pages = 0 if page_size is None else batch_size * ((config.max_seq_len + page_size - 1) // page_size)
        with InferenceEngine(gpt_adapter(model), device=target, num_pages=pages, page_size=page_size or 1,
                             max_batch_size=batch_size, max_batch_tokens=batch_size * config.max_seq_len) as engine:
            metadata = {**device_metadata(torch, target), "model_version": engine.model_version,
                        "kv_pool_bytes": dict(engine.plan.persistent_bytes)["kv_cache"]}
            yield torch, engine, eager, metadata


def _compare(check):
    """Check the timed baseline and every measured output against the independent CPU result."""
    def compare(anchor, sample):
        reference, expected = anchor
        actual, _ = sample
        return (*check(reference, actual),
                *(replace(item, name="eager." + item.name) for item in check(expected, actual)),
                *(replace(item, name="anchor." + item.name) for item in check(expected, reference)))
    return compare


def scoring_case(*, batch_size, sequence_length, mode, top_k=None, device="cpu", seed=2026):
    """Compare host selection after full download with selection inside score_full."""
    _positive(batch_size=batch_size, sequence_length=sequence_length)
    config = _config(sequence_length, seed, device)
    if mode not in ("logits", "token_log_probs", "top_k"):
        raise ValueError("Expected logits, token_log_probs or top_k")
    if mode == "top_k":
        if type(top_k) is not int or not 1 <= top_k <= config.vocab_size:
            raise ValueError("top_k must be within the vocabulary")
    elif top_k is not None:
        raise ValueError("Only top_k selection accepts top_k")
    temperature = 1.0 if mode == "logits" else 0.75

    @contextmanager
    def prepare(name, *, accuracy=True):
        if name not in ("full_logits", "selected"):
            raise ValueError(f"Unknown scoring implementation {name!r}")
        with _models(config, seed, device, batch_size, accuracy=accuracy) as (torch, engine, eager, metadata):
            tokens = torch.randint(config.vocab_size, (batch_size, sequence_length), device="cpu",
                                   generator=torch.Generator(device="cpu").manual_seed(seed))
            dense = ScoreSelection(tuple((b, t) for b in range(batch_size) for t in range(sequence_length)))
            # Include repeated, out-of-order positions within the same full-context budget.
            positions = dense.positions[::-2]
            if len(dense.positions) > 3:
                positions += positions[:1]
            rows, cols = zip(*positions)
            ids = tuple(tokens[rows, cols].tolist()) if mode == "token_log_probs" else None
            selected = ScoreSelection(positions, token_ids=ids, top_k=top_k, temperature=temperature)
            requested = dense if name == "full_logits" else selected
            metadata.update(selected_positions=len(positions), returned_positions=len(requested.positions))

            def project(logits):
                values = logits[rows, cols]
                if mode == "logits":
                    return TokenScores(values, None)
                normalized = (values / temperature).log_softmax(-1)
                if ids is not None:
                    return TokenScores(normalized[range(len(ids)), ids], None)
                return TokenScores(*normalized.topk(top_k, dim=-1))

            expected = project(eager(tokens)) if accuracy else None
            shape = (len(positions),) if ids is not None else (len(positions), top_k or config.vocab_size)

            def run():
                scores = engine.score_full(tokens, selection=requested)
                if name == "full_logits":
                    return project(scores.values.view(batch_size, sequence_length, config.vocab_size))
                return scores

            def validate(scores):
                if engine.cache is not None or metadata["kv_pool_bytes"] != 0:
                    raise ValueError("Stateless scoring must use no KV pages")
                if (not isinstance(scores, TokenScores) or scores.values.dtype != torch.float32
                        or scores.values.device.type != "cpu" or scores.values.shape != shape
                        or not scores.values.isfinite().all() or (scores.token_ids is None) != (top_k is None)):
                    raise ValueError("Invalid score payload")
                if top_k and (scores.token_ids.dtype != torch.long or scores.token_ids.device.type != "cpu"
                              or scores.token_ids.shape != scores.values.shape):
                    raise ValueError("Invalid top-k IDs")

            def snapshot(scores):
                cloned = TokenScores(*(None if item is None else item.clone() for item in scores))
                return cloned, expected

            yield PreparedBenchmark(run=run, snapshot=snapshot, validate_sample=validate, metadata=metadata,
                                    resource_bytes=lambda: _inference_bytes(engine))

    def check(left, right):
        yield compare_tensors(mode, left.values, right.values, rtol=1e-5, atol=1e-5)
        if top_k:
            differences = (left.token_ids != right.token_ids).sum().item()
            yield AccuracyCheck("token_ids", differences == 0, "identical ordered IDs", {"mismatched": differences})

    compare = _compare(check)
    return BenchmarkCase(name="inference.scoring", reference="full_logits", variable="selection_location",
                         conditions=dict(model=asdict(config), batch_size=batch_size, mode=mode, top_k=top_k,
                                         temperature=temperature, seed=seed, device=device, dtype="float32"),
                         metrics=gpt_metrics(config, batch_size, mode="prefill"),
                         timing_scope="complete score_full including download and any host selection",
                         prepare=prepare, prepare_timing=partial(prepare, accuracy=False),
                         compare=compare, compare_reference=compare)


def serving_case(*, batch_size, prompt_length, steps, page_size, chunk_size, device="cpu", seed=2026):
    """Replay the same mixed, bounded burst with serial or concurrent admission."""
    _positive(batch_size=batch_size, prompt_length=prompt_length, steps=steps,
              page_size=page_size, chunk_size=chunk_size)
    if min(batch_size, prompt_length, steps) < 2:
        raise ValueError("Mixed serving requires batch_size, prompt_length and steps of at least two")
    config = _config(prompt_length + steps - 1, seed, device)

    @contextmanager
    def prepare(name, *, accuracy=True):
        if name not in ("serial", "batched"):
            raise ValueError(f"Unknown serving implementation {name!r}")
        with _models(config, seed, device, batch_size, page_size, accuracy=accuracy) as (torch, engine, eager, metadata):
            limit = 1 if name == "serial" else batch_size
            requests, expected = [], []
            rng = torch.Generator(device="cpu").manual_seed(seed)
            for index in range(batch_size * 2):
                length = prompt_length if index % 2 else prompt_length // 2
                count = steps if index % 3 else steps // 2
                tokens = torch.randint(config.vocab_size, (1, length), device="cpu", generator=rng)
                requests.append((tuple(tokens[0].tolist()), SamplingParams(max_new_tokens=count, seed=seed)))
                if not accuracy:
                    continue
                for _ in range(count):
                    tokens = torch.cat((tokens, eager(tokens)[:, -1].argmax(-1, keepdim=True)), dim=1)
                expected.append(tuple(tokens[0, length:].tolist()))
            metadata.update(admission_limit=limit, requests=len(requests),
                            generated_tokens=sum(params.max_new_tokens for _, params in requests))
            clock = None

            @contextmanager
            def timing():
                nonlocal clock
                metadata.update(ttft_seconds=[], inter_token_seconds=[], tokens_per_second=[])
                clock = perf_counter
                try:
                    yield
                finally:
                    clock = None

            def run():
                with InferenceServing(engine, max_pending=len(requests), max_batch_size=limit,
                                      prefill_chunk_size=chunk_size, token_budget=engine.max_batch_tokens) as serving:
                    return _greedy_burst(serving, requests, clock)

            def validate(sample):
                started, results, queues = sample
                if engine.cache.used_pages or len(results) != len(requests) or len(queues) != len(requests):
                    raise ValueError("Serving left live pages or incomplete requests")
                ttft, inter_token = [], []
                last = started
                for index, ((prompt, params), result, queue) in enumerate(zip(requests, results, queues, strict=True)):
                    if (result.request_id != f"greedy-{index}" or result.prompt_tokens != prompt
                            or result.finish_reason != "length" or result.model_version != engine.model_version
                            or len(result.token_ids) != params.max_new_tokens
                            or len(queue.published) != len(result.token_ids)):
                        raise ValueError("Incomplete serving result")
                    times = []
                    for offset, (time, event) in enumerate(queue.published):
                        if (event.request_id != result.request_id or event.index != offset
                                or event.token_id != result.token_ids[offset]):
                            raise ValueError("Token publication differs from the returned sequence")
                        times.append(time)
                    if started is not None:
                        ttft.append(times[0] - started)
                        inter_token.extend(b - a for a, b in zip(times, times[1:]))
                        last = max(last, times[-1])
                if started is None:
                    return
                if last <= started or min(ttft) < 0 or any(interval < 0 for interval in inter_token):
                    raise ValueError("Invalid publication times")
                metadata["ttft_seconds"].extend(ttft)
                metadata["inter_token_seconds"].extend(inter_token)
                metadata["tokens_per_second"].append(metadata["generated_tokens"] / (last - started))

            def snapshot(sample):
                return [result.token_ids for result in sample[1]], expected

            yield PreparedBenchmark(run=run, snapshot=snapshot, validate_sample=validate, metadata=metadata,
                                    timing_context=timing, resource_bytes=lambda: _inference_bytes(engine))

    metrics = (
        Metric("ttft", "s", "Burst submission to each request's first token publication",
               direction="lower", kind="measured", source="ttft_seconds"),
        Metric("itl", "s", "Interval between consecutive publications for the same request",
               direction="lower", kind="measured", source="inter_token_seconds"),
        Metric("tokens_per_second", "tokens/s", "Generated tokens from burst submission to last publication",
               source="tokens_per_second"),
    )
    compare = _compare(compare_greedy_sequences)
    return BenchmarkCase(name="inference.serving", reference="serial", variable="admission_limit",
                         conditions=dict(model=asdict(config), batch_size=batch_size, prompt_length=prompt_length,
                                         steps=steps, page_size=page_size, chunk_size=chunk_size,
                                         seed=seed, device=device, dtype="float32"),
                         metrics=metrics,
                         timing_scope="one mixed greedy burst including scheduler startup, retirement and shutdown",
                         prepare=prepare, prepare_timing=partial(prepare, accuracy=False),
                         compare=compare, compare_reference=compare)


def register_online(registry):
    def bind(workload, factory, baseline, candidate):
        def build(point, *, seed, device):
            return factory(**point.definition.parameters, device=device, seed=seed)

        def validate(point):
            spec = point.definition
            if spec.variable is not None or spec.baseline != baseline or spec.candidates != (candidate,):
                raise ValueError(f"{workload} requires {baseline} and {candidate}")
            build(point, seed=0, device="cpu")

        registry.register(workload, build, validate=validate, candidates=(candidate,))

    bind("inference.scoring", scoring_case, "full_logits", "selected")
    bind("inference.serving", serving_case, "serial", "batched")
