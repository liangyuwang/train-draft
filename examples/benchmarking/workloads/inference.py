"""Fixed-input workloads and correctness checks for completed inference results."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, replace
from itertools import zip_longest
import math
from queue import Queue
from time import perf_counter
from typing import Any

from tierweave.core.comparison import token_rate
from tierweave.benchmarking import AccuracyCheck, BenchmarkCase, PreparedBenchmark, compare_tensors
from tierweave.inference import GenerationRows, InferenceServing, SamplingParams, TokenEvent


def _inference_bytes(engine):
    """Keep measured KV allocation separate from the engine's capacity plan."""
    plan = engine.plan
    persistent = (*plan.persistent_bytes, *plan.host_persistent_bytes)
    declared = {f"persistent.{key}": value for key, value in persistent if value is not None}
    declared["persistent.host_backing"] = plan.host_backing_bytes
    return {"observed": {"persistent.kv_pool": engine.cache.nbytes if engine.cache is not None else 0},
            "declared": declared,
            "estimated": {f"max_call.{key}": value for key, value in plan.call_payload_bytes}}


def _eager_logits(engine, contexts, start):
    """Score a dense GPT on CPU without cached attention, an adapter call or generation selection."""
    import torch
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from tierweave.modeling.gpt import build_gpt

    adapter = engine.adapter
    template = adapter.module
    with (torch.no_grad(), torch.autocast("cpu", enabled=False), torch.device("cpu"),
          torch.random.fork_rng(devices=[])):
        if isinstance(template.config, NanoGPTConfig):
            model = build_model(template.config, attention="eager")
            # The engine can expose only the tokenizer's prefix of a padded vocabulary.
            forward_kwargs = {"output_vocab_size": engine.limits.vocab_size}
        else:
            layers = tuple(replace(layer, attention="eager") for layer in template.layer_components)
            model = build_gpt(template.config, replace(template.components, attention="eager"),
                              layer_components=layers)
            forward_kwargs = {}
        model.to(dtype=adapter.output_dtype).eval()
        # The model template may be on meta or have different weights. Copy
        # the actual version under a reader lease before the full forward.
        lease = engine.weights.acquire_weights(adapter.parameter_keys, engine.model_version)
        try:
            # Copy each unique parameter once, including the tied nanoGPT embedding/head.
            parameters = dict(model.named_parameters())
            if parameters.keys() != adapter.parameter_names.keys():
                raise ValueError("The reference model and the engine must have matching parameters")
            for name, key in adapter.parameter_names.items():
                parameters[name].copy_(lease.tensors[key])
        finally:
            engine.weights.release_weights(lease)
        return model(contexts, **forward_kwargs)[:, start:].contiguous().unbind(1)


def prefix_reuse_case(engine: Any, prompt: Any, continuation: Any, *,
                      rtol: float = 1e-5, atol: float = 1e-5) -> BenchmarkCase:
    """Compare independent prefill with a single prefill and explicit KV fork.

    Borrow one idle local engine with enough pages for the independent batch.
    The CPU int64 prompt [1, P] is common to all B branches. Continuation
    [B, D] supplies fixed decode inputs, so a logit discrepancy never changes
    subsequent inputs. D=0 isolates prefill and branch creation.
    With verify_timed, the engine must use a dense GPT compatible with
    eager attention. A separate full-context forward checks both strategies.
    """
    import torch

    cache = engine.cache
    if engine.parallel is not None or cache is None:
        raise ValueError("Prefix reuse requires a local engine with a KV cache")
    if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.long
               and t.ndim == 2 for t in (prompt, continuation)):
        raise ValueError("prompt and continuation must be CPU int64 matrices")
    branches, steps = continuation.shape
    length = prompt.shape[1]
    if prompt.shape[0] != 1 or length < 1 or branches < 2:
        raise ValueError("Expected one nonempty prompt and at least two continuation rows")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    if branches > engine.max_batch_size or branches * length > engine.max_batch_tokens:
        raise ValueError("Independent prefill exceeds the engine batch limits")
    if length + steps > engine.limits.max_seq_len:
        raise ValueError("Prompt and continuation exceed max_seq_len")
    page_size = cache.page_size
    independent_pages = branches * math.ceil((length + steps) / page_size)
    shared_pages = (math.ceil(length / page_size) if steps == 0 else
                    length // page_size + branches * math.ceil((length % page_size + steps) / page_size))
    if independent_pages > cache.num_pages:
        raise ValueError("The KV pool must fit the complete independent workload")

    prompt = prompt.clone()
    tokens = tuple(continuation[:, i:i + 1].clone(memory_format=torch.contiguous_format) for i in range(steps))
    ids = tuple(f"prefix-reuse-{i}" for i in range(branches))
    rows = GenerationRows(sample=tuple(range(branches)))

    @contextmanager
    def prepare(name):
        if name not in ("independent", "fork"):
            raise ValueError(f"Unknown prefix reuse strategy {name!r}")
        if cache.used_pages:
            raise ValueError("Prefix reuse requires an empty KV cache")
        shared = name == "fork"
        initial = ids[:1] if shared else ids
        inputs = prompt if shared else prompt.expand(branches, -1).contiguous()
        prefill_rows = GenerationRows(sample=tuple(range(len(initial))))
        metadata = {}
        live = []

        def release():
            failure, retained = None, []
            while live:
                identifier = live.pop()
                try:
                    engine.release(identifier)
                except BaseException as error:
                    retained.append(identifier)
                    if failure is None:
                        failure = error
            live.extend(reversed(retained))
            if failure is not None:
                raise failure

        def prefill():
            for identifier in initial:
                engine.create(identifier)
                live.append(identifier)
            _, first = engine.generation_step(initial, inputs, phase="prefill", rows=prefill_rows)
            return first

        def fork():
            if shared:
                # The parent continues as branch zero, including when the tail needs COW.
                engine.fork(ids[0], ids[1:])
                live.extend(ids[1:])

        def run():
            first = prefill()
            fork()
            scores = [first]
            for token in tokens:
                _, output = engine.generation_step(ids, token, phase="decode", rows=rows)
                scores.append(output)
            return scores

        def validate_sample(scores):
            if not isinstance(scores, list) or len(scores) != steps + 1:
                raise ValueError(f"Expected prefill logits and {steps} decode results")
            for index, logits in enumerate(scores):
                shape = (len(initial) if index == 0 else branches, engine.limits.vocab_size)
                if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                        or logits.shape != shape or logits.dtype != engine.adapter.output_dtype
                        or not logits.isfinite().all().item()):
                    raise ValueError(f"Expected finite CPU logits of shape {shape} at step {index}")
            for key in ids:
                committed = engine.cached_length(key)
                if committed != length + steps:
                    raise ValueError(f"{key} committed {committed} tokens, expected {length + steps}")
            expected_pages = shared_pages if shared else independent_pages
            if cache.used_pages != expected_pages:
                raise ValueError(f"{name} used {cache.used_pages} KV pages, expected {expected_pages}")

        def snapshot(scores):
            lengths = [engine.cached_length(key) for key in ids]
            metadata["kv_pages"] = cache.used_pages
            # Fork transfers KV only. Every branch's first prediction uses the parent's logits.
            if shared:
                scores[0] = scores[0].expand(branches, -1)
            # A short prefix can become entirely private after tail COW. Probe
            # its sharing before decode separately, without inspecting timed calls.
            release()
            prefill()
            metadata["prefill_tokens"] = sum(engine.cached_length(key) for key in initial)
            metadata["prefill_pages"] = cache.used_pages
            fork()
            metadata["fork_pages"] = cache.used_pages
            prefix_lengths = [engine.cached_length(key) for key in ids]
            return {"scores": scores, "lengths": lengths, "prefix_lengths": prefix_lengths,
                    "metadata": dict(metadata), "strategy": name}

        try:
            yield PreparedBenchmark(run=run, before_each=release, validate_sample=validate_sample,
                                    snapshot=snapshot, metadata=metadata,
                                    resource_bytes=lambda: _inference_bytes(engine))
        except BaseException as error:
            try:
                release()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            release()

    def compare_logits(expected, observed, prefix=""):
        names = ("prefill.last", *(f"decode.step.{i}" for i in range(steps)))
        return [_compare_logits(prefix + name, left, right, rtol=rtol, atol=atol)
                for name, left, right in zip(names, expected, observed, strict=True)]

    def compare_reference(reference, actual):
        # Only verify_timed calls this hook. Keep the eager scores on the
        # run's own reference snapshot so later runs of this case start fresh.
        if "eager" not in reference:
            contexts = torch.cat((prompt.expand(branches, -1), *tokens), dim=1)
            reference["eager"] = _eager_logits(engine, contexts, length - 1)
        checks = compare_logits(reference["scores"], actual["scores"])
        checks.extend(compare_logits(reference["eager"], actual["scores"], "eager."))
        checks.extend(compare_logits(reference["eager"], reference["scores"], "eager.anchor."))
        return tuple(checks)

    def compare(reference, actual):
        checks = compare_logits(reference["scores"], actual["scores"])
        if "eager" in reference:
            checks.extend(compare_logits(reference["eager"], actual["scores"], "eager."))
        for observation in (reference, actual):
            shared = observation["strategy"] == "fork"
            prefix_pages = math.ceil(length / page_size) * (1 if shared else branches)
            expected = {"prefill_tokens": length * (1 if shared else branches),
                        "prefill_pages": prefix_pages, "fork_pages": prefix_pages,
                        "kv_pages": shared_pages if shared else independent_pages,
                        "lengths": [length + steps] * branches, "prefix_lengths": [length] * branches}
            measured = {**observation["metadata"], "lengths": observation["lengths"],
                        "prefix_lengths": observation["prefix_lengths"]}
            for field, value in expected.items():
                checks.append(AccuracyCheck(f"{observation['strategy']}.{field}", measured[field] == value,
                    "committed state matches the declared independent or physically shared prefix workload",
                    {"expected": value, "observed": measured[field]}))
        return tuple(checks)

    return BenchmarkCase(
        name="inference.prefix_reuse", reference="independent", variable="prefix_strategy",
        conditions={"branches": branches, "prompt_length": length, "decode_steps": steps,
                    "output_vocab_size": engine.limits.vocab_size,
                    "page_size": cache.page_size, "num_pages": cache.num_pages, "kv_pool_bytes": cache.nbytes,
                    "model_version": engine.model_version, "dtype": str(engine.adapter.output_dtype),
                    "device": str(engine.device), "torch_version": str(torch.__version__),
                    "torch_num_threads": torch.get_num_threads(), "rtol": rtol, "atol": atol},
        metrics=(token_rate(branches * (length + steps),
                            "Logical prompt and continuation tokens, counting the shared prefix per branch"),),
        timing_scope="sequence creation, batched prefill, optional fork and fixed decode through completed "
                     "last-position CPU logits, excluding engine setup and sequence release",
        prepare=prepare, compare=compare, compare_reference=compare_reference,
    )


def run_decode_trace(
    engine: Any, sequence_ids: Sequence[str], prompts: Any, continuation: Any, *,
    warmup: int, prefill_chunk_size: int, clock: Callable[[], float] = perf_counter,
) -> tuple[dict[str, Any], list[Any]]:
    """Append a fixed prompt and continuation to caller-owned cache sequences.

    Each timed decode ends on return of complete CPU logits. The output list
    includes warmup calls so correctness covers the entire continuation.
    """
    ids = tuple(sequence_ids)
    if (prompts.ndim != 2 or continuation.ndim != 2 or not ids or len(set(ids)) != len(ids)
            or prompts.shape[0] != len(ids) or continuation.shape[0] != len(ids) or prompts.shape[1] < 1):
        raise ValueError("Each distinct sequence needs one prompt row and one continuation row")
    if type(warmup) is not int or not 0 <= warmup < continuation.shape[1]:
        raise ValueError("warmup must leave at least one timed decode step")
    if type(prefill_chunk_size) is not int or prefill_chunk_size < 1:
        raise ValueError("prefill_chunk_size must be a positive integer")

    initial_lengths = [engine.cached_length(identifier) for identifier in ids]
    start = clock()
    for offset in range(0, prompts.shape[1], prefill_chunk_size):
        engine.prefill(ids, prompts[:, offset:offset + prefill_chunk_size])
    prefill_seconds = clock() - start

    outputs = []
    start = clock()
    for offset in range(warmup):
        outputs.append(engine.decode(ids, continuation[:, offset:offset + 1]))
    warmup_seconds = clock() - start
    samples = []
    for offset in range(warmup, continuation.shape[1]):
        start = clock()
        output = engine.decode(ids, continuation[:, offset:offset + 1])
        samples.append(clock() - start)
        outputs.append(output)

    appended = prompts.shape[1] + continuation.shape[1]
    for identifier, initial in zip(ids, initial_lengths):
        if engine.cached_length(identifier) != initial + appended:
            raise AssertionError(f"Decode trace did not commit the expected cache length for {identifier!r}")
    return {"prefill_seconds": prefill_seconds, "warmup_seconds": warmup_seconds,
            "samples_seconds": samples}, outputs


def _greedy_burst(serving, requests, clock=None):
    """Observe publications and optionally timestamp them on the producer."""
    class TimedQueue(Queue):
        def __init__(self, capacity):
            super().__init__(maxsize=capacity)
            self.published = []

        def _put(self, event):
            super()._put(event)
            if isinstance(event, TokenEvent):
                self.published.append((clock() if clock is not None else None, event))

    queues = [TimedQueue(params.max_new_tokens + 1) for _, params in requests]
    # Install the queues before the scheduler can publish the first token.
    with serving._condition:
        started = clock() if clock is not None else None
        handles = []
        for index, (prompt, params) in enumerate(requests):
            handle = serving.submit(prompt, params, request_id=f"greedy-{index}")
            handle._events = queues[index]
            handles.append(handle)
    results = [handle.result() for handle in handles]
    for handle in handles:
        handle.retired.result()
    return started, results, queues


def run_greedy_serving(
    engine: Any, prompts: Any, *, steps: int, warmup: int, prefill_chunk_size: int,
    clock: Callable[[], float] = perf_counter,
) -> tuple[dict[str, list[float]], list[tuple[int, ...]]]:
    """Time a burst at the producer's streaming queues, independently of consumer scheduling."""
    if type(steps) is not int or steps < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError("Serving trace requires positive steps and nonnegative warmup")
    if prompts.ndim != 2 or min(prompts.shape) < 1:
        raise ValueError("Serving prompts must be a nonempty [batch, query] tensor")

    rows = prompts.tolist()
    count = 1 + warmup + steps
    params = SamplingParams(max_new_tokens=count, seed=0)
    with InferenceServing(engine, max_pending=len(rows), max_batch_size=len(rows),
                          prefill_chunk_size=prefill_chunk_size, token_budget=engine.max_batch_tokens) as serving:
        started, results, queues = _greedy_burst(serving, [(row, params) for row in rows], clock)
    ttft, inter_token = [], []
    for result, queue in zip(results, queues):
        times = [time for time, _ in queue.published]
        if result.finish_reason != "length" or len(times) != count or len(result.token_ids) != count:
            raise AssertionError("Greedy serving trace must publish every requested token")
        ttft.append(times[0] - started)
        inter_token.extend(times[index] - times[index - 1] for index in range(warmup + 1, count))
    return {"ttft_seconds": ttft, "inter_token_seconds": inter_token}, [result.token_ids for result in results]


def _compare_logits(name: str, expected: Any, observed: Any, *, rtol: float, atol: float) -> AccuracyCheck:
    check = compare_tensors(name, expected, observed, rtol=rtol, atol=atol)
    if check.metrics["nonfinite"] == 0:
        differences = (expected.argmax(-1) != observed.argmax(-1)).sum().item()
        check = replace(check, metrics={**check.metrics, "argmax_differences": differences})
    return check


def compare_decode_logits(reference: Sequence[Any], actual: Sequence[Any], *,
                          rtol: float, atol: float) -> tuple[AccuracyCheck, ...]:
    """Check full logits at each continuation step and count changes to greedy decisions."""
    import torch

    if not reference and not actual:
        return (AccuracyCheck("decode", False, "at least one decode step", {}),)
    checks = []
    for index, (expected, observed) in enumerate(zip_longest(reference, actual)):
        name = f"decode.step.{index}"
        if index >= len(reference) or index >= len(actual):
            checks.append(AccuracyCheck(name, False, "both traces contain this decode step",
                                        {"reference_steps": len(reference), "actual_steps": len(actual)}))
            continue
        if not all(isinstance(t, torch.Tensor) and t.is_floating_point() and t.device.type == "cpu"
                   and t.ndim == 3 and t.shape[1] == 1 and t.numel() > 0 for t in (expected, observed)):
            checks.append(AccuracyCheck(name, False, "both traces contain floating CPU logits of shape [batch, 1, vocab]",
                                        {"reference_shape": list(getattr(expected, "shape", ())),
                                         "actual_shape": list(getattr(observed, "shape", ()))}))
            continue
        checks.append(_compare_logits(name, expected, observed, rtol=rtol, atol=atol))
    return tuple(checks)


def compare_greedy_sequences(reference: Sequence[Sequence[int]],
                             actual: Sequence[Sequence[int]]) -> tuple[AccuracyCheck, ...]:
    """Check complete published token IDs in request order, including missing requests."""
    if not reference and not actual:
        return (AccuracyCheck("greedy", False, "at least one completed request", {}),)
    checks = []
    for row, (expected, observed) in enumerate(zip_longest(reference, actual)):
        expected_length = 0 if expected is None else len(expected)
        observed_length = 0 if observed is None else len(observed)
        matches = (expected_length > 0 and expected_length == observed_length and
                   tuple(expected) == tuple(observed))
        checks.append(AccuracyCheck(f"greedy.request.{row}", matches, "identical published token IDs",
                                    {"reference_tokens": expected_length, "actual_tokens": observed_length}))
    return tuple(checks)


def summarize_decode_accuracy(
    repeats: Sequence[tuple[Sequence[AccuracyCheck], Sequence[AccuracyCheck]]],
) -> dict[str, Any]:
    """Aggregate (logit, greedy sequence) checks while retaining each failed observation.

    The maximum error and total argmax differences cover every step of every
    repeat. If any required value is unavailable, the corresponding aggregate
    is unknown. Repeat and step indices start at zero.
    """
    if not repeats or any(not logits or not greedy for logits, greedy in repeats):
        raise ValueError("Each measured repeat needs both logit and greedy checks")
    failures = []
    errors, differences = [], []
    greedy_mismatches = 0
    for index, (logits, greedy) in enumerate(repeats):
        for check in (*logits, *greedy):
            if not check.passed:
                failures.append({"repeat": index, **asdict(check)})
        errors.extend(check.metrics.get("max_abs_error") for check in logits)
        differences.extend(check.metrics.get("argmax_differences") for check in logits)
        greedy_mismatches += sum(not check.passed for check in greedy)
    return {"accuracy_passed": not failures, "accuracy_failures": failures,
            "max_abs_logit_error": max(errors) if None not in errors else None,
            "argmax_differences": sum(differences) if None not in differences else None,
            "greedy_sequence_mismatches": greedy_mismatches}


__all__ = ("prefix_reuse_case", "run_decode_trace", "run_greedy_serving", "compare_decode_logits",
           "compare_greedy_sequences", "summarize_decode_accuracy")
