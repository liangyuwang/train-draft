"""Forward-only PP graph policy over shared graph, transport and completion.

One bounded batch crosses the stages in order. This first schedule has no
overlapping microbatches. Each stage's outcome and every destination allocation
are agreed before posting the next transfer; KV publication remains the engine's
one all-rank transaction. No training schedule or backward state is involved.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable

from ...core.fused import FusedOpContract, SchedulingPolicy
from ...core.graph import Lane, Task, TaskGraph
from ..backends.distributed import NATIVE_DISTRIBUTED_FORWARD, NATIVE_PIPELINE_TRANSFER
from ..backends.generation import generation_output
from ..contracts import DistributedExecution
from .graph import certify_execution_graph


def _compute_stage(engine, stage, source, context):
    result, error = None, None
    try:
        inputs, views = context.get("pipeline.prepare")
        if engine.parallel.rank == stage:
            if source is not None:
                inputs = context.get(source)
            _, reservation, lease, _, rows = context.bindings
            result = engine.adapter.forward(inputs, lease, positions=reservation.positions, cache=views)
            if rows is not None and stage == engine.parallel.group.size - 1:
                result = generation_output(result, rows, (*inputs.shape[:2], engine.limits.vocab_size))
    except BaseException as cause:
        error = cause
    engine._agree("pipeline.compute", (stage,), error=error)
    return result


def _transfer_generation(engine, stage, source, context, rows):
    """Return just the requested last-stage results to the scheduling rank."""
    if stage == 0:
        return context.get(source)
    rank = engine.parallel.rank
    parts = (None, None)
    error = None
    try:
        if rank in (0, stage):
            ids, scores = context.get(source) if rank == stage else parts
            if rows.greedy:
                ids = engine._pipeline.prepare(context, ids, (len(rows.greedy),), context.backend.torch.int64)
            if rows.sample:
                scores = engine._pipeline.prepare(context, scores, (len(rows.sample), engine.limits.vocab_size),
                                                  engine.adapter.output_dtype)
            parts = (ids, scores)
    except BaseException as cause:
        error = cause
    # Both receives must be ready before either corresponding send is posted.
    engine._agree("pipeline.transfer", (stage, True), error=error)
    for part in parts:
        if part is not None:
            if rank == stage:
                engine._pipeline.send(context, part, 0)
            else:
                engine._pipeline.receive(context, part, stage)
    return parts if rank == 0 else (None, None)


def _transfer(engine, stage, source, context, *, logits=False):
    tokens, _, _, _, rows = context.bindings
    if logits and rows is not None:
        return _transfer_generation(engine, stage, source, context, rows)
    rank = engine.parallel.rank
    width = engine.limits.vocab_size if logits else engine.parallel.pipeline.hidden_size
    tensor, error = None, None
    try:
        if logits or rank in (stage, stage + 1):
            value = context.get(source) if rank == stage else None
            tensor = engine._pipeline.prepare(context, value, (*tokens.shape, width), engine.adapter.output_dtype)
    except BaseException as cause:
        error = cause
    engine._agree("pipeline.transfer", (stage, logits), error=error)
    if logits:
        return engine._pipeline.broadcast(context, tensor, stage)
    if rank == stage:
        engine._pipeline.send(context, tensor, stage + 1)
    elif rank == stage + 1:
        return engine._pipeline.receive(context, tensor, stage)
    return None


def build_pipeline_graph(parallel: DistributedExecution, prepare: Callable[..., Any],
                         compute_stage: Callable[..., Any], transfer_stage: Callable[..., Any],
                         download: Callable[..., Any]) -> TaskGraph:
    """Describe forward stages without acquiring engine or invocation resources.

    Execution binds the callbacks to its engine; allocation-free previews use
    the same topology and discard actions through the shared compiler preview.
    """
    if not isinstance(parallel, DistributedExecution) or parallel.pipeline is None:
        raise ValueError("Pipeline graph requires an explicit pipeline execution")
    graph = TaskGraph(scheduling=SchedulingPolicy())
    compute = FusedOpContract(NATIVE_DISTRIBUTED_FORWARD, parallel.group.name, parallel.signature)
    transfer = FusedOpContract(NATIVE_PIPELINE_TRANSFER, parallel.group.name, parallel.signature)
    graph.add(Task("pipeline.prepare", Lane.COMPUTE, prepare,
                   communication_order=0, fused=compute))
    previous, ordinal = "pipeline.prepare", 1
    for stage in range(parallel.group.size):
        name = f"pipeline.stage{stage}"
        source = None if stage == 0 else previous
        graph.add(Task(name, Lane.COMPUTE, partial(compute_stage, stage, source),
                       tuple(dict.fromkeys((previous, "pipeline.prepare"))),
                       communication_order=ordinal, fused=compute))
        ordinal += 1
        last = stage == parallel.group.size - 1
        previous = "pipeline.logits" if last else f"pipeline.transfer{stage}"
        graph.add(Task(previous, Lane.COMM, partial(transfer_stage, stage, name, logits=last),
                       (name,), communication_order=ordinal, fused=transfer))
        ordinal += 1
    graph.add(Task("logits", Lane.D2H, download, dependencies=(previous,)))
    return certify_execution_graph(graph, parallel)
