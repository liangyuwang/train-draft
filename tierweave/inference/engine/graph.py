"""Build the cached-call graph and certify its declared model communication."""
from __future__ import annotations

from typing import Any, Callable

from ...core.fused import FusedOpContract, SchedulingPolicy
from ...core.graph import Lane, Task, TaskGraph
from ..contracts import TensorParallelExecution


def build_execution_graph(compute: Callable[..., Any], download: Callable[..., Any],
                          parallel: TensorParallelExecution | None) -> TaskGraph:
    """Prepare compute/download tasks without acquiring invocation resources.

    The engine owns the bound actions, call admission and actual completion.
    Graph certification only describes their declared collective ordering.
    """
    fused = None
    if parallel is not None:
        from ..backends.distributed import NATIVE_TP_FORWARD

        fused = FusedOpContract(NATIVE_TP_FORWARD, parallel.group.name, parallel.signature)
    graph = TaskGraph(scheduling=SchedulingPolicy() if fused is not None else None)
    graph.add(Task("compute", Lane.COMPUTE, compute,
                   communication_order=0 if fused is not None else None, fused=fused))
    graph.add(Task("logits", Lane.D2H, download, dependencies=("compute",)))
    if parallel is None:
        return graph

    from ...compiler import certify_rank_graph, describe_rank_graph
    from ...core.communication import CommunicationCall, GroupRegistry, GroupSpec, ParallelTopology

    # Certify in group-local coordinates; unrelated WORLD ranks have no tasks.
    # The engine's setup agreement verifies identical descriptions on every rank.
    group = parallel.group
    ranks = tuple(range(group.size))
    topology = ParallelTopology(GroupRegistry(group.size, (GroupSpec(group.name, group.kind, ranks),)))
    description = describe_rank_graph(graph)
    manifest = (CommunicationCall(0, group.name, "fused", (), "fused",
                                  fused=graph.tasks["compute"].fused),)
    return certify_rank_graph(topology, parallel.rank, graph,
        dict.fromkeys(ranks, description), dict.fromkeys(ranks, manifest))


__all__ = ("build_execution_graph",)
