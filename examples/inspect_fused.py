"""Describe fused distributed tasks; no kernels or runtime imports are used.

This example is a metadata demonstration, not a bundled fused implementation.
Run later in an existing compatible Python environment. It installs nothing.
"""
from __future__ import annotations

from tierweave.compiler import certify_distributed_graphs, describe_execution_plan
from tierweave.core import (
    CommunicationCall, FusedOpContract, Lane, ParallelMesh, SchedulingPolicy, Task, TaskGraph,
)


def unavailable(context):
    raise RuntimeError("Metadata example only: register a real fused implementation before execution")


def main() -> None:
    mesh = ParallelMesh(2, 1)
    policy = SchedulingPolicy(capacities={"link/budget": 2}, max_in_flight=4)
    contracts = (
        FusedOpContract("example.matmul_reduce.v1", "world", "matrix=16x16;dtype=float32;sum",
                        ordering="launch", launch_domain="example.isolated_contexts.v1"),
        FusedOpContract("example.matmul_reduce.v1", "world", "matrix=32x32;dtype=float32;sum",
                        ordering="launch", launch_domain="example.isolated_contexts.v1"),
    )
    graphs = {}
    manifests = {}
    for rank in range(mesh.world_size):
        graph = TaskGraph(scheduling=policy)
        graph.add(Task("input", Lane.H2D, unavailable))
        for order, (contract, lane) in enumerate(zip(contracts, (Lane.COMPUTE, Lane.AUX_COMPUTE))):
            graph.add(Task(f"fused{order}", lane, unavailable, ("input",),
                           resources={"link/budget": 1}, communication_order=order, fused=contract))
        graph.add(Task("consume", Lane.CPU, unavailable, ("fused0", "fused1")))
        graphs[rank] = graph
        manifests[rank] = tuple(
            CommunicationCall(order, "world", "fused", (), "fused", fused=contract)
            for order, contract in enumerate(contracts)
        )
    certified = certify_distributed_graphs(mesh, graphs, manifests)
    print(describe_execution_plan(certified, mesh=mesh, manifests=manifests).to_json(indent=2))


if __name__ == "__main__":
    main()
