"""Complete two reductions and an independent projection under different schedules."""
from __future__ import annotations

from contextlib import ExitStack

from tierweave.core.comparison import Metric, logical_bandwidth
from tierweave.benchmarking import BenchmarkNotApplicable
from tierweave.benchmarking.groups import group_case
from tierweave.benchmarking.backends.torch import validate_device
from tierweave.compiler import certify_distributed_graphs
from tierweave.core import (
    CommunicationCall, GroupRegistry, GroupSpec, Lane, ParallelTopology, SchedulingPolicy, Task, TaskGraph,
)
from tierweave.core.comparison import Trial

_WORKLOAD = "runtime.communication_overlap"
_QUEUES = ("left", "right")
_CANDIDATES = ("overlap", "multi_queue")


def _schedule(mesh, rank, communicator, buffers, x, weight, name):
    graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=3), communication_concurrency=name == "multi_queue")
    calls = []
    for order, queue in enumerate(_QUEUES):
        def reduce(context, key=queue):
            return communicator.all_reduce(context, buffers[key], group=key)

        graph.add(Task(queue, Lane.COMM, reduce, communication_queue=queue, communication_order=order))
        calls.append(CommunicationCall(order, queue, "all_reduce_sum", tuple(buffers[queue].shape),
                                       "float32", communication_queue=queue))
    graph.add(Task("projection", Lane.COMPUTE, lambda context: x @ weight,
                   dependencies=_QUEUES if name == "serial" else ()))
    # Every participant constructs the same schedule and shape, checked by
    # the group runner before setup. The only rank-specific data are values.
    ranks = range(mesh.world_size)
    return certify_distributed_graphs(mesh, dict.fromkeys(ranks, graph), dict.fromkeys(ranks, tuple(calls)))[rank]


def overlap_case(*, elements, rows, width, device="cpu", seed=2026, process_group=None):
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected seed in [0, 2**63)")
    if any(type(n) is not int or n < 1 for n in (elements, rows, width)):
        raise ValueError("Expected positive integers for elements, rows and width")

    def prepare(name, group, target, rank, size, precision, seed):
        import torch
        import torch.distributed as dist
        from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend

        ranks = tuple(range(size))
        if tuple(dist.get_process_group_ranks(group)) != ranks:
            return "Runtime groups require consecutive global ranks starting at zero"
        if name == "multi_queue" and target.type != "cuda":
            return "Concurrent communication queues require a supported NCCL runtime"

        def operand(shape, stream):
            generator = torch.Generator(device="cpu").manual_seed((seed + stream) % 2**63)
            values = torch.randint(-2, 3, shape, device="cpu", generator=generator)
            return values.to(device=target, dtype=getattr(torch, precision or "float32"))

        def source(peer, index):
            return operand((elements,), 2 * peer + index)

        x, weight = operand((rows, width), 2 * size), operand((width, width), 2 * size + 1)
        if precision is not None:
            def expected():
                results = {key: sum(source(peer, i) for peer in ranks) for i, key in enumerate(_QUEUES)}
                return dict(results, projection=x @ weight)

            def formula():
                results = {key: torch.stack([source(peer, i) for peer in ranks]).sum(0)
                           for i, key in enumerate(_QUEUES)}
                return dict(results, projection=torch.einsum("ri,ij->rj", x, weight))

            return Trial(expected, formula=formula)

        initial = {key: source(rank, i) for i, key in enumerate(_QUEUES)}
        buffers = {key: torch.empty_like(value) for key, value in initial.items()}
        mesh = ParallelTopology(GroupRegistry(size, tuple(GroupSpec(key, "custom", ranks) for key in _QUEUES)))
        resources = ExitStack()
        executor = graph = None
        concurrent = name == "multi_queue"

        def start():
            nonlocal executor, graph
            groups = ProcessGroups.create(mesh, backend=dist.get_backend(group),
                                          parent_group=None if group is dist.group.WORLD else group)
            resources.callback(groups.close)
            backend = resources.enter_context(TorchBackend(target))
            if concurrent:
                capability = backend.communication_capability(groups)
                if not capability.supported:
                    raise BenchmarkNotApplicable(capability.reason)
            backend.configure_communication(groups, concurrent=concurrent)
            graph = _schedule(mesh, rank, Communicator(groups), buffers, x, weight, name)
            executor = Executor(backend, max_in_flight=3)

        def reset():
            for key, value in initial.items():
                buffers[key].copy_(value)

        def run():
            return executor.run(graph, outputs=(*_QUEUES, "projection")).outputs

        return Trial(run, reset=reset, start=start, close=resources.close,
                     metadata={"concurrent_queues": concurrent, "independent_compute": name != "serial"},
                     resource_bytes=lambda _: {"observed": {
                         "communication.logical_payload": sum(buf.nbytes for buf in buffers.values()),
                         "tensor.parameters": weight.nbytes}})

    return group_case(operation=_WORKLOAD, baseline="serial", candidates=_CANDIDATES,
                      seed=seed, device=device, reference_dtype="float64", performance_baseline="serial",
                      process_group=process_group, prepare=prepare,
                      conditions=dict(elements=elements, rows=rows, width=width, dtype="float32"),
                      metrics=(logical_bandwidth(8 * elements, "Two FP32 all-reduce inputs per rank per graph"),
                               Metric("effective_tflops", "TFLOP/s", "Projection per rank, two FLOPs per multiply-add",
                                      amount=2 * rows * width * width / 1e12, kind="estimated")),
                      timing_scope="completed graph with two all-reduce sums and one independent projection")


def register_overlap(registry):
    def build(point, *, seed, device):
        return overlap_case(**point.definition.parameters, seed=seed, device=device)

    def validate(point):
        spec = point.definition
        if spec.variable is not None or spec.baseline != "serial" or set(spec.parameters) != {"elements", "rows", "width"}:
            raise ValueError("Expected serial baseline and elements, rows and width")
        build(point, seed=0, device="cpu")

    registry.register(_WORKLOAD, build, validate=validate, candidates=_CANDIDATES, distributed=True)
