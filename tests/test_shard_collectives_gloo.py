"""Two-rank admission and completion of explicitly selected blocking references."""
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tierweave.core import CommunicationCall, GroupSpec, Lane, ParallelMesh, Task, TaskGraph
from tierweave.core.collectives import CpuCommunicationPlan
from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=35))
    try:
        mesh = ParallelMesh(2, 1, extra_groups=(GroupSpec("transfer", "custom", (0, 1)),))
        with closing(ProcessGroups.create(mesh, backend="gloo")) as groups, TorchBackend("cpu") as backend:
            groups.configure_cpu(CpuCommunicationPlan(()))
            _check_routes(rank, groups, backend)
    finally:
        dist.destroy_process_group()


def _check_routes(rank, groups, backend):
    import torch
    import torch.distributed as dist

    check = unittest.TestCase()
    choices = {"reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}
    comm = Communicator(groups, implementations={"transfer": choices}, cpu_implementations={"world": choices})
    source = torch.arange(12, dtype=torch.float32).reshape(4, 3) + rank * 100
    expected = torch.arange(12, dtype=torch.float32).reshape(4, 3) * 2 + 100
    capacity = {"communication_temporary_bytes": source.nbytes}
    for domain, lane, group in (("device", Lane.COMM, "transfer"), ("cpu", Lane.CPU_COMM, "world")):
        rs = CommunicationCall(0, group, "reduce_scatter", (4, 3), "float32", output_shape=(2, 3),
                               rank_order=(0, 1), reduction="sum", domain=domain, temporary_bytes=source.nbytes)
        ag = CommunicationCall(1, group, "all_gather_into_tensor", (2, 3), "float32", output_shape=(4, 3),
                               rank_order=(0, 1), domain=domain)
        for bad in (replace(rs, temporary_bytes=source.nbytes - 1), replace(rs, rank_order=(1, 0)),
                    replace(ag, shape=(3, 3), output_shape=(6, 3))):
            calls = [rs, ag]
            if rank == 1:
                calls[bad.order] = bad
            with check.assertRaises(ValueError):
                comm.preflight(calls, control_group=dist.group.WORLD)

        if lane is Lane.COMM:
            with check.assertRaisesRegex(ValueError, "execution device"):
                comm.preflight((rs, ag), control_group=dist.group.WORLD,
                               execution_device=torch.device("cuda:0") if rank else backend.device)
        comm.preflight((rs, ag), control_group=dist.group.WORLD, execution_device=backend.device)
        shard = torch.empty(rs.output_shape)
        output = torch.empty_like(source)
        graph = TaskGraph()
        graph.add(Task("scatter", lane, lambda ctx: comm.shard_collective(ctx, rs, shard, source),
                       communication_order=rs.order, resources=capacity))
        graph.add(Task("gather", lane, lambda ctx: comm.shard_collective(ctx, ag, output, ctx.get("scatter")),
                       ("scatter",), communication_order=ag.order))
        graph.add(Task("retire", Lane.CPU, lambda ctx: ctx.get("gather").clone(), ("gather",)))
        result = Executor(backend, capacities=capacity).run(graph, outputs=("retire",))
        torch.testing.assert_close(source, torch.arange(12.).reshape(4, 3) + rank * 100)
        torch.testing.assert_close(shard, expected.chunk(2)[rank])
        torch.testing.assert_close(result.outputs["retire"], expected)

    with check.assertRaisesRegex(ValueError, "Explicitly select"):
        comm.preflight((replace(ag, domain="device"),), control_group=dist.group.WORLD)
    # Even an unused extra choice must agree. No tensor collective is posted here.
    other = Communicator(groups, implementations={"transfer": choices})
    with check.assertRaisesRegex(ValueError, "selections differ"):
        (other if rank else comm).preflight((), control_group=dist.group.WORLD)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ShardCollectiveGlooTests(unittest.TestCase):
    def test_explicit_reference_routes_and_collective_rejection(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=2)
