"""Opt-in real two-GPU queue correctness smoke test; never installs dependencies.

Run in an existing NCCL 2.26+ environment:
TIERWEAVE_RUN_NCCL_TESTS=1 python -m unittest discover -s tests -p test_nccl_communication_queues.py
This checks completion/numerics in both modes, not a throughput target.
"""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest


def _queue_worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    from tierweave.compiler import certify_rank_graph, describe_rank_graph
    from tierweave.core import (
        CommunicationCall, GroupRegistry, GroupSpec, Lane, ParallelTopology,
        SchedulingPolicy, Task, TaskGraph,
    )
    from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend, prepare_nccl_environment

    torch.cuda.set_device(rank)
    capability = prepare_nccl_environment()
    if not capability.supported:
        raise AssertionError(capability.reason)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    mesh = ParallelTopology(GroupRegistry(2, (
        GroupSpec("left", "custom", (0, 1)), GroupSpec("right", "custom", (0, 1)),
    )))
    groups, control = None, None
    try:
        groups = ProcessGroups.create(mesh, timeout=timedelta(seconds=30))
        control = dist.new_group(ranks=[0, 1], backend="gloo", timeout=timedelta(seconds=30))
        communicator = Communicator(groups)
        manifests = {peer: tuple(CommunicationCall(
            ordinal, queue, "all_reduce_sum", (1024,), "float32", communication_queue=queue,
        ) for ordinal, queue in enumerate(("left", "right", "left"))) for peer in range(2)}
        for concurrent in (False, True):
            with TorchBackend(f"cuda:{rank}") as backend:
                backend.configure_communication(groups, concurrent=concurrent)
                graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=8),
                                  communication_concurrency=concurrent)
                graph.add(Task("input0", Lane.COMPUTE,
                               lambda ctx: torch.full((1024,), float(rank + 1), device=backend.device)))
                graph.add(Task("input1", Lane.COMPUTE,
                               lambda ctx: torch.full((1024,), float(10 * (rank + 1)), device=backend.device)))
                for ordinal, (name, queue, source) in enumerate((
                    ("a", "left", "input0"), ("b", "right", "input1"), ("c", "left", "a"),
                )):
                    def reduce(ctx, queue=queue, source=source):
                        return communicator.all_reduce(ctx, ctx.get(source), group=queue)
                    graph.add(Task(name, Lane.COMM, reduce, dependencies=(source,),
                                   communication_order=ordinal, communication_queue=queue))
                descriptions = [None, None]
                dist.all_gather_object(descriptions, describe_rank_graph(graph), group=control)
                graph = certify_rank_graph(mesh, rank, graph, dict(enumerate(descriptions)), manifests)
                result = Executor(backend, max_in_flight=8).run(graph, outputs=("b", "c"))
                torch.testing.assert_close(result.outputs["b"], torch.full((1024,), 30.0, device=backend.device))
                torch.testing.assert_close(result.outputs["c"], torch.full((1024,), 6.0, device=backend.device))
                dist.barrier(group=control)
    finally:
        if groups is not None:
            groups.close()
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


@unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_NCCL_TESTS") == "1", "Real NCCL smoke test is opt-in")
class ExistingNcclQueueTests(unittest.TestCase):
    def test_two_communicators_complete_with_correct_values_in_both_modes(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not installed (no installation attempted)")
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as multiprocessing

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            self.skipTest("Requires two existing CUDA devices and NCCL")
        from tierweave.runtime.communication_policy import _nccl_version
        version = _nccl_version(torch)
        if version is None or version < (2, 26, 0):
            self.skipTest("Requires loaded NCCL 2.26 or newer")
        if os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") not in (None, "1"):
            self.skipTest("Implicit launch ordering was explicitly disabled")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            children = multiprocessing.spawn(_queue_worker, args=(rendezvous,), nprocs=2, join=False)
            deadline = time.monotonic() + 120
            try:
                while not children.join(timeout=1):
                    if time.monotonic() >= deadline:
                        self.fail("NCCL queue smoke test exceeded its 120-second deadline")
            finally:
                for child in children.processes:
                    if child.is_alive():
                        child.terminate()
                for child in children.processes:
                    child.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
