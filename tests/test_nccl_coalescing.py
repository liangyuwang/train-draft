"""Opt-in two-GPU NCCL batch numerics and asynchronous dependency coverage.

TIERWEAVE_RUN_NCCL_TESTS=1 python -m unittest discover -s tests -p test_nccl_coalescing.py
Uses existing PyTorch/NCCL only. This is correctness coverage, not a speedup or
physical-overlap benchmark; deterministic event/lifetime tests run without GPUs.
"""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest


def _batch_graph(producer, batch, background, consumer):
    from tierweave.core import Lane, SchedulingPolicy, Task, TaskGraph

    graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=8), communication_concurrency=False)
    graph.add(Task("producer", Lane.COMPUTE, producer, priority=4))
    graph.add(Task("batch", Lane.COMM, batch, dependencies=("producer",), priority=3,
                   communication_order=0, communication_queue="world", coalesced=(0, 1, 2)))
    graph.add(Task("background", Lane.COMPUTE, background, dependencies=("producer",), priority=2))
    graph.add(Task("consumer", Lane.COMPUTE, consumer, dependencies=("batch",), priority=1))
    return graph


def _coalescing_worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    from tierweave.compiler import certify_rank_graph, describe_rank_graph
    from tierweave.core import CommunicationCall, ParallelMesh
    from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    mesh = ParallelMesh(2, 1)
    groups, control = None, None
    try:
        groups = ProcessGroups.create(mesh, timeout=timedelta(seconds=30))
        control = dist.new_group(ranks=[0, 1], backend="gloo", timeout=timedelta(seconds=30))
        communicator = Communicator(groups)
        capability = communicator.coalescing_capability(f"cuda:{rank}")
        evidence = [None, None]
        dist.all_gather_object(evidence, (capability.supported, capability.compatibility), group=control)
        if any(not supported for supported, _ in evidence) or evidence[0][1] != evidence[1][1]:
            raise AssertionError(f"NCCL test requires compatible coalescing support: {capability.reason}")
        communicator.configure_coalescing(f"cuda:{rank}", enabled=True)
        shapes = ((257,), (3, 7), (2, 5, 9))
        for operation in ("reduce", "broadcast", "all_reduce_sum", "all_reduce_max"):
            with TorchBackend(f"cuda:{rank}") as backend:
                # Same-PG batching also works with the conservative serial
                # communicator policy; no NCCL 2.26 concurrency prerequisite.
                backend.configure_communication(groups, concurrent=False)
                communicator.validate_coalescing(backend.device)
                calls = tuple(CommunicationCall(
                    index, "world", operation, shape, "float32",
                    root=index % 2 if operation in {"reduce", "broadcast"} else None,
                    communication_queue="world",
                ) for index, shape in enumerate(shapes))
                declaration = CommunicationCall(0, "world", "coalesced", (), "float32",
                                                communication_queue="world", coalesced=calls)
                submissions = []

                def produce(ctx):
                    submissions.append("producer")
                    return tuple(torch.full(shape, float(10 * (rank + 1) + index), device=backend.device)
                                 for index, shape in enumerate(shapes))

                def batch(ctx):
                    submissions.append("batch")
                    return communicator.collective_batch(ctx, ctx.get("producer"), calls=calls)

                def background(ctx):
                    # This action needs no communication completion. Its CUDA
                    # work is submitted on the compute stream after the batch.
                    if submissions[-1] != "batch":
                        raise AssertionError(f"Unexpected launch order: {submissions}")
                    submissions.append("background")
                    matrix = torch.ones((256, 256), device=backend.device)
                    return matrix @ matrix

                def consumer(ctx):
                    submissions.append("consumer")
                    # The backend must join the aggregate completion into this
                    # compute stream before these reads of collective results.
                    return tuple(tensor * 2 for tensor in ctx.get("batch"))

                graph = _batch_graph(produce, batch, background, consumer)
                descriptions = [None, None]
                dist.all_gather_object(descriptions, describe_rank_graph(graph), group=control)
                graph = certify_rank_graph(mesh, rank, graph, dict(enumerate(descriptions)),
                                           {peer: (declaration,) for peer in range(2)})
                if ("batch" in graph.effective_dependencies()["background"]
                        or "batch" not in graph.effective_dependencies()["consumer"]):
                    raise AssertionError("Independent compute and batch consumers have incorrect dependencies")
                result = Executor(backend, max_in_flight=8).run(graph, outputs=("consumer", "background"))
                if submissions != ["producer", "batch", "background", "consumer"]:
                    raise AssertionError(f"Incorrect submission order: {submissions}")
                torch.testing.assert_close(result.outputs["background"],
                                           torch.full((256, 256), 256.0, device=backend.device))
                for index, (value, shape) in enumerate(zip(result.outputs["consumer"], shapes)):
                    if operation == "reduce" and rank != index % 2:
                        continue  # NCCL does not specify nonroot reduce outputs.
                    if operation == "broadcast":
                        expected = 10 * (index % 2 + 1) + index
                    elif operation == "all_reduce_max":
                        expected = 20 + index
                    else:
                        expected = 30 + 2 * index
                    torch.testing.assert_close(value, torch.full(shape, float(expected * 2), device=backend.device))
                dist.barrier(group=control)
    finally:
        if groups is not None:
            groups.close()
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


class CoalescingSmokeMetadataTests(unittest.TestCase):
    def test_smoke_graph_keeps_background_independent_of_collective_completion(self):
        graph = _batch_graph(*(lambda ctx: None for _ in range(4)))
        self.assertEqual(graph.effective_dependencies(), {
            "producer": (), "batch": ("producer",), "background": ("producer",),
            "consumer": ("batch", "background"),
        })
        # Lane FIFO is derived from lexical topological order, not priorities.
        # Both ready tasks follow producer; executor priority submits batch first.
        self.assertGreater(graph.tasks["batch"].priority, graph.tasks["background"].priority)
        self.assertGreater(graph.tasks["background"].priority, graph.tasks["consumer"].priority)


@unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_NCCL_TESTS") == "1", "Real NCCL smoke test is opt-in")
class ExistingNcclCoalescingTests(unittest.TestCase):
    def test_four_collectives_with_varied_shapes_roots_and_compute_consumers(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not installed (no installation attempted)")
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as multiprocessing

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            self.skipTest("Requires two existing CUDA devices and NCCL")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            children = multiprocessing.spawn(_coalescing_worker, args=(rendezvous,), nprocs=2, join=False)
            deadline = time.monotonic() + 120
            try:
                while not children.join(timeout=1):
                    if time.monotonic() >= deadline:
                        self.fail("NCCL coalescing smoke test exceeded its 120-second deadline")
            finally:
                for child in children.processes:
                    if child.is_alive():
                        child.terminate()
                for child in children.processes:
                    child.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
