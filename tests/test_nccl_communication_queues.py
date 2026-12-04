"""CUDA host-order checks and opt-in real NCCL execution; never installs dependencies.

Run in an existing NCCL 2.26+ environment:
TIERWEAVE_RUN_NCCL_TESTS=1 python -m unittest discover -s tests -p test_nccl_communication_queues.py
Two GPUs cover ordinary queues; four GPUs additionally cover nested TP2/EP4
training with native and official Torch attention. These check completion and
numerics, not a throughput target. The fake CUDA ordering test runs on CPU.
"""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest


class OverlappingCudaLaunchOrderTests(unittest.TestCase):
    def test_tp_two_ep_four_keeps_host_order_with_rank_dependent_priorities(self):
        from types import SimpleNamespace
        from tierweave.compiler import certify_distributed_graphs
        from tierweave.core import (
            CommunicationCall, FusedOpContract, GroupRegistry, GroupSpec, Lane,
            ParallelTopology, SchedulingPolicy, Task, TaskGraph,
        )
        from tierweave.runtime import CommunicationCapability, Executor, FusedImplementation
        from tests.test_fused_runtime import _Stream, backend_fixture

        topology = ParallelTopology(GroupRegistry(4, (
            GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)),
            GroupSpec("ep", "ep", (0, 1, 2, 3)),
        )))
        implementation = FusedImplementation("test.tp", lambda ctx: None, lanes=(Lane.COMPUTE,))
        for concurrent in (False, True):
            with self.subTest(concurrent=concurrent):
                graphs, manifests, launches = {}, {}, {rank: [] for rank in range(4)}
                for rank in range(4):
                    tp = f"tp/{rank // 2}"
                    graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=8),
                                      communication_concurrency=concurrent)
                    calls = []
                    for index, (name, group, ordinal) in enumerate((
                        ("tp-before", tp, rank // 2), ("ep-dispatch", "ep", 2),
                        ("tp-after", tp, 3 + rank // 2), ("ep-combine", "ep", 5),
                    )):
                        fused = FusedOpContract("test.tp", group, name) if group == tp else None

                        def record(ctx, rank=rank, group=group):
                            launches[rank].append((group, ctx.task_id, ctx.communication_order))

                        graph.add(Task(name, Lane.COMPUTE if fused else Lane.COMM, record,
                            communication_order=ordinal, fused=fused,
                            communication_queue=None if fused else group,
                            priority=(index if rank % 2 else -index),
                            estimated_seconds=(index + 1) * (rank + 1)))
                        calls.append(CommunicationCall(ordinal, group, "fused", (), "fused", fused=fused)
                            if fused else CommunicationCall(ordinal, group, "all_to_all", (4,), "float32",
                                input_splits=(1,) * 4, output_splits=(1,) * 4, communication_queue=group))
                    graphs[rank], manifests[rank] = graph, tuple(calls)
                certified = certify_distributed_graphs(topology, graphs, manifests)
                for rank, graph in certified.items():
                    backend, cuda, log = backend_fixture((implementation,), delays=(rank + 1, 4 - rank, 2, 0))
                    backend.device.index = rank
                    groups = SimpleNamespace(rank=rank,
                        specs={group.name: group for group in topology.groups()},
                        handles={group.name: object() for group in topology.groups()},
                        communication_capability=lambda: CommunicationCapability(True, "test", (2, 26, 0)))

                    def make_stream(**kwargs):
                        stream = _Stream("ep-queue", log)
                        stream.wait_stream = lambda other: None
                        return stream

                    cuda.Stream = make_stream
                    with backend:
                        backend.configure_communication(groups, concurrent=concurrent)
                        Executor(backend, max_in_flight=8).run(graph)
                    self.assertEqual([item[1] for item in launches[rank]],
                                     ["tp-before", "ep-dispatch", "tp-after", "ep-combine"])
                    # Fused operations are whole-task boundaries even when
                    # ordinary communication uses an independent CUDA queue.
                    ep_stream = "ep-queue" if concurrent else Lane.COMM
                    self.assertIn(("wait_event", ep_stream, cuda.events[0]), log)
                    self.assertIn(("wait_event", Lane.COMPUTE, cuda.events[1]), log)
                    self.assertIn(("wait_event", ep_stream, cuda.events[2]), log)
                for group in topology.groups():
                    if group.name == "world":
                        continue
                    sequences = [[item for item in launches[rank] if item[0] == group.name]
                                 for rank in group.ranks]
                    self.assertTrue(all(sequence == sequences[0] for sequence in sequences))


def _tp_ep_worker(rank, rendezvous, torch_parallel):
    from tests.test_tp_ep_training import _worker

    _worker(rank, rendezvous, torch_parallel=torch_parallel, cuda=True)


@unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_NCCL_TESTS") == "1", "Real NCCL smoke test is opt-in")
class ExistingNcclTpEpTrainingTests(unittest.TestCase):
    def test_nested_tp_two_ep_four_matches_dense_training(self):
        if any(importlib.util.find_spec(name) is None for name in ("torch", "numpy")):
            self.skipTest("Requires existing PyTorch and NumPy")
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as multiprocessing

        if (not torch.cuda.is_available() or torch.cuda.device_count() < 4
                or not dist.is_nccl_available() or not dist.is_gloo_available()):
            self.skipTest("Requires four existing CUDA devices, NCCL and Gloo")
        for torch_parallel in (False, True):
            with self.subTest(torch_parallel=torch_parallel), tempfile.TemporaryDirectory() as directory:
                rendezvous = (Path(directory) / "rendezvous").as_uri()
                children = multiprocessing.spawn(_tp_ep_worker, args=(rendezvous, torch_parallel),
                                                 nprocs=4, join=False)
                deadline = time.monotonic() + 180
                try:
                    while not children.join(timeout=1):
                        if time.monotonic() >= deadline:
                            self.fail("TP2/EP4 NCCL training exceeded its 180-second deadline")
                finally:
                    for child in children.processes:
                        if child.is_alive():
                            child.terminate()
                    for child in children.processes:
                        child.join(timeout=5)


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
