"""PP transport uses shared bindings and runtime-owned completion lifetimes."""
from datetime import timedelta
from importlib import util
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


BACKEND = "tierweave.inference.backends.pipeline"


class PipelineTransportImportTests(unittest.TestCase):
    def test_import_is_inert(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch' or fullname.startswith('tierweave.training'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference.backends.pipeline import PipelineTransport
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class PipelineTransportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.communication import GroupSpec
        from tierweave.core.graph import Lane, TaskContext
        from tierweave.inference.backends.pipeline import PipelineTransport

        self.torch = torch
        self.group = GroupSpec("pp", "pp", (2, 5))
        self.handle = object()
        self.dist = SimpleNamespace(group=SimpleNamespace(WORLD=object()),
            is_initialized=mock.Mock(return_value=True), get_rank=mock.Mock(return_value=0),
            get_process_group_ranks=mock.Mock(side_effect=AssertionError("membership scan")),
            destroy_process_group=mock.Mock(side_effect=AssertionError("borrowed group destroyed")))
        self.work = mock.Mock()
        self.binding = SimpleNamespace(process_group=self.handle, dist=self.dist,
            local_rank=0, backend="gloo", batch_p2p=mock.Mock(return_value=(self.work,)),
            broadcast=mock.Mock(return_value=self.work))
        with mock.patch(f"{BACKEND}.bind_communication", return_value=self.binding) as bind, \
                mock.patch.object(torch.cuda, "current_device", side_effect=AssertionError("CUDA probe")):
            self.transport = PipelineTransport(self.group, self.handle, torch.device("cpu"))
        bind.assert_called_once_with(self.handle, group_spec=self.group, operations=("p2p", "broadcast"))
        self.context = TaskContext("transfer", {}, SimpleNamespace(device=torch.device("cpu"), torch=torch),
                                   lane=Lane.COMM, communication_order=0, communication_queue="pp")

    def test_gloo_rejects_unqualified_cuda_without_reading_a_device(self):
        from tierweave.inference.backends.pipeline import PipelineTransport

        with mock.patch(f"{BACKEND}.bind_communication", return_value=self.binding), \
                mock.patch.object(self.torch.cuda, "current_device", side_effect=AssertionError("CUDA probe")):
            with self.assertRaisesRegex(ValueError, "execution device"):
                PipelineTransport(self.group, self.handle, "cuda")

    def test_preparation_validates_and_contiguizes_before_native_posting(self):
        value = self.torch.arange(24, dtype=self.torch.float32).reshape(2, 4, 3).transpose(1, 2)
        prepared = self.transport.prepare(self.context, value, (2, 3, 4), "float32")
        self.assertTrue(prepared.is_contiguous())
        self.torch.testing.assert_close(prepared, value)
        self.assertIsNot(prepared, value)
        receiver = self.transport.prepare(self.context, None, (2, 3, 4), self.torch.float32)
        self.assertEqual(receiver.shape, value.shape)
        self.assertEqual(receiver.dtype, value.dtype)
        with self.assertRaises(ValueError):
            self.transport.prepare(self.context, value, (2, 3, 5), "float32")
        with self.assertRaises(ValueError):
            self.transport.prepare(self.context, value, (2, 3, 4), "float16")
        self.binding.batch_p2p.assert_not_called()
        self.binding.broadcast.assert_not_called()

    def test_posting_uses_global_peers_and_retains_until_runtime_completion(self):
        value = self.torch.zeros(2, 3, 4)
        for method, direction in ((self.transport.send, "send"), (self.transport.receive, "recv")):
            with self.subTest(direction=direction):
                self.context.works.clear()
                self.context.retained.clear()
                self.assertIs(method(self.context, value, 1), value)
                transfer, = self.binding.batch_p2p.call_args.args[0]
                self.assertEqual((transfer.direction, transfer.peer), (direction, 5))
                self.assertIs(transfer.tensor, value)
                self.assertEqual(self.context.works, [self.work])
                self.assertTrue(any(item is value for item in self.context.retained))
                self.assertTrue(any(item is self.handle for item in self.context.retained))
                self.work.wait.assert_not_called()
        self.transport.broadcast(self.context, value, 1)
        self.binding.broadcast.assert_called_once_with(value, src=5, async_op=True)
        self.assertEqual(self.context.works, [self.work, self.work])
        self.dist.get_process_group_ranks.assert_not_called()

    def test_missing_p2p_completion_keeps_the_pipeline_payload_live(self):
        from dataclasses import replace

        self.binding.batch_p2p.return_value = ()
        value = self.torch.zeros(2, 3, 4)
        for method in (self.transport.send, self.transport.receive):
            with self.subTest(method=method.__name__):
                context = replace(self.context, works=[], retained=[])
                with self.assertRaisesRegex(RuntimeError, "no completion"):
                    method(context, value, 1)
                with self.assertRaisesRegex(RuntimeError, "no completion"):
                    context.join_works()
                self.assertTrue(any(item is value for item in context.retained))

    def test_invalid_task_or_lifecycle_rejected_without_posting(self):
        from tierweave.core.graph import Lane

        value = self.torch.zeros(2, 3, 4)
        self.context.lane = Lane.COMPUTE
        with self.assertRaisesRegex(ValueError, "COMM"):
            self.transport.send(self.context, value, 1)
        self.context.lane = Lane.COMM
        with self.assertRaisesRegex(ValueError, "stage"):
            self.transport.send(self.context, value, -1)
        self.dist.group.WORLD = object()
        with self.assertRaisesRegex(RuntimeError, "lifecycle"):
            self.transport.prepare(self.context, None, (2, 3, 4), "float32")
        self.transport.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.transport.check()
        self.binding.batch_p2p.assert_not_called()
        self.dist.destroy_process_group.assert_not_called()


def _transport_worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core.communication import GroupSpec
    from tierweave.core.graph import Lane, TaskContext
    from tierweave.inference.backends.pipeline import PipelineTransport

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        group = GroupSpec("pp", "pp", (0, 1))
        device = torch.device("cpu")
        transport = PipelineTransport(group, dist.group.WORLD, device)
        backend = SimpleNamespace(device=device, torch=torch)
        for length in (3, 1):
            expected = torch.arange(2 * length * 4, dtype=torch.float32).reshape(2, length, 4)
            context = TaskContext("boundary", {}, backend, lane=Lane.COMM,
                                  communication_order=0, communication_queue="pp")
            tensor = transport.prepare(context, expected.clone() if rank == 0 else None,
                                       tuple(expected.shape), "float32")
            # Allocation precedes all-rank admission; only then post the pair.
            dist.barrier()
            (transport.send if rank == 0 else transport.receive)(context, tensor, 1 - rank)
            context.join_works()
            torch.testing.assert_close(tensor, expected)
            if rank == 1:
                # The adapted final stage returns an inference-mode tensor.
                with torch.inference_mode():
                    tensor = tensor * 2
            broadcast = TaskContext("logits", {}, backend, lane=Lane.COMM,
                                    communication_order=1, communication_queue="pp")
            transport.broadcast(broadcast, tensor, 1)
            broadcast.join_works()
            torch.testing.assert_close(tensor, expected * 2)
        transport.close()
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class PipelineTransportDistributedTests(unittest.TestCase):
    def test_two_rank_p2p_and_logits_broadcast(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_transport_worker, args=(str(Path(directory) / "init"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
