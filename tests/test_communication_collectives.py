"""Real two-rank Gloo values, variable routing, autograd and prepared variants."""
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.communication import bind_communication
    from tierweave.core.communication import GroupSpec, P2PTransfer

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=45))
    try:
        try:
            bind_communication(dist.group.WORLD, global_rank=1 - rank, operations=())
        except ValueError as error:
            assert "global_rank" in str(error) and "observed" in str(error), str(error)
        else:
            raise AssertionError("Binding accepted a global rank that conflicts with the real group")
        bound = bind_communication(dist.group.WORLD, group_spec=GroupSpec("world", "world", (0, 1)),
            global_rank=rank,
            implementations={"all_gather_into_tensor": "torch_all_gather_concat",
                             "reduce_scatter": "torch_all_reduce_slice"})
        tensor = torch.full((2,), float(rank + 1))
        work = bound.all_reduce(tensor, async_op=True)
        work.wait()
        torch.testing.assert_close(tensor, torch.full((2,), 3.))
        tensor.fill_(rank + 1)
        bound.reduce(tensor, dst=1)
        if rank == 1:
            torch.testing.assert_close(tensor, torch.full((2,), 3.))
        tensor.fill_(8 if rank == 0 else -1)
        bound.broadcast(tensor, src=0)
        torch.testing.assert_close(tensor, torch.full((2,), 8.))

        input = torch.full((2, 3), float(rank))
        outputs = [torch.empty_like(input) for _ in range(2)]
        bound.all_gather(outputs, input)
        for other, output in enumerate(outputs):
            torch.testing.assert_close(output, torch.full_like(output, other))
        gathered = torch.empty(4, 3)
        bound.all_gather_into_tensor(gathered, input)
        torch.testing.assert_close(gathered, torch.cat(outputs))
        reduced = torch.empty(2, 3)
        values = torch.arange(12, dtype=torch.float32).view(4, 3) + rank
        original = values.clone()
        bound.reduce_scatter_tensor(reduced, values)
        torch.testing.assert_close(reduced, (torch.arange(12, dtype=torch.float32).view(4, 3) * 2 + 1)[rank * 2:rank * 2 + 2])
        torch.testing.assert_close(values, original)

        splits = [1, 2] if rank == 0 else [2, 1]
        input = (torch.arange(3, dtype=torch.float64) + rank * 10).requires_grad_()
        output = torch.empty_like(input)
        bound.all_to_all_single(output, input.detach(), input_split_sizes=splits, output_split_sizes=splits)
        expected = torch.tensor([0., 10., 11.] if rank == 0 else [1., 2., 12.], dtype=torch.float64)
        torch.testing.assert_close(output, expected)
        differentiable = bound.functional_all_to_all_single(torch.empty_like(input), input,
            input_split_sizes=splits, output_split_sizes=splits)
        (differentiable.sum() * (rank + 1)).backward()
        torch.testing.assert_close(input.grad, torch.tensor([1., 2., 2.] if rank == 0 else [1., 1., 2.], dtype=torch.float64))

        empty = torch.empty(0, 2)
        bound.all_to_all_single(torch.empty_like(empty), empty, input_split_sizes=[0, 0], output_split_sizes=[0, 0])
        send = torch.tensor([rank + 3.])
        receive = torch.empty_like(send)
        for work in bound.batch_p2p((P2PTransfer("send", send, 1 - rank), P2PTransfer("recv", receive, 1 - rank))):
            work.wait()
        torch.testing.assert_close(receive, torch.tensor([4. - rank]))
        bound.barrier()
        # The binding borrowed WORLD: leaving scope does not release it.
        assert dist.is_initialized()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class CommunicationCollectiveTests(unittest.TestCase):
    def test_two_rank_collectives_and_differentiable_variable_exchange(self):
        with tempfile.TemporaryDirectory(prefix="tierweave-communication-") as directory, ExitStack() as stack:
            root = Path(directory)
            logs = [stack.enter_context((root / f"rank{rank}.log").open("w")) for rank in range(2)]
            environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_communication_collectives",
                "worker", str(rank), (root / "rendezvous").as_uri()],
                cwd=Path(__file__).resolve().parents[1], env=environment, stdout=logs[rank], stderr=subprocess.STDOUT)
                for rank in range(2)]
            try:
                deadline = time.monotonic() + 90
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers) or time.monotonic() > deadline:
                        break
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                    "\n".join((root / f"rank{rank}.log").read_text() for rank in range(2)))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
