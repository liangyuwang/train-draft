"""Whole-world group registration is checked before subgroup creation."""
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
from unittest.mock import patch


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    groups = None
    try:
        declarations = (
            GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)),
            GroupSpec("ep", "ep", (0, 1, 2, 3)),
        )
        topology = ParallelTopology(GroupRegistry(4, declarations))
        for case in ("local_registry", "members", "backend", "warmup", "timeout", "invalid_override"):
            selected = topology
            options = dict(backend="gloo", warmup=False, timeout=timedelta(seconds=30))
            if case == "local_registry":
                # Every rank knows its own TP group and the shared EP group,
                # but all ranks must also register the other TP group.
                selected = ParallelTopology(GroupRegistry(4, (
                    declarations[rank // 2], declarations[2],
                )))
            elif case == "members" and rank == 3:
                selected = ParallelTopology(GroupRegistry(4, (
                    declarations[0], GroupSpec("tp/1", "tp", (1, 2)), declarations[2],
                )))
            elif case == "backend" and rank == 1:
                options["group_backends"] = {"tp/0": "nccl"}
            elif case == "warmup":
                options["warmup"] = bool(rank % 2)
            elif case == "timeout":
                options["timeout"] = timedelta(seconds=30 + rank)
            elif case == "invalid_override" and rank == 2:
                options["group_backends"] = {"not-registered": "gloo"}
            message = None
            with patch("tierweave.runtime.distributed.create_group",
                       side_effect=AssertionError(f"{case}: entered subgroup creation before agreement")) as create:
                try:
                    ProcessGroups.create(selected, **options)
                except ValueError as error:
                    message = str(error)
                else:
                    raise AssertionError(f"{case}: inconsistent group setup was accepted on rank {rank}")
                create.assert_not_called()
            messages = [None] * 4
            dist.all_gather_object(messages, message)
            assert all(isinstance(value, str) and value for value in messages), (case, messages)

        # A rejected setup must leave WORLD usable. Build the complete nested
        # TP2/EP4 topology and execute real collectives after all failure cases.
        groups = ProcessGroups.create(topology, backend="gloo", warmup=True,
                                      timeout=timedelta(seconds=30))
        for spec in topology.groups():
            if rank in spec.ranks:
                _, handle = groups.resolve(spec.name)
                value = torch.tensor(float(rank + 1))
                dist.all_reduce(value, group=handle)
                assert value.item() == sum(member + 1 for member in spec.ranks), spec
    finally:
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object agreement")
class ProcessGroupAgreementTests(unittest.TestCase):
    def test_all_ranks_reject_mismatched_setup_before_subgroups_and_can_recover(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-group-agreement-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(4)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_process_group_agreement", "worker",
                 str(rank), rendezvous],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(4)]
            try:
                deadline = time.monotonic() + 90
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Worker timeout:\n" + "\n".join(path.read_text() for path in paths))
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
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
