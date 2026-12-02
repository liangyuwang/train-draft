"""Opt-in two-rank VPP numerical tests in an existing PyTorch environment.

TIERWEAVE_RUN_VPP_TESTS=1 python -m unittest discover -s tests -p test_vpp_runtime.py
Runs CPU/Gloo, and CUDA/NCCL when two GPUs exist. Nothing is installed.
"""
from datetime import timedelta
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _vpp_worker(rank, rendezvous, device_kind):
    import torch
    import torch.distributed as dist

    from examples.train_pipeline_offload import (
        _arguments, _chunk_registry, _data, _local_stage, _loss_sum, _parallel_mesh, _registry, _serial_steps,
    )
    from tierweave.core import TensorSpec
    from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend, prepare_nccl_environment
    from tierweave.training import EngineConfig, Microbatch, PipelineConfig, TrainingEngine

    torch.set_num_threads(1)
    device = f"cuda:{rank}" if device_kind == "cuda" else "cpu"
    backend_name = "nccl" if device_kind == "cuda" else "gloo"
    if device_kind == "cuda":
        torch.cuda.set_device(rank)
        prepare_nccl_environment()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(backend_name, init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    groups, control = None, None
    try:
        mesh = _parallel_mesh(SimpleNamespace(gpus_per_node=2, pp=2), 2)
        groups = ProcessGroups.create(mesh, backend=backend_name, timeout=timedelta(seconds=45))
        control = dist.new_group(backend="gloo", timeout=timedelta(seconds=45))
        for window in (1, 2):
            argv = ["vpp-smoke", "--gpus-per-node", "2", "--pp", "2", "--virtual-chunks", "2",
                    "--device", device_kind, "--microbatches", "4", "--steps", "2",
                    "--global-batch-size", "8", "--widths", "4,6,5,7,4",
                    "--activation-policy", "retain,recompute,recompute,retain,retain,recompute,recompute,retain",
                    "--prefetch-depth", str(window), "--optimizer-window", str(window), "--max-grad-norm", "0.1"]
            with patch("sys.argv", argv):
                args = _arguments()
            args.dense_replicas, args.batch_size = 1, 2
            args.loss_scale = 1 / (args.global_batch_size * args.widths[-1])
            layout = _registry(args, mesh)
            store, calls = _local_stage(torch, args, rank, rank, device, layout)
            boundaries = tuple(TensorSpec((args.batch_size, args.widths[index + 1]), "float32")
                               for index in range(args.stages - 1))
            with TorchBackend(device) as backend:
                engine = TrainingEngine(store, calls, Executor(backend), communicator=Communicator(groups),
                    config=EngineConfig(prefetch_depth=window, optimizer_window=window, max_grad_norm=0.1),
                    pipeline=PipelineConfig(boundaries, layout.placements, virtual_chunks=2,
                                            chunks=_chunk_registry(args, mesh)))
                for step in range(2):
                    batches = []
                    for microbatch in range(args.microbatches):
                        inputs, targets = _data(torch, args, 0, step, microbatch)
                        batches.append(Microbatch(inputs if rank == 0 else None,
                                                  targets if rank == 1 else None))
                    result = engine.train_step(batches, _loss_sum if rank == 1 else None,
                                               loss_scale=args.loss_scale, control_group=control)
                    if result.version != step + 1:
                        raise AssertionError("VPP did not advance the shared step version exactly once")
                    expected, expected_loss = _serial_steps(torch, args, step + 1)
                    for key, entry in store.entries.items():
                        if entry.master is not None:
                            torch.testing.assert_close(entry.master.cpu(), expected[key], rtol=2e-4, atol=2e-6, msg=key)
                        if entry.version != step + 1 or entry.active_leases:
                            raise AssertionError(f"VPP left an old version or an active weight lease: {key}")
                    if store.pool.used_bytes:
                        raise AssertionError("VPP leaked pinned transfer leases after a step")
                    reported = torch.tensor(result.local_loss, dtype=torch.float32)
                    dist.all_reduce(reported, group=control)
                    if not math.isclose(reported.item(), expected_loss, rel_tol=2e-5, abs_tol=2e-6):
                        raise AssertionError("VPP global loss differs from the serial model")
                if len(engine._plan_cache) != 1:
                    raise AssertionError("Same-shape VPP steps did not reuse their template")
            dist.barrier(group=control)
    finally:
        if groups is not None:
            groups.close()
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


@unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_VPP_TESTS") == "1", "Real VPP numerical tests are opt-in")
class ExistingVirtualPipelineRuntimeTests(unittest.TestCase):
    def _run(self, device):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not installed (no installation attempted)")
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as multiprocessing

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires the existing Gloo control backend")
        if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() < 2
                                 or not dist.is_nccl_available()):
            self.skipTest("Requires two existing CUDA devices and NCCL")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            children = multiprocessing.spawn(_vpp_worker, args=(rendezvous, device), nprocs=2, join=False)
            deadline = time.monotonic() + 180
            try:
                while not children.join(timeout=1):
                    if time.monotonic() >= deadline:
                        self.fail("VPP smoke test exceeded its 180-second deadline")
            finally:
                for child in children.processes:
                    if child.is_alive():
                        child.terminate()
                for child in children.processes:
                    child.join(timeout=5)

    def test_gloo_two_steps_match_serial_adamw_with_mixed_policies(self):
        self._run("cpu")

    def test_nccl_two_steps_match_serial_adamw_with_mixed_policies(self):
        self._run("cuda")


if __name__ == "__main__":
    unittest.main()
