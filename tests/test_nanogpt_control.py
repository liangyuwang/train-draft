"""Dense-DP workers reject divergent branches and propagate local I/O failures."""
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def _worker(rank, rendezvous, root):
    import torch
    import torch.distributed as dist
    from examples.training.config import TrainConfig, resume_contract
    from examples.training.data import SyntheticTokens
    from examples.model.nanogpt import NanoGPTConfig
    from examples.training.train import agree_run
    from examples.training.session import evaluate, make_session, propagate_error

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        config = TrainConfig()
        contract = {"model": "nanoGPT", "dataset": "same-corpus", "world_size": 2}
        arguments = SimpleNamespace(resume=None, out_dir=Path(root) / "output")
        reordered = dict(reversed(contract.items())) if rank else contract
        agree_run(arguments, config, reordered, world_size=2, control_group=None)
        # Python considers these settings equal, but the checkpoint contract
        # preserves each JSON number's representation.
        geometry = NanoGPTConfig(vocab_size=11, block_size=4, n_layer=1, n_head=2, n_embd=8, dropout=.2)
        corpus = SyntheticTokens(geometry.vocab_size, geometry.block_size)
        rates = replace(config, min_lr=0 if rank == 0 else 0.0)
        compatibility = resume_contract(geometry, rates, corpus, 2, "cpu")
        for settings, metadata in ((rates, contract), (config, compatibility)):
            try:
                agree_run(arguments, settings, metadata, world_size=2, control_group=None)
            except ValueError as error:
                assert "identical" in str(error), str(error)
            else:
                raise AssertionError(f"Distinct numeric metadata was accepted on rank {rank}")
        invalid = {"value": math.nan} if rank == 1 else contract
        try:
            agree_run(arguments, config, invalid, world_size=2, control_group=None)
        except ValueError as error:
            assert "rank 1" in str(error) and "finite" in str(error), str(error)
        else:
            raise AssertionError("Invalid peer metadata was accepted")
        # These fields may change between runs when resuming, but may never
        # differ between ranks in a single run: they govern collective order.
        for name, value in (("steps", 11), ("eval_interval", 6), ("eval_batches", 3),
                            ("save_interval", 1), ("resume", Path(root) / "previous"),
                            ("out_dir", Path(root) / "other-output")):
            local_args = SimpleNamespace(resume=arguments.resume, out_dir=arguments.out_dir)
            local_config = config
            if rank == 1:
                if name in {"resume", "out_dir"}:
                    setattr(local_args, name, value)
                else:
                    local_config = replace(config, **{name: value})
            try:
                agree_run(local_args, local_config, contract, world_size=2, control_group=None)
            except ValueError as error:
                assert "identical" in str(error), str(error)
            else:
                raise AssertionError(f"Divergent {name} was accepted on rank {rank}")
        # Successful agreement after all failures proves both ranks remained
        # at the same next operation rather than escaping through an exception.
        agree_run(arguments, config, contract, world_size=2, control_group=None)

        try:
            propagate_error(PermissionError("output directory denied") if rank == 0 else None,
                            world_size=2, operation="Output configuration")
        except RuntimeError as error:
            assert "Output configuration failed" in str(error)
            assert "rank 0: PermissionError: output directory denied" in str(error)
        else:
            raise AssertionError("Rank-zero I/O failure did not reach every rank")
        propagate_error(None, world_size=2, operation="Output configuration")

        evaluation = TrainConfig(batch_size=2, microbatches=1, eval_batches=1)

        class BrokenValidation:
            block_size = geometry.block_size

            def batch(self, split, batch_size, generator):
                if rank == 1 and split == "val":
                    raise OSError("validation tokens unavailable")
                return corpus.batch(split, batch_size, generator)

        # Local independent stores are sufficient for testing the real DP
        # evaluation-control protocol; the loss average uses both Gloo ranks.
        with make_session(geometry, evaluation) as session:
            session.model.blocks[0].mlp.eval()
            flags = [module.training for module in session.model.modules()]
            versions = {key: entry.version for key, entry in session.store.entries.items()}
            with patch.object(dist, "all_reduce", side_effect=AssertionError("Failed evaluation must not reduce losses")):
                try:
                    evaluate(session, BrokenValidation(), evaluation, torch.Generator().manual_seed(70 + rank),
                             rank=rank, world_size=2)
                except RuntimeError as error:
                    assert "Evaluation failed" in str(error)
                    assert "rank 1: OSError: validation tokens unavailable" in str(error)
                else:
                    raise AssertionError("Peer evaluation failure was not propagated")
            assert flags == [module.training for module in session.model.modules()]
            assert versions == {key: entry.version for key, entry in session.store.entries.items()}
            assert all(entry.active_leases == 0 for entry in session.store.entries.values())
            # A later valid evaluation uses the same control group successfully.
            losses = evaluate(session, corpus, evaluation, torch.Generator().manual_seed(90 + rank),
                              rank=rank, world_size=2)
            assert set(losses) == {"train", "val"} and all(math.isfinite(value) for value in losses.values())
            assert flags == [module.training for module in session.model.modules()]
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for Gloo control certification")
class NanoGPTControlTests(unittest.TestCase):
    def test_two_ranks_reject_divergent_controls_and_recover_from_local_errors(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-control-") as directory, ExitStack() as stack:
            root = Path(directory)
            rendezvous = (root / "rendezvous").as_uri()
            paths = [root / f"rank{rank}.log" for rank in range(2)]
            streams = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_nanogpt_control", "worker",
                         str(rank), rendezvous, directory], cwd=Path(__file__).resolve().parents[1], env=environment,
                         stdout=streams[rank], stderr=subprocess.STDOUT) for rank in range(2)]
            try:
                deadline = time.monotonic() + 70
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers) or time.monotonic() >= deadline:
                        break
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
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
