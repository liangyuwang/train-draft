"""A slow rollout replica cannot prevent another replica from advancing the actor."""
from contextlib import ExitStack, redirect_stdout
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _worker(rank, directory, fast_advanced, slow_reissued, overlap):
    import torch
    import torch.distributed as dist
    from examples.grpo import train, workers

    torch.set_num_threads(1)
    args = train.parse_args(["--mode", "async", "--rollout-tp-size", "1", "--max-staleness", "1",
                             "--policy-epochs", "1", "--rounds", "4", "--num-prompts", "2", "--group-size", "4"])
    original_sample, original_update = workers.sample_rollout, train.Trainer.update
    sample_count = 0

    def sample(*params, **options):
        nonlocal sample_count
        if options["seed"] != args.seed:  # Evaluations use the same reserved seed before and after training.
            sample_count += 1
            if rank == 2 and sample_count == 1:
                assert fast_advanced.wait(30), "Trainer waited for the slow replica"
            if rank == 1 and sample_count == 2:
                overlap.wait(30)  # A subsequent sample can start while the first optimizer batch is active.
            if rank == 1 and sample_count == 3:
                assert slow_reissued.wait(30), "Stale batch was never replaced"
            if rank == 2 and sample_count == 2:
                slow_reissued.set()
        return original_sample(*params, **options)

    def update(trainer, *params, **options):
        if trainer.version == 0:
            overlap.wait(30)
        result = original_update(trainer, *params, **options)
        if trainer.version == 2:
            fast_advanced.set()
        return result

    path = Path(directory)
    dist.init_process_group("gloo", init_method=(path / "rendezvous").as_uri(), rank=rank,
                            world_size=3, timeout=timedelta(seconds=45))
    try:
        with ExitStack() as stack:
            if rank == 0:
                output = stack.enter_context((path / "trainer.jsonl").open("w"))
                stack.enter_context(redirect_stdout(output))
            stack.enter_context(patch.object(workers, "sample_rollout", sample))
            stack.enter_context(patch.object(train.Trainer, "update", update))
            train.run(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AsyncGRPOTests(unittest.TestCase):
    def test_fast_replica_trains_while_slow_replica_samples_then_discards_stale_batch(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        ctx = mp.get_context("spawn")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, args=(directory, ctx.Event(), ctx.Event(), ctx.Barrier(2)), nprocs=3, join=True)
            with (Path(directory) / "trainer.jsonl").open() as output:
                records = [json.loads(line) for line in output if line.startswith("{")]
        rounds = [r for r in records if r["event"] == "round"]
        evaluations = [r for r in records if r["event"] == "evaluation"]
        discards = [r for r in records if r["event"] == "async_discard"]
        self.assertEqual([r["updates"][-1]["version"] for r in rounds], [1, 2, 3, 4])
        self.assertEqual([r["version"] for r in evaluations], [0, 4])
        self.assertTrue(any(r["replica"] == 1 and r["behavior_version"] == 0 and r["policy_lag"] == 2
                            for r in discards))
        self.assertEqual([r["behavior_version"] for r in rounds[:2]], [0, 0])


if __name__ == "__main__":
    unittest.main()
