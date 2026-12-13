"""Prompt accounting and phase boundaries under different rollout completion orders."""
from contextlib import redirect_stdout
from datetime import timedelta
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.grpo.phased import run_phased


class Pool:
    def __init__(self, size, slow):
        self.size = size
        self.slow = slow
        self.versions = [0] * size
        self.pending = {}
        self.issued = []
        self.refreshes = []

    def refresh(self, replica):
        assert not self.pending, "Weight refresh started before the rollout phase drained"
        self.versions[replica] = self.trainer.version
        self.refreshes.append((self.trainer.version, replica))

    def submit(self, replica, *, seed, num_prompts):
        assert replica not in self.pending
        prompts = tuple((seed, i) for i in range(num_prompts))
        self.issued.extend(prompts)
        self.pending[replica] = SimpleNamespace(version=self.versions[replica], prompts=prompts)

    def receive(self, replica=None):
        if replica is None:
            # All other replicas return before the intentionally slow one.
            replica = min(self.pending, key=lambda rank: (rank == self.slow, rank))
        return replica, self.pending.pop(replica)


class Trainer:
    def __init__(self, pool, epochs):
        self.pool = pool
        self.epochs = epochs
        self.version = 0
        self.steps = []

    def update(self, rollouts):
        self.steps.append((list(rollouts), dict(self.pool.pending)))
        self.version += self.epochs


class PhasedGRPOTests(unittest.TestCase):
    def schedule(self, *, mode, size=3, prompts=7, rounds=3, epochs=2, lag=2, slow=0):
        args = SimpleNamespace(mode=mode, rounds=rounds, num_prompts=prompts, seed=42,
                               policy_epochs=epochs, max_staleness=lag)
        pool = Pool(size, slow)
        trainer = Trainer(pool, epochs)
        pool.trainer = trainer
        run_phased(pool, trainer, args)
        self.assertFalse(pool.pending)
        used = [group for batch, _ in trainer.steps for result in batch for group in result.prompts]
        self.assertCountEqual(used, pool.issued)
        self.assertEqual(len(set(used)), len(used))
        self.assertEqual(len(trainer.steps), rounds)
        self.assertEqual(trainer.version, epochs * rounds)
        for batch, _ in trainer.steps:
            self.assertEqual(sum(len(result.prompts) for result in batch), prompts)
        return trainer.steps

    def test_sync_uses_all_current_results_before_updating(self):
        for size in (1, 3):
            with self.subTest(size=size):
                steps = self.schedule(mode="sync", size=size)
                for phase, (batch, pending) in enumerate(steps):
                    self.assertFalse(pending)
                    self.assertEqual({result.version for result in batch}, {phase * 2})
                if size == 1:
                    self.assertEqual(steps[0][0][0].prompts[0], (43, 0))

    def test_only_last_ready_group_overlaps_then_enters_the_next_batch(self):
        for size, slow in ((1, 0), (3, 0), (3, 1), (3, 2), (8, 2)):
            with self.subTest(size=size, slow=slow):
                steps = self.schedule(mode="semi-async", size=size, slow=slow)
                for phase, (batch, pending) in enumerate(steps):
                    versions = [result.version for result in batch for _ in result.prompts]
                    self.assertEqual(versions.count(phase * 2), 7 - int(phase > 0))
                    if phase + 1 == len(steps):
                        self.assertFalse(pending)
                    else:
                        self.assertEqual(list(pending), [slow])
                        tail = pending[slow]
                        self.assertEqual(len(tail.prompts), 1)
                        self.assertEqual(tail.version, phase * 2)
                        self.assertIs(steps[phase + 1][0][0], tail)

    def test_one_prompt_or_tight_staleness_uses_only_fresh_data(self):
        for prompts, lag in ((1, 2), (4, 0), (4, 1)):
            with self.subTest(prompts=prompts, lag=lag):
                steps = self.schedule(mode="semi-async", size=2, prompts=prompts, lag=lag)
                for phase, (batch, pending) in enumerate(steps):
                    self.assertFalse(pending)
                    self.assertEqual({result.version for result in batch}, {phase * 2})

    def test_failed_update_still_drains_its_last_group(self):
        pool = Pool(2, slow=1)
        args = SimpleNamespace(mode="semi-async", rounds=2, num_prompts=4, seed=42,
                               policy_epochs=2, max_staleness=2)

        def fail(batch):
            self.assertEqual(len(pool.pending), 1)
            raise RuntimeError("optimizer failed")

        with self.assertRaisesRegex(RuntimeError, "optimizer failed"):
            run_phased(pool, SimpleNamespace(version=0, update=fail), args)
        self.assertFalse(pool.pending)


def _semi_worker(rank, directory, tail_started, trained):
    import torch
    import torch.distributed as dist
    from examples.grpo import train, workers
    from tierweave.inference import InferenceEngine

    torch.set_num_threads(1)
    args = train.parse_args(["--mode", "semi-async", "--rollout-tp-size", "1", "--num-prompts", "2",
                             "--group-size", "4", "--policy-epochs", "2", "--rounds", "2"])
    sample, update = workers.sample_rollout, train.Trainer.update
    generation_step = InferenceEngine.generation_step

    def pause_after_prefill(engine, *params, **opts):
        result = generation_step(engine, *params, **opts)
        if not tail_started.is_set():
            tail_started.set()
            assert trained.wait(30), "Training waited for the final prompt in this rollout phase"
        return result

    def hold_tail(*params, **opts):
        if rank == 2 and opts["seed"] != args.seed and not tail_started.is_set():
            assert opts["num_prompts"] == 1
            with patch.object(InferenceEngine, "generation_step", pause_after_prefill):
                return sample(*params, **opts)
        return sample(*params, **opts)

    def train_batch(trainer, *params, **opts):
        assert tail_started.wait(30), "No tail group was dispatched"
        result = update(trainer, *params, **opts)
        trained.set()
        return result

    path = Path(directory)
    dist.init_process_group("gloo", init_method=(path / "rendezvous").as_uri(), rank=rank, world_size=3,
                            timeout=timedelta(seconds=45))
    try:
        with patch.object(workers, "sample_rollout", hold_tail), patch.object(train.Trainer, "update", train_batch):
            with (path / f"rank{rank}.jsonl").open("w") as output, redirect_stdout(output):
                train.run(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class DistributedPhasedGRPOTests(unittest.TestCase):
    def test_training_finishes_while_a_complete_prompt_group_is_still_sampling(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        context = mp.get_context("spawn")
        with TemporaryDirectory() as directory:
            mp.spawn(_semi_worker, args=(directory, context.Event(), context.Event()), nprocs=3, join=True)
            with (Path(directory) / "rank0.jsonl").open() as stream:
                events = [json.loads(line) for line in stream if line.startswith("{")]
        rounds = [r for r in events if r["event"] == "round"]
        self.assertEqual([sorted(r["behavior_versions"]) for r in rounds], [[0, 0], [0, 2]])
        self.assertEqual([r["policy_lag"] for r in rounds], [0, 2])
        self.assertEqual([r["updates"][-1]["version"] for r in rounds], [2, 4])
        self.assertEqual([r["version"] for r in events if r["event"] == "evaluation"], [0, 4])
