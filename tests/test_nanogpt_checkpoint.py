"""NanoGPT uses the framework checkpoint protocol for stateful training resume."""
from contextlib import ExitStack
from dataclasses import replace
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

from examples.training.config import TrainConfig, learning_rate, optimizer_controls, resume_contract
from examples.training.data import SyntheticTokens
from examples.model.nanogpt import NanoGPTConfig
from examples.training.session import causal_loss_sum, make_session, progress_state


def _equal_state(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for name in left:
            _equal_state(left[name], right[name])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for first, second in zip(left, right):
            _equal_state(first, second)
    else:
        assert left == right, (left, right)


def _distributed_worker(rank, rendezvous, directory):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch
    from tierweave.training.checkpointing import CheckpointManager, RNGState

    torch.set_num_threads(1)
    world = 2
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    groups = None
    try:
        topology = ParallelTopology(GroupRegistry(world, (GroupSpec("dp", "replica", (0, 1)),)))
        groups = ProcessGroups.create(topology, backend="gloo")
        communicator = Communicator(groups)
        geometry = NanoGPTConfig(vocab_size=19, block_size=4, n_layer=1, n_head=2, n_embd=8, dropout=.2)
        config = TrainConfig(steps=2, batch_size=2, microbatches=2, optimizer="muon",
                            warmup_steps=1, decay_steps=3, eval_interval=0)
        data = SyntheticTokens(geometry.vocab_size, geometry.block_size)
        compatibility = resume_contract(geometry, config, data, world, "cpu")
        tokens = world * config.microbatches * config.batch_size * geometry.block_size
        manager = CheckpointManager(directory, rank=rank, world_size=world, control_group=dist.group.WORLD)

        def inputs():
            train_rng = torch.Generator().manual_seed(100 + rank)
            eval_rng = torch.Generator().manual_seed(200 + rank)
            progress = {"step": 0, "consumed_tokens": 0}
            providers = {"rng": RNGState({"train": train_rng, "eval": eval_rng}),
                         "progress": progress_state(progress, tokens_per_step=tokens)}
            return train_rng, eval_rng, progress, providers

        def advance(session, generator, progress):
            batches = [Microbatch(*data.batch("train", config.batch_size, generator))
                       for _ in range(config.microbatches)]
            result = session.engine.train_step(batches, causal_loss_sum, loss_scale=1 / tokens,
                controls={"optimizer.lr": learning_rate(config, session.engine.version)},
                control_group=dist.group.WORLD)
            progress.update(step=result.version, consumed_tokens=result.version * tokens)
            return result.local_loss

        train_rng, eval_rng, progress, providers = inputs()
        with make_session(geometry, config, rank=rank, world_size=world, communicator=communicator,
                          state_providers=providers) as session:
            advance(session, train_rng, progress)
            saved = manager.save(step=session.engine.version, states=session.checkpoint_states,
                                 compatibility=compatibility)
            expected_loss = advance(session, train_rng, progress)
            expected = session.store.state_dict()
            expected_samples = data.batch("val", config.batch_size, eval_rng)
            expected_rng = torch.get_rng_state()
        train_rng, eval_rng, progress, providers = inputs()
        with make_session(geometry, config, rank=rank, world_size=world, communicator=communicator,
                          checkpoint_manager=manager, resume=saved, compatibility=compatibility,
                          state_providers=providers) as session:
            assert session.engine.version == 1 and session.resume_info.step == 1
            assert progress == {"step": 1, "consumed_tokens": tokens}
            observed_loss = advance(session, train_rng, progress)
            assert observed_loss == expected_loss, (observed_loss, expected_loss)
            _equal_state(session.store.state_dict(), expected)
            _equal_state(data.batch("val", config.batch_size, eval_rng), expected_samples)
            _equal_state(torch.get_rng_state(), expected_rng)
    finally:
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class NanoGPTCheckpointTests(unittest.TestCase):
    def test_named_muon_schedule_resumes_next_update_and_rejects_recipe_changes(self):
        import torch
        from tierweave.training import Microbatch, ParameterStore
        from tierweave.training.checkpointing import CheckpointManager

        model = NanoGPTConfig(vocab_size=17, block_size=4, n_layer=1, n_head=2, n_embd=8)
        key = "blocks.0.attention.qkv.weight"
        rule = {"pattern": key, "optimizer": "muon", "lr_group": "heads"}
        schedule = {"learning_rate": .004, "lr_schedule": "cosine", "warmup_steps": 2, "decay_steps": 4}
        config = TrainConfig(batch_size=1, microbatches=1, optimizer_rules=[rule], lr_groups={"heads": schedule})
        data = SyntheticTokens(model.vocab_size, model.block_size)
        contract = resume_contract(model, config, data, 1, "cpu")

        def advance(session):
            step = session.engine.version
            batch = Microbatch(*data.batch("train", 1, torch.Generator().manual_seed(501 + step)))
            controls = optimizer_controls(config, step)
            self.assertEqual(controls["optimizer.heads.lr"], (.002, .004)[step])
            session.engine.train_step([batch], causal_loss_sum, loss_scale=1 / model.block_size, controls=controls)

        with tempfile.TemporaryDirectory() as directory:
            manager = CheckpointManager(directory)
            with make_session(model, config) as session:
                advance(session)
                saved = manager.save(step=1, states=session.checkpoint_states, compatibility=contract)
                advance(session)
                expected = session.store.state_dict()
            with make_session(model, config, checkpoint_manager=manager, resume=saved,
                              compatibility=contract) as session:
                self.assertEqual(session.engine.version, 1)
                advance(session)
                _equal_state(session.store.state_dict(), expected)

            for changed in (replace(config, lr_groups={"heads": {**schedule, "decay_steps": 5}}),
                            replace(config, optimizer_rules=[{**rule, "optimizer": "adamw"}])):
                other = resume_contract(model, changed, data, 1, "cpu")
                with (patch.object(ParameterStore, "load_state_dict", side_effect=AssertionError),
                      self.assertRaisesRegex((ValueError, RuntimeError), "compatibility contract differs"),
                      make_session(model, changed, checkpoint_manager=manager, resume=saved, compatibility=other)):
                    self.fail("Restored a different optimizer recipe")

    def test_recipe_progress_requires_matching_step_and_global_tokens(self):
        state = {"step": 2, "consumed_tokens": 128}
        provider = progress_state(state, tokens_per_step=64)
        provider.validate_checkpoint_step(2, provider.state_dict())
        for invalid in ({"step": 1, "consumed_tokens": 128},
                        {"step": 2, "consumed_tokens": 64},
                        {"step": 2, "consumed_tokens": True},
                        {"step": 2, "consumed_tokens": 128, "unknown": 1}):
            with self.subTest(state=invalid), self.assertRaises(ValueError):
                provider.validate_checkpoint_step(2, invalid)
        self.assertEqual(state, {"step": 2, "consumed_tokens": 128})

    def test_bad_application_progress_is_rejected_before_store_restoration(self):
        import torch
        from tierweave.training import ParameterStore
        from tierweave.training.checkpointing import CheckpointManager, MappingState

        geometry = NanoGPTConfig(vocab_size=19, block_size=4, n_layer=1, n_head=2, n_embd=8)
        config = TrainConfig(steps=1)
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-resume-") as directory:
            manager = CheckpointManager(directory)
            # A producer without this recipe's progress validation can emit an
            # internally well-formed but semantically incompatible state.
            with make_session(geometry, config, state_providers={
                    "progress": MappingState({"step": 0, "consumed_tokens": 1})}) as session:
                saved = manager.save(step=0, states=session.checkpoint_states, compatibility={"recipe": "test"})
            progress = {"step": 0, "consumed_tokens": 0}
            with patch.object(ParameterStore, "load_state_dict", side_effect=AssertionError("restored invalid state")):
                with self.assertRaisesRegex((ValueError, RuntimeError), "nanoGPT progress"):
                    with make_session(geometry, config, checkpoint_manager=manager, resume=saved,
                                      compatibility={"recipe": "test"}, state_providers={
                                          "progress": progress_state(progress, tokens_per_step=64)}):
                        self.fail("Invalid application state was accepted")
            self.assertEqual(progress, {"step": 0, "consumed_tokens": 0})

    def test_two_rank_muon_resume_restores_next_step_and_data_rng(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-checkpoint-") as directory, ExitStack() as stack:
            root = Path(directory)
            rendezvous = (root / "rendezvous").as_uri()
            paths = [root / f"rank{rank}.log" for rank in range(2)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_nanogpt_checkpoint", "worker",
                str(rank), rendezvous, str(root / "checkpoints")], cwd=Path(__file__).resolve().parents[1],
                env=environment, stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(2)]
            try:
                deadline = time.monotonic() + 120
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
        _distributed_worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
