"""Full-model references for nanoGPT's TierWeave adapter and optimizer policy."""
from __future__ import annotations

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

from examples.training.config import TrainConfig, optimizer_controls
from examples.training.data import SyntheticTokens
from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.session import causal_loss_sum, evaluate, make_session, optimizer_configs


def _batches(model, training, *, rank=0, step=0):
    import torch
    from tierweave.training import Microbatch

    data = SyntheticTokens(model.vocab_size, model.block_size)
    generator = torch.Generator().manual_seed(1701 + rank * 101 + step)
    return [Microbatch(*data.batch("train", training.batch_size, generator)) for _ in range(training.microbatches)]


def _adamw_reference(model, training):
    import torch

    groups = [{"params": [parameter], "weight_decay": training.weight_decay if parameter.ndim >= 2 else 0.}
              for parameter in model.parameters()]
    return torch.optim.AdamW(groups, lr=training.learning_rate, betas=(training.beta1, training.beta2), eps=1e-8)


def _check_parameters_and_adamw(session, model, optimizer, step):
    import torch

    parameters = dict(model.named_parameters())
    assert set(session.store.entries) == set(parameters)
    assert "head.projection.weight" not in session.store.entries
    assert session.model.embedding.token.weight is session.model.head.projection.weight
    for key, entry in session.store.entries.items():
        target = parameters[key]
        torch.testing.assert_close(entry.backing, target, rtol=3e-5, atol=3e-6)
        assert entry.version == step and entry.active_leases == 0
        if entry.master is None:
            assert not entry.optimizer_state
            continue
        torch.testing.assert_close(entry.master, target, rtol=3e-5, atol=3e-6)
        assert entry.optimizer_step == step
        for actual, field in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
            torch.testing.assert_close(entry.optimizer_state[actual], optimizer.state[target][field], rtol=5e-5, atol=3e-7)
    assert not session.store._optimizer_task_candidates
    assert session.store.pool.used_bytes == 0


def _snapshot(session):
    values = {}
    versions = {}
    for key, entry in session.store.entries.items():
        values[key, "backing"] = entry.backing.detach().clone()
        if entry.master is not None:
            values[key, "master"] = entry.master.detach().clone()
        values.update({(key, name): tensor.detach().clone() for name, tensor in entry.optimizer_state.items()})
        versions[key] = (entry.version, entry.master_version, entry.optimizer_step)
    for task_id, state in session.store.optimizer_unit_states.items():
        values.update({(task_id, name): tensor.detach().clone() for name, tensor in state.states.items()})
        versions[task_id] = (state.version, state.optimizer_step)
    return values, versions


class NanoGPTOptimizerConfigTests(unittest.TestCase):
    def test_recipes_are_shared_only_within_one_model_and_policy(self):
        from types import SimpleNamespace

        dimensions = {"embedding.token.weight": 2, "head.projection.weight": 2,
                      "blocks.0.mlp.up.weight": 2, "blocks.1.mlp.down.weight": 2,
                      "blocks.0.mlp.up.bias": 1, "head.norm.weight": 1}
        parameters = {name: SimpleNamespace(shape=(4,) * ndim) for name, ndim in dimensions.items()}
        model = SimpleNamespace(named_parameters=lambda remove_duplicate=True: parameters.items())
        for optimizer in ("adamw", "muon"):
            with self.subTest(optimizer=optimizer):
                training = TrainConfig(optimizer=optimizer)
                settings = optimizer_configs(model, training)
                embedding = settings["embedding.token.weight"]
                block = settings["blocks.0.mlp.up.weight"]
                bias = settings["blocks.0.mlp.up.bias"]
                self.assertIs(embedding, settings["head.projection.weight"])
                self.assertIs(block, settings["blocks.1.mlp.down.weight"])
                self.assertIs(bias, settings["head.norm.weight"])
                self.assertEqual(embedding is block, optimizer == "adamw")
                self.assertEqual((embedding.kind, block.kind, bias.kind), ("adamw", optimizer, "adamw"))
                self.assertEqual((embedding.weight_decay, block.weight_decay, bias.weight_decay),
                                 (training.weight_decay, training.weight_decay, 0.))
                self.assertIsNot(embedding, optimizer_configs(model, training)["embedding.token.weight"])
        zero = optimizer_configs(model, TrainConfig(weight_decay=0))
        self.assertIs(type(zero["embedding.token.weight"].weight_decay), int)
        self.assertIs(type(zero["head.norm.weight"].weight_decay), float)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class NanoGPTTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def test_named_adamw_group_matches_dense_updates_with_one_tied_state(self):
        import torch

        model = NanoGPTConfig(vocab_size=17, block_size=4, n_layer=2, n_head=2, n_embd=8)
        first, second = (f"blocks.{i}.attention.projection.weight" for i in range(2))
        alias = "head.projection.weight"
        pattern = "blocks.*.attention.projection.weight"
        training = TrainConfig(batch_size=1, microbatches=1, lr_schedule="constant",
            optimizer_rules=[{"pattern": pattern, "weight_decay": .02},
                             {"pattern": first, "lr_group": "special", "weight_decay": 0.},
                             {"pattern": alias, "lr_group": "special"}],
            lr_groups={"special": {"learning_rate": .003, "lr_schedule": "cosine", "decay_steps": 1}})
        torch.manual_seed(training.seed)
        reference = build_model(model)
        named = dict(reference.named_parameters())
        optimizer = _adamw_reference(reference, training)
        special = {"embedding.token.weight", first}
        with make_session(model, training) as session:
            choices = session.optimizer_policy.assignments
            self.assertEqual(choices["embedding.token.weight"].winner, alias)
            self.assertEqual(choices[first].shadowed, (pattern,))
            self.assertEqual(choices[second].winner, pattern)
            for step, rate in enumerate((.003, 0.)):
                batch, = _batches(model, training, step=step)
                for name, group in zip(named, optimizer.param_groups):
                    group["lr"] = rate if name in special else training.learning_rate
                    if name in (first, second):
                        group["weight_decay"] = 0. if name == first else .02
                optimizer.zero_grad(set_to_none=True)
                (causal_loss_sum(reference(batch.input), batch.target) / model.block_size).backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                optimizer.step()
                session.engine.train_step([batch], causal_loss_sum, loss_scale=1 / model.block_size,
                                          controls=optimizer_controls(training, step))
                _check_parameters_and_adamw(session, reference, optimizer, step + 1)
                cached, = session.engine._plan_cache.values()
                if step == 0:
                    template = cached.template
                else:
                    self.assertIs(cached.template, template)

    def test_invalid_tied_and_head_rules_fail_before_store_creation(self):
        from unittest.mock import patch
        from tierweave.training import ParameterStore

        model = NanoGPTConfig(vocab_size=17, block_size=4, n_layer=1, n_head=2, n_embd=8)
        for rules, message in (
            ([{"pattern": "embedding.token.weight", "weight_decay": .01},
              {"pattern": "head.projection.weight", "weight_decay": .02}], "tied aliases"),
            ([{"pattern": "blocks.*.mlp.up.weight", "optimizer": "muon", "muon_unit": "head"}], "mlp.up"),
        ):
            with self.subTest(rules=rules), patch.object(ParameterStore, "from_plan", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, message), make_session(model, TrainConfig(optimizer_rules=rules)):
                    self.fail("Accepted an invalid optimizer choice")

    def test_integer_zero_rate_is_a_valid_session_default(self):
        import torch

        model = NanoGPTConfig(vocab_size=19, block_size=6, n_layer=1, n_head=2, n_embd=8)
        training = TrainConfig(batch_size=1, microbatches=1, lr_schedule="constant", learning_rate=0, min_lr=0)
        with make_session(model, training) as session:
            before = {key: entry.backing.clone() for key, entry in session.store.entries.items()}
            session.engine.train_step(_batches(model, training), causal_loss_sum)
            for key, entry in session.store.entries.items():
                self.assertEqual(entry.optimizer_step, 1)
                torch.testing.assert_close(entry.backing, before[key], rtol=0, atol=0)

    def test_two_adamw_updates_match_complete_model_with_accumulation_dropout_and_ties(self):
        import torch

        for policy in ("retain", "recompute"):
            for dropout, microbatches in ((0., 2), (.2, 1), (.2, 2)):
                with self.subTest(policy=policy, dropout=dropout, microbatches=microbatches):
                    model_config = NanoGPTConfig(vocab_size=19, block_size=6, n_layer=2, n_head=2,
                                                  n_embd=8, bias=True, dropout=dropout)
                    training = TrainConfig(steps=2, batch_size=2, microbatches=microbatches,
                        learning_rate=.001, weight_decay=.03, grad_clip=.3, lr_schedule="constant",
                        activation_policy=policy, residency="streamed" if policy == "recompute" else "resident")
                    torch.manual_seed(training.seed)
                    reference = build_model(model_config)
                    optimizer = _adamw_reference(reference, training)
                    with make_session(model_config, training) as session:
                        aliases = [call.block.parameter_names for call in session.calls]
                        self.assertEqual(aliases[0]["token.weight"], "embedding.token.weight")
                        self.assertEqual(aliases[-1]["projection.weight"], "embedding.token.weight")
                        for step in range(2):
                            batches = _batches(model_config, training, step=step)
                            scale = 1 / (training.microbatches * training.batch_size * model_config.block_size)
                            rate = training.learning_rate / (step + 1)
                            for group in optimizer.param_groups:
                                group["lr"] = rate
                            optimizer.zero_grad(set_to_none=True)
                            torch.manual_seed(991 + step)
                            expected_loss = 0.
                            for batch in batches:
                                loss = causal_loss_sum(reference(batch.input), batch.target) * scale
                                expected_loss += float(loss.detach())
                                loss.backward()
                            torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                            optimizer.step()
                            torch.manual_seed(991 + step)
                            result = session.engine.train_step(batches, causal_loss_sum, loss_scale=scale,
                                                               controls={"optimizer.lr": rate})
                            self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                            _check_parameters_and_adamw(session, reference, optimizer, step + 1)

    def test_default_head_muon_matches_independent_matrix_updates(self):
        import torch
        from tierweave.training.optimizers import get_optimizer

        model_config = NanoGPTConfig(vocab_size=19, block_size=6, n_layer=1, n_head=2, n_embd=8, bias=True)
        training = TrainConfig(steps=2, batch_size=2, microbatches=2, optimizer="muon",
            learning_rate=.003, weight_decay=.03, grad_clip=.3, lr_schedule="constant", residency="streamed")
        self.assertEqual(training.muon_unit, "head")
        torch.manual_seed(training.seed)
        reference = build_model(model_config)
        parameters = dict(reference.named_parameters())
        settings = optimizer_configs(reference, training)
        head_dim = model_config.n_embd // model_config.n_head

        def units(name, value):
            if name.endswith("attention.qkv.weight"):
                return value.split(head_dim, dim=0)
            if name.endswith("attention.projection.weight"):
                return value.split(head_dim, dim=1)
            return (value,)

        states = {}
        for name, parameter in parameters.items():
            internal_matrix = name.startswith("blocks.") and parameter.ndim == 2
            self.assertEqual(settings[name].kind, "muon" if internal_matrix else "adamw")
            self.assertEqual(settings[name].weight_decay, training.weight_decay if parameter.ndim >= 2 else 0.)
            algorithm = get_optimizer(settings[name])
            states[name] = [algorithm.initial_state(unit, settings[name]) for unit in units(name, parameter)]
        with make_session(model_config, training) as session:
            plan = session.store.optimizer_plan
            self.assertEqual(len(plan.tasks), 2)
            self.assertTrue(all(task.local and task.host_rank == 0 for task in plan.tasks))
            self.assertEqual(plan.groups, ())
            previous = {name: entry.spec for name, entry in session.store.entries.items()}
            for step in range(2):
                rate = training.learning_rate / (step + 1)
                reference.zero_grad(set_to_none=True)
                batches = _batches(model_config, training, step=step)
                scale = 1 / (training.microbatches * training.batch_size * model_config.block_size)
                expected_loss = 0.
                for batch in batches:
                    loss = causal_loss_sum(reference(batch.input), batch.target) * scale
                    expected_loss += float(loss.detach())
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                for name, parameter in parameters.items():
                    algorithm = get_optimizer(settings[name])
                    effective = replace(settings[name], lr=rate)
                    for index, (unit, gradient) in enumerate(zip(units(name, parameter), units(name, parameter.grad))):
                        direction, states[name][index] = algorithm.update_direction(
                            gradient, states[name][index], effective, step + 1)
                        algorithm.apply_master_(unit, direction, effective)
                result = session.engine.train_step(batches, causal_loss_sum, loss_scale=scale,
                                                   controls={"optimizer.lr": rate})
                self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                for name, entry in session.store.entries.items():
                    torch.testing.assert_close(entry.backing, parameters[name], rtol=5e-5, atol=4e-6)
                    self.assertEqual(entry.optimizer_step, step + 1)
                    if name not in session.store.optimizer_task_keys:
                        for field, value in entry.optimizer_state.items():
                            torch.testing.assert_close(value, states[name][0][field], rtol=5e-5, atol=4e-6)
                for state in session.store.optimizer_unit_states.values():
                    expected = torch.stack([value["momentum"] for value in states[state.task.unit_key]])
                    torch.testing.assert_close(state.states["momentum"], expected, rtol=5e-5, atol=4e-6)
                    self.assertEqual(state.optimizer_step, step + 1)
                self.assertEqual(session.store.pool.used_bytes, 0)
            self.assertEqual(previous, {name: entry.spec for name, entry in session.store.entries.items()})
            self.assertIs(plan, session.store.optimizer_plan)

    def test_evaluation_matches_full_model_without_updates_and_restores_mixed_flags(self):
        import torch

        model_config = NanoGPTConfig(vocab_size=19, block_size=6, n_layer=1, n_head=2, n_embd=8, dropout=.2)
        training = TrainConfig(batch_size=2, microbatches=1, eval_batches=2, lr_schedule="constant")
        with make_session(model_config, training) as session:
            batches = _batches(model_config, training)
            session.engine.train_step(batches, causal_loss_sum,
                loss_scale=1 / (training.batch_size * model_config.block_size))
            reference = build_model(model_config).eval()
            with torch.no_grad():
                for name, parameter in reference.named_parameters():
                    parameter.copy_(session.store.entries[name].backing)
            session.model.blocks[0].mlp.eval()
            flags = [module.training for module in session.model.modules()]
            before = _snapshot(session)
            data = SyntheticTokens(model_config.vocab_size, model_config.block_size)
            generator = torch.Generator().manual_seed(707)
            expected = {}
            with torch.no_grad():
                for split in ("train", "val"):
                    loss = 0.
                    for _ in range(training.eval_batches):
                        inputs, targets = data.batch(split, training.batch_size, generator)
                        loss += float(causal_loss_sum(reference(inputs), targets))
                    expected[split] = loss / (training.eval_batches * training.batch_size * model_config.block_size)
            actual = evaluate(session, data, training, torch.Generator().manual_seed(707))
            for split in expected:
                self.assertAlmostEqual(actual[split], expected[split], places=6)
            self.assertEqual(flags, [module.training for module in session.model.modules()])
            after = _snapshot(session)
            self.assertEqual(before[1], after[1])
            for key in before[0]:
                torch.testing.assert_close(before[0][key], after[0][key], rtol=0, atol=0)

            class BrokenData:
                block_size = model_config.block_size

                def batch(self, split, batch_size, generator):
                    raise RuntimeError("test evaluation failure")

            with self.assertRaisesRegex(RuntimeError, "test evaluation failure"):
                evaluate(session, BrokenData(), training, torch.Generator().manual_seed(707))
            self.assertEqual(flags, [module.training for module in session.model.modules()])


def _dp_worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import Communicator, ProcessGroups

    torch.set_num_threads(1)
    world = 2
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    groups = None
    try:
        dp = GroupSpec("dp", "replica", tuple(range(world)))
        groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world, (dp,))), backend="gloo", warmup=False)
        communicator = Communicator(groups)
        model_config = NanoGPTConfig(vocab_size=19, block_size=6, n_layer=2, n_head=2, n_embd=8, bias=True)
        training = TrainConfig(steps=2, batch_size=2, microbatches=2, learning_rate=.001,
            weight_decay=.03, grad_clip=.3, lr_schedule="constant", residency="streamed")
        torch.manual_seed(training.seed)
        reference = build_model(model_config)
        optimizer = _adamw_reference(reference, training)
        with make_session(model_config, training, rank=rank, world_size=world, communicator=communicator) as session:
            for step in range(2):
                scale = 1 / (world * training.microbatches * training.batch_size * model_config.block_size)
                optimizer.zero_grad(set_to_none=True)
                expected_loss = 0.
                for member in range(world):
                    for batch in _batches(model_config, training, rank=member, step=step):
                        loss = causal_loss_sum(reference(batch.input), batch.target) * scale
                        expected_loss += float(loss.detach())
                        loss.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                optimizer.step()
                result = session.engine.train_step(_batches(model_config, training, rank=rank, step=step),
                    causal_loss_sum, loss_scale=scale, control_group=dist.group.WORLD)
                loss = torch.tensor(result.local_loss, dtype=torch.float64)
                dist.all_reduce(loss)
                torch.testing.assert_close(loss, torch.tensor(expected_loss, dtype=torch.float64), rtol=3e-5, atol=3e-6)
                _check_parameters_and_adamw(session, reference, optimizer, step + 1)
    finally:
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for Gloo object certification")
class NanoGPTDistributedTrainingTests(unittest.TestCase):
    def test_two_rank_dp_matches_same_global_batch_dense_reference(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-dp-") as directory, ExitStack() as stack:
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(2)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_nanogpt_training", "worker",
                str(rank), rendezvous], cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(2)]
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
        _dp_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
