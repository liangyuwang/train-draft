"""CPU/Gloo nanoGPT training recipes agree with unsharded updates and global loss."""
from contextlib import closing, nullcontext
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def _check_optimizer_rules(rank):
    """Resolve one global Muon override, even on ranks without a matching parameter."""
    import torch
    import torch.distributed as dist
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from examples.parallel import ParallelConfig
    from examples.training.config import TrainConfig, optimizer_controls
    from examples.training.distribution import training_topology
    from examples.training.session import make_session
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch, ParameterStore
    from tierweave.training.optimizers import OptimizerUnitLayout

    qkv = "blocks.0.attention.qkv.weight"
    for parallel, target, ranks_with_target in (
        (ParallelConfig(dp=2), qkv, {0, 1}),
        (ParallelConfig(tp=2), qkv, {0, 1}),
        (ParallelConfig(pp=2), "blocks.1.attention.qkv.weight", {1}),
        (ParallelConfig(dp=2, ep=2), "blocks.0.mlp.experts.15.up.weight", {1}),
    ):
        # Both the router and each expert's up matrix have shape [16, 4].
        experts = 16 if parallel.ep > 1 else 0
        model = NanoGPTConfig(vocab_size=13, block_size=4, n_layer=parallel.pp, n_head=2, n_embd=4,
                              tie_weights=parallel.pp == 1, bias=True, num_experts=experts, top_k=experts or 1)
        shapes = {key: tuple(value.shape) for key, value in build_model(model).named_parameters()}
        if experts:
            assert shapes["blocks.0.mlp.router.weight"] == shapes[target] == (16, 4)
        pattern = "blocks.*.attention.qkv.weight" if target == qkv else target
        config = TrainConfig(parallel=parallel, batch_size=1, microbatches=1, lr_schedule="constant",
            optimizer_rules=[{"pattern": pattern, "optimizer": "muon", "lr_group": "fast"}],
            lr_groups={"fast": {"learning_rate": .002, "lr_schedule": "cosine", "warmup_steps": 0,
                                "decay_steps": 1, "min_lr": 0.}})
        with closing(ProcessGroups.create(training_topology(parallel), backend="gloo")) as groups:
            options = dict(rank=rank, world_size=2, communicator=Communicator(groups), control_group=dist.group.WORLD)
            with make_session(model, config, **options) as session:
                policy = session.optimizer_policy
                assert policy.assignments.keys() == shapes.keys() and policy.unmatched == ()
                for name, choice in policy.assignments.items():
                    assert choice.parameter.shape == shapes[name], name
                    assert choice.winner == (pattern if name == target else None), name
                    assert choice.optimizer.kind == ("muon" if name == target else "adamw"), name
                    control = "optimizer.fast.lr" if name == target else "optimizer.lr"
                    assert dict(choice.optimizer.bindings)["lr"] == control, name
                unit = None if experts else OptimizerUnitLayout(0, 2)
                assert policy.assignments[target].unit_layout == unit
                managed = {task.unit_key for task in session.store.optimizer_tasks.values()}
                assert managed == (set() if experts else {target})
                local = {shard.key: session.store.entries[k] for k, shard in session.parameter_shards.items()}
                assert (target in local) == (rank in ranks_with_target)
                for name, entry in local.items():
                    assert entry.spec.optimizer == policy.assignments[name].optimizer, name

                # Stop only the named group's weights on a warm plan. Every rank supplies both controls.
                other = ("blocks.0.mlp.router.weight" if experts else
                         f"blocks.{rank if parallel.pp > 1 else 0}.attention.projection.weight")
                tokens = torch.arange(4).reshape(1, 4) + (rank if parallel.dp > 1 else 0)
                batch = Microbatch(*session.local_batch(tokens, tokens + 1))
                for step, rate in enumerate((.002, 0.)):
                    controls = optimizer_controls(config, step)
                    assert controls == {"optimizer.lr": config.learning_rate, "optimizer.fast.lr": rate}
                    before = {k: local[k].backing.clone() for k in (target, other) if k in local}
                    guard = patch.object(session.engine, "_compile_step", side_effect=AssertionError("Recompiled"))
                    with (guard if step else nullcontext()):
                        session.engine.train_step([batch], session.loss_fn, loss_scale=1 / (4 * parallel.dp),
                                                  controls=controls, control_group=dist.group.WORLD)
                    session.store.weights.materialize_backing()
                    assert not torch.equal(before[other], local[other].backing)
                    if target in local:
                        assert torch.equal(before[target], local[target].backing) == (rate == 0.), target

            if parallel == ParallelConfig(dp=2):
                # Only rank 1 changes its declarations. Both ranks must stop
                # before either chooses a different subgroup creation path.
                for override, error in (
                    ({"optimizer_shard_size": 1}, "(?i)optimizer.*differ"),
                    ({"optimizer_rules": [{"pattern": qkv, "optimizer": "muon"}]}, "(?i)optimizer.*differ"),
                    ({"optimizer_rules": [{"pattern": "blocks.0.attention.qkv.bias", "optimizer": "muon"}]},
                     "(?i)optimizer.*rank 1.*muon"),
                ):
                    invalid = TrainConfig(parallel=parallel, **(override if rank else {}))
                    with (patch.object(ParameterStore, "from_plan", side_effect=AssertionError("Allocated store")),
                          unittest.TestCase().assertRaisesRegex(ValueError, error),
                          make_session(model, invalid, **options)):
                        raise AssertionError("Accepted inconsistent optimizer declarations")


def _worker(rank, world_size, rendezvous):
    import torch
    import torch.distributed as dist
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from examples.parallel import ParallelConfig
    from examples.training.config import TrainConfig
    from examples.training.distribution import training_topology
    from examples.training.session import causal_loss_sum, make_session, optimizer_configs
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    parent = dist.new_group([0, 1], backend="gloo") if world_size == 3 else None
    if world_size == 3 and rank == 2:
        # The rollout-only participant never enters any optimizer or CPU data group.
        dist.barrier()
        dist.destroy_process_group()
        return
    trainers = 2 if world_size == 3 else world_size
    if world_size == 3:
        recipes = [(ParallelConfig(dp=2), {"optimizer_shard_size": 1, "offload": ["master_weight", "optim_state", "grad"]})]
    elif world_size == 2:
        recipes = [
            (ParallelConfig(tp=2), {}),
            (ParallelConfig(tp=2, sequence_parallel=True), {"residency": "streamed"}),
            (ParallelConfig(cp=2), {}),
            (ParallelConfig(cp=2, ep=2), {}),
            (ParallelConfig(dp=2, ep=2), {}),
            (ParallelConfig(dp=2), {"optimizer_shard_size": 1, "offload": ["master_weight", "optim_state", "grad"]}),
        ]
    else:
        recipes = [(ParallelConfig(dp=4), {"optimizer_shard_size": 2}),
                   (ParallelConfig(dp=2, tp=2), {}),
                   (ParallelConfig(tp=2, cp=2, sequence_parallel=True), {"activation_policy": "recompute"}),
                   (ParallelConfig(dp=2, tp=2, sequence_parallel=True, ep=4), {})]
    try:
        for parallel, options in recipes:
            groups = ProcessGroups.create(training_topology(parallel), backend="gloo", parent_group=parent)
            try:
                length = 8 if parallel.cp > 1 and parallel.sequence_parallel else 6
                model = NanoGPTConfig(vocab_size=17, block_size=length, n_layer=1, n_head=2, n_embd=8,
                                      bias=True, num_experts=4 if parallel.ep > 1 else 0,
                                      top_k=2 if parallel.ep > 1 else 1)
                config = TrainConfig(parallel=parallel, **options, grad_clip=.1, learning_rate=.001,
                                     batch_size=2, microbatches=1, bucket_target_bytes=256)
                torch.manual_seed(config.seed)
                reference = build_model(model)
                parameters = dict(reference.named_parameters())
                policies = optimizer_configs(reference, config)
                optimizer = torch.optim.AdamW(
                    [{"params": [value], "weight_decay": policies[name].weight_decay}
                     for name, value in parameters.items()], lr=config.learning_rate, betas=(config.beta1, config.beta2))
                # A rollout-only rank never joins the training setup collective.
                with make_session(model, config, rank=rank, world_size=trainers, communicator=Communicator(groups)) as session:
                    for step in range(2):
                        generator = torch.Generator().manual_seed(420 + step)
                        tokens, targets = torch.randint(17, (2, parallel.dp * 2, length), generator=generator)
                        optimizer.zero_grad(set_to_none=True)
                        expected = causal_loss_sum(reference(tokens), targets) / targets.numel()
                        expected.backward()
                        for value in parameters.values():
                            if value.grad is None:
                                value.grad = torch.zeros_like(value)
                        torch.nn.utils.clip_grad_norm_(reference.parameters(), config.grad_clip)
                        optimizer.step()
                        start = 2 * (rank // (parallel.tp * parallel.cp))
                        batch = Microbatch(*session.local_batch(tokens[start:start + 2], targets[start:start + 2]))
                        result = session.engine.train_step([batch], causal_loss_sum, loss_scale=1 / targets.numel(),
                                                           control_group=parent if parent is not None else dist.group.WORLD)
                        actual = torch.tensor(result.local_loss / session.loss_replication)
                        dist.all_reduce(actual, group=parent)
                        torch.testing.assert_close(actual, expected.detach())
                        session.store.weights.materialize_backing()
                        for key, entry in session.store.entries.items():
                            shard = session.parameter_shards[key]
                            full = parameters[shard.key].detach()
                            local = (torch.cat([full.narrow(shard.axis, a, b - a) for a, b in shard.ranges],
                                               dim=shard.axis) if shard.is_sharded else full)
                            torch.testing.assert_close(entry.backing, local, rtol=2e-4, atol=3e-6,
                                msg=lambda message: f"{parallel}, step={step}, {key}: {message}")
            finally:
                groups.close()
        if world_size == 2:
            _check_optimizer_rules(rank)
    finally:
        if parent is not None:
            dist.destroy_process_group(parent)
            dist.barrier()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class NanoGPTParallelTrainingTests(unittest.TestCase):
    def run_mesh(self, size):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "rendezvous").as_uri()
            workers = []
            logs = []
            try:
                for i in range(size):
                    logs.append(open(Path(directory) / f"rank{i}", "w+"))
                    workers.append(subprocess.Popen([sys.executable, "-B", "-m", "tests.test_nanogpt_training_parallel",
                        str(i), str(size), url], env=env, cwd=root, stdout=logs[-1], stderr=subprocess.STDOUT))
                statuses = [worker.wait(timeout=100) for worker in workers]
                for log in logs:
                    log.seek(0)
                self.assertEqual(statuses, [0] * size, "\n".join(log.read() for log in logs))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)
                for log in logs:
                    log.close()

    def test_tp_sp_cp_ep_and_optimizer_ownership(self):
        self.run_mesh(2)

    def test_optimizer_and_cpu_groups_only_require_the_trainer_ranks(self):
        self.run_mesh(3)

    def test_tp_data_replicas_and_nested_expert_group(self):
        self.run_mesh(4)


if __name__ == "__main__":
    _worker(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
