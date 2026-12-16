"""NanoGPT FSDP with two TP lanes per data replica, with and without sequence parallelism."""
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.parallel import ParallelConfig
from examples.training.config import TrainConfig
from examples.training.distribution import training_topology
from examples.training.session import causal_loss_sum, make_session, optimizer_configs
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import Microbatch, ParameterStore


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        for sequence in (False, True):
            parallel = ParallelConfig(dp=2, tp=2, sequence_parallel=sequence)
            mesh = training_topology(parallel)
            routes = {g.name: {"reduce_scatter": "torch_all_reduce_slice",
                               "all_gather_into_tensor": "torch_all_gather_concat"}
                      for g in mesh.groups() if g.kind == "replica"}
            with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
                _compare(rank, parallel, Communicator(groups, implementations=routes))
    finally:
        dist.destroy_process_group()


def _compare(rank, parallel, comm):
    import torch
    import torch.distributed as dist

    check = unittest.TestCase()
    model = NanoGPTConfig(vocab_size=17, block_size=6, n_layer=1, n_head=2, n_embd=8, bias=True)
    config = TrainConfig(parallel=parallel, batch_size=2, microbatches=2, learning_rate=.001,
                         grad_clip=.1, bucket_target_bytes=256, offload=())
    torch.manual_seed(config.seed)
    reference = build_model(model)
    parameters = dict(reference.named_parameters())
    recipes = optimizer_configs(reference, config)
    optimizer = torch.optim.AdamW([{"params": [p], "weight_decay": recipes[k].weight_decay}
                                   for k, p in parameters.items()],
                                  lr=config.learning_rate, betas=(config.beta1, config.beta2))
    settings = dict(rank=rank, world_size=4, communicator=comm, control_group=dist.group.WORLD)
    sharded = dict(weight_partition="sharded", communication_temporary_bytes=4096)
    if not parallel.sequence_parallel:
        # Plain DP skips the block-plan exchange. It still has to reject
        # divergent choices before any rank enters collective storage setup.
        options = {} if rank == 3 else sharded
        for mode in (parallel, ParallelConfig(dp=4)):
            with (patch.object(ParameterStore, "from_plan", side_effect=AssertionError("allocated store")),
                  check.assertRaisesRegex(ValueError, "settings.*differ"),
                  make_session(model, replace(config, parallel=mode), **settings, **options)):
                check.fail("inconsistent sharding")

    with make_session(model, config, **settings, **sharded) as session:
        shards = session.parameter_shards
        bias = shards["blocks.0.attention.projection.bias"]
        check.assertEqual(bias.gradient_reduction, "sum" if parallel.sequence_parallel else "none")
        qkv = shards[f"blocks.0.attention.qkv.weight/tp/{rank % 2}"]
        check.assertEqual(len(qkv.ranges), 3)
        check.assertEqual(session.loss_replication, 1 if parallel.sequence_parallel else 2)
        check.assertIsNone(session.store.optimizer_plan)
        expected_calls = Counter()
        for call in session.calls:
            for key in call.block.parameter_keys:
                group = f"tp-copy/{rank % 2}" if shards[key].is_sharded else "dp"
                expected_calls["all_gather_into_tensor", group] += 2 * config.microbatches
                expected_calls["reduce_scatter", group] += config.microbatches
        submit = comm.shard_collective
        actual_calls = Counter()

        def observe(ctx, call, output, source):
            actual_calls[call.operation, call.group] += 1
            return submit(ctx, call, output, source)

        for step in range(2):
            rng = torch.Generator().manual_seed(420 + step)
            data = torch.randint(model.vocab_size, (config.microbatches, 2, parallel.dp * config.batch_size,
                                                   model.block_size), generator=rng)
            scale = 1 / (config.microbatches * parallel.dp * config.batch_size * model.block_size)
            optimizer.zero_grad(set_to_none=True)
            batches, expected_loss = [], 0.
            for tokens, targets in data:
                loss = causal_loss_sum(reference(tokens), targets) * scale
                loss.backward()
                expected_loss += float(loss.detach())
                replica = rank // parallel.tp
                batches.append(Microbatch(*session.local_batch(tokens.chunk(parallel.dp)[replica],
                                                                targets.chunk(parallel.dp)[replica])))
            gradients = {k: p.grad.clone() for k, p in parameters.items()}
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), config.grad_clip)
            check.assertGreater(float(norm), config.grad_clip)
            optimizer.step()
            actual_calls.clear()
            with patch.object(comm, "shard_collective", observe):
                result = session.engine.train_step(batches, session.loss_fn, loss_scale=scale,
                                                   control_group=dist.group.WORLD)
            check.assertEqual(actual_calls, expected_calls)
            actual = torch.tensor(result.local_loss / session.loss_replication)
            dist.all_reduce(actual)
            torch.testing.assert_close(actual, torch.tensor(expected_loss))
            for key, entry in session.store.entries.items():
                shard = shards[key]
                param = parameters[shard.key]
                check.assertIsNone(entry.backing)
                check.assertIsNone(entry.gpu_weight)
                check.assertEqual(entry.active_leases, 0)
                check.assertEqual(entry.version, step + 1)
                check.assertEqual(entry.optimizer_step, step + 1)
                # A DP cut is in the concatenated TP tensor, including all three QKV intervals.
                def compare(label, actual, dense, atol):
                    if shard.is_sharded:
                        dense = torch.cat([dense.narrow(shard.axis, a, b - a) for a, b in shard.ranges],
                                          dim=shard.axis)
                    degree, ordinal = (parallel.dp, rank // parallel.tp) if shard.is_sharded else (4, rank)
                    width = (dense.numel() + degree - 1) // degree
                    expected = dense.flatten()[ordinal * width:(ordinal + 1) * width]
                    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=atol,
                        msg=lambda m: f"{parallel}, rank={rank}, step={step}, {key} {label}: {m}")

                compare("gradient", entry.gradient, gradients[shard.key], 2e-7)
                compare("master", entry.master, param.detach(), 3e-6)
                for field, name, atol in (("first_moment", "exp_avg", 2e-8), ("second_moment", "exp_avg_sq", 1e-9)):
                    compare(field, entry.optimizer_state[field], optimizer.state[param][name], atol)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class FSDPModelParallelTests(unittest.TestCase):
    def test_two_data_replicas_with_tensor_and_sequence_parallelism(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=4)
