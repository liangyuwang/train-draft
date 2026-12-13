"""Compare the exposed interleaved DP/PP recipe to one unsharded optimizer step."""
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def _worker(rank, rendezvous, degrees):
    import torch
    import torch.distributed as dist
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from examples.parallel import ParallelConfig
    from examples.training.config import TrainConfig
    from examples.training.data import SyntheticTokens
    from examples.training.distribution import training_topology
    from examples.training.session import causal_loss_sum, evaluate, make_session
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch

    torch.set_num_threads(1)
    parallel = ParallelConfig(**degrees)
    world = parallel.dp * parallel.pp * parallel.tp * parallel.cp
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous, timeout=timedelta(seconds=60))
    data_rank = rank // (parallel.pp * parallel.tp * parallel.cp)
    config = TrainConfig(parallel=parallel, batch_size=2, microbatches=2, eval_batches=1, residency="streamed",
                         bucket_target_bytes=1024, optimizer_shard_size=1)
    model = NanoGPTConfig(n_layer=4, n_head=2, n_embd=8, vocab_size=13, block_size=4, tie_weights=False,
                          num_experts=4 if parallel.ep > 1 else 0, top_k=2 if parallel.ep > 1 else 1)
    groups = ProcessGroups.create(training_topology(parallel), backend="gloo")
    try:
        with make_session(model, config, rank=rank, world_size=world, communicator=Communicator(groups),
                          control_group=dist.group.WORLD) as session:
            torch.manual_seed(config.seed)
            dense = build_model(model)
            reference = torch.optim.AdamW([{"params": [p], "weight_decay": config.weight_decay if p.ndim >= 2 else 0}
                                           for p in dense.parameters()], lr=config.learning_rate, betas=(config.beta1, config.beta2))
            data = SyntheticTokens(model.vocab_size, model.block_size)
            scale = 1 / (config.batch_size * model.block_size * config.microbatches * parallel.dp)
            local, expected_loss = [], 0.0
            for copy in range(parallel.dp):
                rng = torch.Generator().manual_seed(100 + copy)
                for _ in range(config.microbatches):
                    x, y = data.batch("train", config.batch_size, rng)
                    loss = scale * causal_loss_sum(dense(x), y)
                    loss.backward()
                    expected_loss += loss.item()
                    if data_rank == copy:
                        local.append(Microbatch(*session.local_batch(x, y)))
            torch.nn.utils.clip_grad_norm_(dense.parameters(), config.grad_clip)
            reference.step()
            result = session.engine.train_step(local, session.loss_fn, loss_scale=scale, control_group=dist.group.WORLD)
            actual_loss = torch.tensor(float(result.local_loss))
            dist.all_reduce(actual_loss)
            torch.testing.assert_close(actual_loss / session.loss_replication, torch.tensor(expected_loss))
            weights = dict(dense.named_parameters())
            assert {shard.key for shard in session.parameter_shards.values()} < weights.keys()
            for name, entry in session.store.entries.items():
                shard = session.parameter_shards[name]
                value = weights[shard.key]
                if shard.is_sharded:
                    value = torch.cat([value.narrow(shard.axis, lo, hi - lo) for lo, hi in shard.ranges], dim=shard.axis)
                torch.testing.assert_close(entry.backing, value, rtol=1e-4, atol=3e-6)

            scores = evaluate(session, data, config, torch.Generator().manual_seed(50 + data_rank),
                              rank=rank, world_size=world, control_group=dist.group.WORLD)
            expected = {split: 0.0 for split in scores}
            with torch.no_grad():
                for copy in range(parallel.dp):
                    rng = torch.Generator().manual_seed(50 + copy)
                    for split in scores:
                        x, y = data.batch(split, config.batch_size, rng)
                        expected[split] += causal_loss_sum(dense(x), y).item() / (x.numel() * parallel.dp)
            torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-6)
    finally:
        groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class NanoGPTPipelineTrainingTests(unittest.TestCase):
    def run_layout(self, **degrees):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("Gloo is required")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "rendezvous").as_uri(), degrees), nprocs=4)

    def test_replicated_interleaved_pipeline(self):
        self.run_layout(dp=2, pp=2, virtual_chunks=2)

    def test_tensor_parallel_pipeline(self):
        self.run_layout(tp=2, pp=2)

    def test_context_parallel_pipeline(self):
        self.run_layout(cp=2, pp=2)

    def test_expert_parallel_pipeline(self):
        self.run_layout(dp=2, pp=2, ep=2)
