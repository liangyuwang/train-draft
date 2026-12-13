"""A TP4 × CP2 actor and a dense actor update from the very same online trajectories."""
from copy import deepcopy
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _local(full, shard):
    import torch
    if not shard.is_sharded:
        return full
    return torch.cat([full.narrow(shard.axis, start, stop - start) for start, stop in shard.ranges], dim=shard.axis)


def _worker():
    import torch
    import torch.distributed as dist
    from examples.grpo import train
    from examples.grpo.objective import GRPOTarget, action_logprobs, group_advantages, grpo_loss_sum
    from examples.model.nanogpt import NanoGPTConfig, build_model

    torch.set_num_threads(1)
    args = train.parse_args()
    model = NanoGPTConfig(vocab_size=8, block_size=10, n_layer=1, n_head=4, n_embd=16, bias=True)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    original = train.policy_steps
    dense = reference = optimizer = None

    def verify(trainer, prompts, responses, behavior, rewards):
        nonlocal dense, reference, optimizer
        if dense is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(args.training.seed)
                dense = build_model(model).eval()
            reference = deepcopy(dense).requires_grad_(False)
            optimizer = torch.optim.AdamW(dense.parameters(), lr=args.learning_rate,
                    betas=(args.training.beta1, args.training.beta2), weight_decay=0.)
        count, groups, length = responses.shape
        actions = responses.reshape(-1, length)
        inputs = torch.cat((prompts.repeat_interleave(groups, 0), actions), dim=1)[:, :-1].contiguous()
        with torch.no_grad():
            frozen = action_logprobs(reference(inputs)[:, -length:], actions)
        target = GRPOTarget(actions, behavior.reshape_as(actions), group_advantages(rewards).flatten(), frozen)
        optimizer.zero_grad(set_to_none=True)
        metrics = {}
        loss = grpo_loss_sum(dense(inputs)[:, -length:], target, clip_eps=args.clip_eps,
                             kl_beta=args.kl_beta, capture=metrics.update) / (count * groups)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense.parameters(), args.training.grad_clip)
        optimizer.step()

        store, shards = trainer.session.store, trainer.session.parameter_shards
        previous = {k: e.optimizer_state["first_moment"].clone() for k, e in store.entries.items()
                    if e.master is not None}
        updates = original(trainer, prompts, responses, behavior, rewards)
        assert len(updates) == 1
        for key, value in {"loss": loss, **metrics}.items():
            torch.testing.assert_close(torch.tensor(updates[0][key]), value.detach(), atol=2e-5, rtol=2e-4)
        params = dict(dense.named_parameters())
        assert {s.key for s in shards.values()} == params.keys()
        store.weights.materialize_backing()
        errors = torch.zeros(2)
        for key, entry in store.entries.items():
            shard = shards[key]
            param = params[shard.key]
            weight_ref = _local(param.detach(), shard)
            errors[0] = torch.maximum(errors[0], (entry.backing - weight_ref).abs().max())
            torch.testing.assert_close(entry.backing, weight_ref, atol=5e-6, rtol=2e-4,
                                       msg=lambda message: f"weight {key}: {message}")
            if key in previous:
                # The committed first moment contains the actual reduced and clipped gradient.
                beta = args.training.beta1
                grad = (entry.optimizer_state["first_moment"] - beta * previous[key]) / (1 - beta)
                grad_ref = _local(param.grad, shard)
                errors[1] = torch.maximum(errors[1], (grad - grad_ref).abs().max())
                torch.testing.assert_close(grad, grad_ref, atol=2e-6, rtol=2e-4,
                                           msg=lambda message: f"gradient {key}: {message}")
        dist.all_reduce(errors, op=dist.ReduceOp.MAX, group=trainer.control)
        if trainer.primary:
            print(json.dumps(dict(event="parity", version=trainer.version, loss=updates[0]["loss"],
                    dense_loss=loss.item(), weight_max_abs=errors[0].item(), gradient_max_abs=errors[1].item())),
                    flush=True)
        if trainer.version == 1:
            assigned = [None] * 8
            dist.all_gather_object(assigned, (set(previous), set(shards)), group=trainer.control)
            assert set.union(*(owned for owned, _ in assigned)) == set.union(*(keys for _, keys in assigned))
        return updates

    try:
        with patch.object(train, "policy_steps", verify):
            train.run(args, model, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class TPContextGRPOTests(unittest.TestCase):
    def test_tensor_lanes_share_context_action_intervals(self):
        from examples.grpo.policy import _action_slices, _completion_rows
        from examples.parallel import ParallelConfig
        from examples.training.distribution import sequence_partition

        layout = ParallelConfig(tp=4, cp=2, dp=2, pp=2)
        for rank in range(32):
            index = (rank // 4) % 2
            coords = sequence_partition(layout, rank)
            self.assertEqual(coords, (2, index))
            self.assertEqual(_completion_rows(9, layout, rank), (slice(0, 5), slice(5, 9))[rank // 16])
            # Four actions split 1:3. Moving the prompt boundary leaves the first CP rank empty.
            self.assertEqual(_action_slices(3, 4, *coords)[1], (slice(0, 1), slice(1, 4))[index])
            self.assertEqual(_action_slices(5, 2, *coords)[1], (slice(0, 0), slice(0, 2))[index])

    def test_tp4_cp2_matches_dense_on_same_rollouts_after_two_publications(self):
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            config = Path(directory) / "roles.json"
            config.write_text(json.dumps({
                "training": {"parallel": {"tp": 4, "cp": 2}, "microbatches": 2},
                "inference": {"parallel": {}},
                "grpo": {"placement": {"trainer_ranks": list(range(8)), "rollout_ranks": [8]},
                         "rounds": 2, "policy_epochs": 1, "num_prompts": 2, "group_size": 4,
                         "prompt_length": 3, "response_length": 4, "seed": 17, "learning_rate": .001},
            }))
            command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=9",
                       "-m", "tests.test_nanogpt_grpo_tp_cp", "--config", str(config)]
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True,
                timeout=120, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        self.assertEqual([e["version"] for e in events if e["event"] == "evaluation"], [0, 2])
        rounds = [e for e in events if e["event"] == "round"]
        self.assertEqual([e["behavior_version"] for e in rounds], [0, 1])
        self.assertLess(max(e["updates"][0]["ratio_max_deviation"] for e in rounds), 2e-5)
        self.assertGreater(rounds[-1]["updates"][0]["reference_kl"], 0.)


if __name__ == "__main__":
    if "RANK" in os.environ:
        _worker()
    else:
        unittest.main()
