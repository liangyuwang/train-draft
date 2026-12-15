"""Compare global actor weights across independent training and rollout partitions."""
from contextlib import redirect_stdout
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

from examples.grpo import train
from examples.grpo.placement import resolve


def _launch(directory, name, trainers, rollout, actor, inference, *, model=None, offload=None,
            microbatches=1, rollout_settings=None):
    path = Path(directory)
    output = path / f"{name}.pt"
    config = path / f"{name}.json"
    settings = {
        "training": {"parallel": actor, "offload": offload, "microbatches": microbatches},
        "inference": {"parallel": inference, "max_batch_size": 3, "page_size": 2,
                      "num_pages": 6, "prefill_chunk_size": 2},
        "grpo": {"placement": {"trainer_ranks": trainers, "rollout_ranks": rollout},
                 "rounds": 2, "policy_epochs": 1, "num_prompts": 3, "group_size": 3,
                 "seed": 61, "save_weights": str(output)},
    }
    settings["grpo"].update(rollout_settings or {})
    config.write_text(json.dumps(settings))
    world = len(set(trainers + rollout))
    command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}",
               "-m", "examples.grpo.train", "--config", str(config)]
    if model is not None:
        model_path = path / "model.json"
        model_path.write_text(json.dumps(model))
        command.extend(("--model-config", str(model_path)))
    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True,
        timeout=90, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    return output, events


def _disagree(rank, directory):
    import torch
    import torch.distributed as dist
    from examples.grpo.placement import agree_placement

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(directory / "group").as_uri(),
                            timeout=timedelta(seconds=20))
    try:
        args = train.parse_args([])
        for invalid in (False, True):
            if rank:
                if invalid:
                    args.placement = {"trainer_ranks": [0, 1], "rollout_ranks": [1]}
                else:
                    args.rounds += 1
            try:
                agree_placement(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"), dist.group.WORLD)
            except ValueError as error:
                assert ("rank 1" if invalid else "agree") in str(error), str(error)
            else:
                raise AssertionError("Divergent ranks were admitted")
        from dataclasses import replace
        args = train.parse_args([])
        # The training session owns block names. Its role-local validation
        # must reach the rollout before the latter enters a handoff group.
        args.training = replace(args.training, block_offload={"missing-block": ("optim_state",)})
        try:
            train.run(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"))
        except RuntimeError as error:
            assert "rank 0" in str(error) and "block_offload" in str(error), str(error)
        else:
            raise AssertionError("Trainer setup failure was not reported to every world rank")

        # The rollout-only rank must learn the final export result after stop.
        output = directory / "actor.pt"
        args = train.parse_args(["--rounds", "1", "--policy-epochs", "1", "--num-prompts", "2",
                                 "--group-size", "2", "--save-weights", str(output)])
        args.placement = {"trainer_ranks": [1], "rollout_ranks": [0]}
        check = unittest.TestCase()
        # Paths may differ by rank, but the writer cannot overwrite a
        # different participant's configuration on shared storage.
        if rank == 0:
            args.config = output
        with check.assertRaisesRegex(RuntimeError, "save-weights"):
            train.run(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"))
        check.assertFalse(output.exists())
        args.config = None
        with patch.object(torch, "save", side_effect=OSError("injected actor write failure")) as save:
            with check.assertRaisesRegex(RuntimeError, "injected actor write failure"), redirect_stdout(None):
                train.run(args, train.DEFAULT_MODEL_CONFIG, torch.device("cpu"))
            check.assertEqual(save.call_count, int(rank == 1))
        check.assertFalse(output.exists())
    finally:
        dist.destroy_process_group()


class GRPOPlacementTests(unittest.TestCase):
    def test_disjoint_and_colocated_validation_before_group_creation(self):
        from dataclasses import replace

        args = train.parse_args([])
        args.placement = {"trainer_ranks": [0, 1], "rollout_ranks": [1, 2]}
        with self.assertRaisesRegex(ValueError, "overlapping"):
            resolve(args, train.DEFAULT_MODEL_CONFIG, 3)
        args.placement = {"trainer_ranks": [0], "rollout_ranks": [0]}
        for mode in ("semi-async", "async"):
            args.mode = mode
            with self.assertRaisesRegex(ValueError, "sync"):
                resolve(args, train.DEFAULT_MODEL_CONFIG, 1)
        args.mode = "sync"
        args.training = replace(args.training, parallel={"cp": 2})
        args.placement = {"trainer_ranks": [0, 1], "rollout_ranks": [2]}
        with self.assertRaisesRegex(ValueError, "causal input length"):
            resolve(args, train.DEFAULT_MODEL_CONFIG, 3)

    def test_integer_settings_reject_booleans_and_fractions(self):
        from contextlib import redirect_stderr
        from io import StringIO

        with TemporaryDirectory() as directory:
            path = Path(directory) / "roles.json"
            for field, value in (("rounds", True), ("max_staleness", 0.5)):
                with self.subTest(field=field):
                    path.write_text(json.dumps({"grpo": {field: value}}))
                    with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                        train.parse_args(["--config", str(path)])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_mismatched_rank_settings_fail_collectively(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            mp.spawn(_disagree, args=(Path(directory),), nprocs=2)


    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_colocated_dp_to_tp_and_disjoint_tp_to_dense_match_dense_actor(self):
        import torch
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            expected, _ = _launch(directory, "dense", [0], [0], {}, {})
            reference = torch.load(expected, weights_only=True)
            for name, trainers, rollout, actor, inference in (
                ("colocated", [0, 1], [0, 1], {"dp": 2}, {"tp": 2}),
                ("disjoint", [0, 1], [2], {"tp": 2}, {}),
            ):
                with self.subTest(placement=name):
                    path, events = _launch(directory, name, trainers, rollout, actor, inference,
                                           offload=["weight", "master_weight", "optim_state", "grad"])
                    actual = torch.load(path, weights_only=True)
                    self.assertEqual(reference.keys(), actual.keys())
                    for key in actual:
                        torch.testing.assert_close(actual[key], reference[key], atol=2e-6, rtol=2e-4, msg=key)
                    rounds = [e for e in events if e["event"] == "round"]
                    self.assertEqual([e["behavior_version"] for e in rounds], [0, 1])
                    self.assertEqual([e["version"] for e in events if e["event"] == "evaluation"], [0, 2])
                    self.assertLess(max(e["updates"][0]["ratio_max_deviation"] for e in rounds), 2e-5)
                    self.assertGreater(rounds[1]["updates"][0]["reference_kl"], 1e-6)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_pipeline_context_shards_and_virtual_chunks_match_dense(self):
        import torch
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        model = dict(vocab_size=8, block_size=12, n_layer=4, n_head=4, n_embd=16, tie_weights=False)
        # The first sequence shard owns one of four response positions; the
        # second owns three. Both microbatches must use the global denominator.
        options = dict(model=model, microbatches=2, rollout_settings=dict(
            num_prompts=2, group_size=4, prompt_length=3, response_length=4))
        with TemporaryDirectory() as directory:
            baseline, control = _launch(directory, "reference", [0], [0], {}, {}, **options)
            reference = torch.load(baseline, weights_only=True)
            for name, rollout, inference in (("disjoint_pipeline", [4], {}),
                                             ("colocated_pipeline", [0, 1, 2, 3], {"tp": 4})):
                partition, events = _launch(directory, name, [0, 1, 2, 3], rollout,
                        {"pp": 2, "virtual_chunks": 2, "cp": 2}, inference, **options)
                actual = torch.load(partition, weights_only=True)
                self.assertEqual(actual.keys(), reference.keys())
                for key, expected in reference.items():
                    # CPU attention/reduction order can perturb near-zero first
                    # moments before AdamW normalizes them.
                    torch.testing.assert_close(actual[key], expected, atol=1e-5, rtol=2e-4, msg=key)
                    self.assertLess((actual[key] - expected).square().mean().sqrt().item(), 1e-6, key)
                for expected, event in zip(control, events, strict=True):
                    if event["event"] == "round":
                        for key in ("loss", "reference_kl", "clip_fraction", "ratio_max_deviation"):
                            self.assertAlmostEqual(event["updates"][0][key], expected["updates"][0][key], delta=2e-5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_expert_parallel_actor_and_rollout(self):
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            _, events = _launch(directory, "experts", [0, 1], [2, 3], {"dp": 2, "ep": 2}, {"ep": 2},
                                model=dict(vocab_size=8, block_size=8, n_layer=1, n_head=2, n_embd=16,
                                           num_experts=4, top_k=2))
        rounds = [e for e in events if e["event"] == "round"]
        self.assertEqual([e["behavior_version"] for e in rounds], [0, 1])
        self.assertLess(max(e["updates"][0]["ratio_max_deviation"] for e in rounds), 2e-5)
        self.assertGreater(rounds[1]["updates"][0]["reference_kl"], 1e-6)


if __name__ == "__main__":
    unittest.main()
