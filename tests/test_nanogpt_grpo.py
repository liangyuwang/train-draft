"""Run nanoGPT GRPO with a dense trainer and a two-rank tensor-parallel rollout."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class NanoGPTGRPOTests(unittest.TestCase):
    def test_dense_to_tensor_parallel_rollout_with_two_policy_epochs(self):
        import torch.distributed as dist

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        result = subprocess.run([
            sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=3",
            "-m", "examples.nanogpt.grpo.train", "--device", "cpu",
            "--rounds", "2", "--policy-epochs", "2", "--num-prompts", "4", "--group-size", "8", "--seed", "123",
        ], cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, timeout=90,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        rounds = [record for record in records if record["event"] == "round"]
        evaluations = [record for record in records if record["event"] == "evaluation"]
        self.assertEqual([record["behavior_version"] for record in rounds], [0, 2])
        self.assertEqual([record["version"] for record in evaluations], [0, 4])
        self.assertEqual([record["rollout_tp_size"] for record in evaluations], [2, 2])
        for record in (*rounds, *evaluations):
            self.assertTrue(math.isfinite(record["mean_reward"]))

        for record in rounds:
            version = record["behavior_version"]
            first, second = record["updates"]
            self.assertEqual([first["version"], second["version"]], [version + 1, version + 2])
            # The sampler used the current actor at the start of each round.
            # Its behavior logprobs stay fixed across the next optimizer step.
            self.assertLess(first["ratio_max_deviation"], 1e-4)
            self.assertGreater(second["ratio_max_deviation"], 1e-4)
            self.assertGreater(second["reference_kl"], 1e-8)
            for update in (first, second):
                self.assertTrue(all(math.isfinite(update[key])
                                    for key in ("loss", "ratio_max_deviation", "reference_kl")))
                self.assertTrue(0 <= update["clip_fraction"] <= 1)
        # By round two the actor and the freshly published sampler agree with
        # each other, while the original reference policy remains independent.
        self.assertAlmostEqual(rounds[0]["updates"][0]["reference_kl"], 0.0, delta=1e-6)
        self.assertGreater(rounds[1]["updates"][0]["reference_kl"], 1e-8)


if __name__ == "__main__":
    unittest.main()
