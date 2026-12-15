"""The nanoGPT comparison uses the training example's model, batches and loss."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import nanogpt
from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.data import SyntheticTokens
from examples.training.session import causal_loss_sum
from tierweave.benchmarking import run_benchmark


class NanoGPTDeclarationTests(unittest.TestCase):
    def test_smoke_model_and_input_contract(self):
        path = Path(__file__).resolve().parents[1] / "examples/model/nanogpt/configs/smoke.json"
        case = nanogpt.nanogpt_training_case(batch_size=4)
        self.assertEqual(case.conditions["model"], asdict(NanoGPTConfig.from_json(path)))
        self.assertTrue(case.conditions["model"]["tie_weights"])
        self.assertEqual(case.reference, "eager")
        for values in ({"batch_size": 0}, {"batch_size": True}, {"seed": -1}, {"device": "invalid"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                nanogpt.nanogpt_training_case(**{"batch_size": 4, **values})


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class NanoGPTComparisonTests(unittest.TestCase):
    def test_matches_smoke_model_backward_and_preserves_global_rng(self):
        import torch

        case = nanogpt.nanogpt_training_case(batch_size=2, seed=41)
        state = torch.get_rng_state()
        with case.prepare("sdpa") as prepared:
            actual = prepared.snapshot(prepared.run())
        report = run_benchmark(case, ["sdpa"], warmup=1, repeats=2, verify_timed=True)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual([r.status for r in report.results], ["reference", "passed"])

        config = NanoGPTConfig(**case.conditions["model"])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(41)
            model = build_model(config, attention="eager")
        data = SyntheticTokens(config.vocab_size, config.block_size)
        self.addCleanup(data.close)
        tokens, targets = data.batch("train", 2, torch.Generator().manual_seed(41))
        logits = model(tokens)
        loss = causal_loss_sum(logits, targets) / targets.numel()
        loss.backward()
        expected = {"logits": logits, "loss": loss}
        expected.update({f"{key}_gradient": param.grad for key, param in model.named_parameters()})
        self.assertEqual({c.name for c in report.results[-1].checks}, set(expected))
        self.assertIn("embedding.token.weight_gradient", actual)
        self.assertNotIn("head.projection.weight_gradient", actual)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)

    def test_one_bad_timed_gradient_invalidates_the_candidate(self):
        for multiplier, reason in ((-1, "numerical check"), (float("inf"), "nonfinite")):
            with self.subTest(reason=reason):
                first = True

                def perturb(grad):
                    nonlocal first
                    if first:
                        first = False
                        return grad * multiplier
                    return grad

                def modified(config, *, attention):
                    model = build_model(config, attention=attention)
                    if attention == "sdpa":
                        model.embedding.token.weight.register_hook(perturb)
                    return model

                case = nanogpt.nanogpt_training_case(batch_size=2)
                with patch.object(nanogpt, "build_model", modified):
                    report = run_benchmark(case, ["sdpa"], warmup=0, repeats=2, verify_timed=True)
                candidate = report.results[-1]
                self.assertEqual(candidate.status, "mismatch")
                self.assertEqual(len(candidate.seconds), 2)
                self.assertIn("embedding.token.weight_gradient", candidate.reason)
                self.assertIn(reason, candidate.reason)
                self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])


if __name__ == "__main__":
    unittest.main()
