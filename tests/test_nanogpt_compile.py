"""Optional nanoGPT compilation preserves tied weights and training state."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from examples.nanogpt.model import NanoGPTConfig, build_model
from examples.nanogpt.training.config import TrainConfig
from examples.nanogpt.training.train import parse_args


class NanoGPTCompileConfigTests(unittest.TestCase):
    def test_cli_boolean_override_and_backend_are_explicit(self):
        _, _, default = parse_args([])
        self.assertFalse(default.compile_blocks)
        self.assertEqual(default.compile_backend, "inductor")
        _, _, compiled = parse_args(["--compile-blocks", "--compile-backend", "aot_eager"])
        self.assertTrue(compiled.compile_blocks)
        self.assertEqual(compiled.compile_backend, "aot_eager")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            path.write_text(json.dumps({"compile_blocks": True, "compile_backend": "aot_eager"}))
            _, _, disabled = parse_args(["--config", str(path), "--no-compile-blocks"])
            self.assertFalse(disabled.compile_blocks)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "compile_blocks"):
                TrainConfig(compile_blocks=value)
        for value in ("", " inductor", 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "compile_backend"):
                TrainConfig(compile_backend=value)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class NanoGPTCompiledTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def test_deep_model_does_not_exhaust_one_forward_code_cache(self):
        import torch
        from tierweave.training import Microbatch
        from examples.nanogpt.training.session import causal_loss_sum, make_session

        config = NanoGPTConfig(vocab_size=17, block_size=3, n_layer=12, n_head=1, n_embd=4)
        training = TrainConfig(steps=2, batch_size=1, microbatches=1,
            compile_blocks=True, compile_backend="eager")
        tokens = torch.tensor([[1, 2, 3]])
        with make_session(config, training) as session:
            for step in range(2):
                result = session.engine.train_step([Microbatch(tokens, tokens)], causal_loss_sum,
                                                  loss_scale=1 / config.block_size)
                self.assertEqual(result.version, step + 1)
                self.assertTrue(torch.isfinite(torch.tensor(result.local_loss)))

    def test_two_updates_match_full_model_with_dropout_ties_and_checkpoint_state(self):
        import torch
        from tierweave.training import Microbatch
        from examples.nanogpt.training.session import causal_loss_sum, make_session

        for policy in ("retain", "recompute"):
            with self.subTest(policy=policy):
                config = NanoGPTConfig(vocab_size=19, block_size=4, n_layer=2, n_head=2,
                                       n_embd=8, bias=True, dropout=.2)
                training = TrainConfig(steps=2, batch_size=2, microbatches=2,
                    learning_rate=.001, weight_decay=.03, grad_clip=.3, lr_schedule="constant",
                    activation_policy=policy, residency="streamed" if policy == "recompute" else "resident",
                    compile_blocks=True, compile_backend="aot_eager")
                torch.manual_seed(training.seed)
                reference = build_model(config)
                groups = [{"params": [parameter], "weight_decay": training.weight_decay if parameter.ndim >= 2 else 0.}
                          for parameter in reference.parameters()]
                optimizer = torch.optim.AdamW(groups, lr=training.learning_rate,
                    betas=(training.beta1, training.beta2), eps=1e-8)
                generator = torch.Generator().manual_seed(943)
                with make_session(config, training) as session:
                    self.assertIs(session.model.embedding.token.weight, session.model.head.projection.weight)
                    self.assertEqual(session.calls[-1].block.parameter_names["projection.weight"],
                                     "embedding.token.weight")
                    for step in range(2):
                        batches = [Microbatch(torch.randint(config.vocab_size, (2, 4), generator=generator),
                                              torch.randint(config.vocab_size, (2, 4), generator=generator))
                                   for _ in range(training.microbatches)]
                        scale = 1 / (training.microbatches * training.batch_size * config.block_size)
                        optimizer.zero_grad(set_to_none=True)
                        torch.manual_seed(120 + step)
                        expected_loss = 0.
                        for batch in batches:
                            loss = causal_loss_sum(reference(batch.input), batch.target) * scale
                            expected_loss += float(loss.detach())
                            loss.backward()
                        torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                        optimizer.step()
                        torch.manual_seed(120 + step)
                        result = session.engine.train_step(batches, causal_loss_sum, loss_scale=scale)
                        self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                        snapshot = session.store.state_dict()
                        self.assertEqual(set(snapshot["parameters"]), dict(reference.named_parameters()).keys())
                        self.assertNotIn("head.projection.weight", snapshot["parameters"])
                        for key, parameter in reference.named_parameters():
                            actual = snapshot["parameters"][key]
                            self.assertEqual((actual["version"], actual["optimizer_step"]), (step + 1, step + 1))
                            torch.testing.assert_close(actual["backing"], parameter, rtol=3e-5, atol=3e-6)
                            torch.testing.assert_close(actual["master"], parameter, rtol=3e-5, atol=3e-6)
                            for field, reference_field in (("first_moment", "exp_avg"),
                                                           ("second_moment", "exp_avg_sq")):
                                torch.testing.assert_close(actual["optimizer_state"][field],
                                    optimizer.state[parameter][reference_field], rtol=5e-5, atol=3e-7)
                        self.assertTrue(all(entry.active_leases == 0 for entry in session.store.entries.values()))
                        self.assertEqual(session.store.pool.used_bytes, 0)
                        self.assertTrue(all(parameter.device.type == "meta" for parameter in session.model.parameters()))


if __name__ == "__main__":
    unittest.main()
