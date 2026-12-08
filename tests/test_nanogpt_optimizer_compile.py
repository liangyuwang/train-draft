"""Optional optimizer compilation keeps nanoGPT training and state equivalent."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples.nanogpt.model import NanoGPTConfig, build_model
from examples.nanogpt.training.config import TrainConfig
from examples.nanogpt.training.train import parse_args


class NanoGPTOptimizerCompileConfigTests(unittest.TestCase):
    def test_optimizer_compilation_is_opt_in_and_independent_of_blocks(self):
        _, _, default = parse_args([])
        self.assertFalse(default.compile_optimizer)
        self.assertEqual(default.optimizer_compile_backend, "inductor")
        _, _, compiled = parse_args(["--compile-optimizer", "--optimizer-compile-backend", "aot_eager"])
        self.assertTrue(compiled.compile_optimizer)
        self.assertFalse(compiled.compile_blocks)
        self.assertEqual(compiled.optimizer_compile_backend, "aot_eager")
        self.assertEqual(compiled.compile_backend, "inductor")
        _, _, blocks = parse_args(["--compile-blocks"])
        self.assertFalse(blocks.compile_optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            path.write_text(json.dumps({"compile_optimizer": True, "optimizer_compile_backend": "aot_eager"}))
            _, _, disabled = parse_args(["--config", str(path), "--no-compile-optimizer"])
            self.assertFalse(disabled.compile_optimizer)
        for value in (1, "true", None):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "compile_optimizer"):
                TrainConfig(compile_optimizer=value)
        for value in ("", " inductor", 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "optimizer_compile_backend"):
                TrainConfig(optimizer_compile_backend=value)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class NanoGPTCompiledOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def test_two_updates_match_full_model_with_current_lr_dropout_and_ties(self):
        import torch
        from tierweave.training import Microbatch
        from tierweave.training.optimizers import get_optimizer
        from examples.nanogpt.training.session import causal_loss_sum, make_session, optimizer_configs

        for kind, policy, residency in (("adamw", "retain", "resident"), ("muon", "recompute", "streamed")):
            with self.subTest(optimizer=kind, policy=policy):
                config = NanoGPTConfig(vocab_size=19, block_size=4, n_layer=1, n_head=2,
                                       n_embd=8, bias=True, dropout=.2)
                training = TrainConfig(steps=2, batch_size=2, microbatches=2, optimizer=kind,
                    learning_rate=.001, weight_decay=.03, grad_clip=.3, lr_schedule="constant",
                    activation_policy=policy, residency=residency,
                    compile_optimizer=True, optimizer_compile_backend="aot_eager")
                torch.manual_seed(training.seed)
                reference = build_model(config)
                settings = optimizer_configs(reference, training)

                def units(name, value):
                    head_dim = config.n_embd // config.n_head
                    if name.endswith("attention.qkv.weight"):
                        return value.split(head_dim, dim=0)
                    if name.endswith("attention.projection.weight"):
                        return value.split(head_dim, dim=1)
                    return (value,)

                if kind == "adamw":
                    groups = [{"params": [value], "weight_decay": settings[name].weight_decay}
                              for name, value in reference.named_parameters()]
                    optimizer = torch.optim.AdamW(groups, lr=training.learning_rate,
                                                  betas=(training.beta1, training.beta2), eps=1e-8)
                else:
                    states = {name: [get_optimizer(settings[name]).initial_state(unit, settings[name])
                                     for unit in units(name, value)]
                              for name, value in reference.named_parameters()}

                generator = torch.Generator().manual_seed(943)
                with patch("torch.compile", wraps=torch.compile) as compile_call, make_session(config, training) as session:
                    self.assertIs(session.model.embedding.token.weight, session.model.head.projection.weight)
                    for step in range(2):
                        rate = training.learning_rate / (step + 1)
                        batches = [Microbatch(torch.randint(config.vocab_size, (2, 4), generator=generator),
                                              torch.randint(config.vocab_size, (2, 4), generator=generator))
                                   for _ in range(training.microbatches)]
                        scale = 1 / (training.microbatches * training.batch_size * config.block_size)
                        reference.zero_grad(set_to_none=True)
                        torch.manual_seed(120 + step)
                        expected_loss = 0.
                        for batch in batches:
                            loss = causal_loss_sum(reference(batch.input), batch.target) * scale
                            expected_loss += float(loss.detach())
                            loss.backward()
                        torch.nn.utils.clip_grad_norm_(reference.parameters(), training.grad_clip)
                        if kind == "adamw":
                            for group in optimizer.param_groups:
                                group["lr"] = rate
                            optimizer.step()
                        else:
                            for name, parameter in reference.named_parameters():
                                algorithm = get_optimizer(settings[name])
                                effective = replace(settings[name], lr=rate)
                                for index, (unit, gradient) in enumerate(zip(
                                        units(name, parameter), units(name, parameter.grad))):
                                    direction, states[name][index] = algorithm.update_direction(
                                        gradient, states[name][index], effective, step + 1)
                                    algorithm.apply_master_(unit, direction, effective)
                        torch.manual_seed(120 + step)
                        result = session.engine.train_step(batches, causal_loss_sum, loss_scale=scale,
                                                           controls={"optimizer.lr": rate})
                        self.assertAlmostEqual(result.local_loss, expected_loss, places=6)
                        snapshot = session.store.state_dict()
                        self.assertEqual(set(snapshot["parameters"]), dict(reference.named_parameters()).keys())
                        self.assertNotIn("head.projection.weight", snapshot["parameters"])
                        for name, parameter in reference.named_parameters():
                            actual = snapshot["parameters"][name]
                            self.assertEqual((actual["version"], actual["optimizer_step"]), (step + 1, step + 1))
                            for field in ("backing", "master"):
                                torch.testing.assert_close(actual[field], parameter, rtol=5e-5, atol=4e-6)
                            if kind == "adamw":
                                expected_states = {"first_moment": optimizer.state[parameter]["exp_avg"],
                                                   "second_moment": optimizer.state[parameter]["exp_avg_sq"]}
                            elif name not in session.store.optimizer_task_keys:
                                expected_states = states[name][0]
                            else:
                                continue
                            for field, expected in expected_states.items():
                                torch.testing.assert_close(actual["optimizer_state"][field], expected,
                                                           rtol=5e-5, atol=4e-6)
                        for state in session.store.optimizer_unit_states.values():
                            expected = torch.stack([value["momentum"] for value in states[state.task.unit_key]])
                            torch.testing.assert_close(state.states["momentum"], expected, rtol=5e-5, atol=4e-6)
                            self.assertEqual(state.optimizer_step, step + 1)
                        self.assertTrue(all(entry.active_leases == 0 for entry in session.store.entries.values()))
                        self.assertEqual(session.store.pool.used_bytes, 0)
                        self.assertTrue(all(value.device.type == "meta" for value in session.model.parameters()))
                    self.assertGreater(compile_call.call_count, 0)
                    self.assertTrue(all(call.kwargs["fullgraph"] for call in compile_call.call_args_list))


if __name__ == "__main__":
    unittest.main()
