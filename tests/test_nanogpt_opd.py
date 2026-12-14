"""Compare on-policy sampling and student updates against direct eager PyTorch."""
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.config import TrainConfig
from examples.training.data import SyntheticTokens


def _reference(student_config, teacher, config, prompt_length, response_length, temperature, replicas):
    import torch

    torch.manual_seed(config.seed)
    student = build_model(student_config)
    params = [{"params": [p], "weight_decay": config.weight_decay if p.ndim >= 2 else 0.}
              for p in student.parameters()]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, betas=(config.beta1, config.beta2))
    data = SyntheticTokens(student_config.vocab_size, prompt_length)
    prompts = torch.Generator().manual_seed(config.seed + 1000)
    sampling = [torch.Generator().manual_seed(config.seed + 2000 + i) for i in range(replicas)]
    metrics = []
    for _ in range(config.steps):
        sequence, _ = data.batch("train", config.batch_size, prompts)
        with torch.no_grad():
            sequences, behavior = [], []
            for prefix, generator in zip(sequence.tensor_split(replicas), sampling):
                if not len(prefix):
                    continue
                log_probs = []
                for _ in range(response_length):
                    dist = (student(prefix)[:, -1].float() / temperature).log_softmax(-1)
                    token = torch.multinomial(dist.exp(), 1, generator=generator)
                    log_probs.append(dist.gather(-1, token))
                    prefix = torch.cat((prefix, token), dim=1)
                sequences.append(prefix)
                behavior.append(torch.cat(log_probs, dim=1))
            sequence = torch.cat(sequences)
            actions = sequence[:, prompt_length:, None]
            inputs = sequence[:, :-1]
            teacher_logp = (teacher(inputs)[:, prompt_length - 1:].float() / temperature).log_softmax(-1)
            advantage = teacher_logp.gather(-1, actions).squeeze(-1) - torch.cat(behavior)
        student_logp = (student(inputs)[:, prompt_length - 1:].float() / temperature).log_softmax(-1)
        loss = -(student_logp.gather(-1, actions).squeeze(-1) * advantage).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), config.grad_clip)
        optimizer.step()
        metrics.append((loss.item(), -advantage.mean().item()))
    return dict(student.named_parameters()), metrics


class DenseUpdateReference:
    def compare_updates(self, *, world=1, roles=None, student_config=None, teacher_config=None,
                        batch_size=3, prompt_length=3, response_length=3):
        import torch

        teacher_config = teacher_config or NanoGPTConfig(n_layer=2, n_head=4, n_embd=16, vocab_size=17, block_size=8)
        student_config = student_config or NanoGPTConfig(n_layer=1, n_head=2, n_embd=8, vocab_size=17, block_size=6)
        config = TrainConfig(steps=2, batch_size=batch_size, seed=41, learning_rate=.008)
        temperature = .75
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            directory = Path(tmp)
            for name, model_config in (("student", student_config), ("teacher", teacher_config)):
                (directory / f"{name}.json").write_text(json.dumps(asdict(model_config)))
            torch.manual_seed(717)
            teacher = build_model(teacher_config).eval()
            checkpoint, output = directory / "teacher.pt", directory / "student.pt"
            torch.save(dict(teacher.named_parameters()), checkpoint)
            replicas = roles['inference']['parallel'].get('dp', 1) if roles else 1
            expected, metrics = _reference(student_config, teacher, config, prompt_length, response_length,
                                           temperature, replicas)
            command = [sys.executable, "-B"]
            if world > 1:
                command += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}"]
            command += ["-m", "examples.opd.train", "--device", "cpu", "--teacher-checkpoint", str(checkpoint),
                        "--teacher-model-config", str(directory / "teacher.json"),
                        "--student-model-config", str(directory / "student.json"),
                        "--steps", str(config.steps), "--seed", str(config.seed), "--batch-size", str(config.batch_size),
                        "--learning-rate", str(config.learning_rate), "--temperature", str(temperature),
                        "--prompt-length", str(prompt_length), "--response-length", str(response_length),
                        "--save-weights", str(output)]
            if roles is not None:
                path = directory / "roles.json"
                path.write_text(json.dumps(roles))
                command.extend(["--config", str(path)])
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                                    timeout=120, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            self.assertEqual(result.returncode, 0, result.stderr)
            events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            updates = [event for event in events if event["event"] == "train"]
            self.assertEqual([row["rollout_version"] for row in updates], [0, 1])
            for row, (loss, sampled_reverse_kl) in zip(updates, metrics):
                self.assertAlmostEqual(row["sampled_reverse_kl"], sampled_reverse_kl, delta=1e-6)
                self.assertAlmostEqual(row["loss"], loss, delta=3e-6)
            actual = torch.load(output, weights_only=True, map_location="cpu")
            self.assertEqual(actual.keys(), expected.keys())
            for key, weight in actual.items():
                torch.testing.assert_close(weight, expected[key], rtol=1e-4, atol=3e-6, msg=lambda m: f"{key}: {m}")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class OnPolicyDistillationTests(DenseUpdateReference, unittest.TestCase):
    def test_each_rollout_uses_updated_student(self):
        self.compare_updates()

    def test_remote_teacher_matches_full_logit_reference(self):
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("requires Gloo")
        self.compare_updates(world=2)
