"""Model recipe CLI: resumable training, prepared data and explicit policies."""
import importlib.util
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.checkpoint_fixtures import read_payload


ROOT = Path(__file__).resolve().parents[1]


class NanoGPTConfigTests(unittest.TestCase):
    def test_output_guard_protects_the_run_and_its_checkpoint_paths(self):
        from examples.training.train import _check_output
        from tierweave.training.checkpointing import CheckpointInfo

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "run"
            run.mkdir()
            (run / "step_1").write_text("unrelated log")
            _check_output(run, None)
            settings = run / "config.json"
            settings.write_text("prior settings")
            with self.assertRaisesRegex(FileExistsError, "--out-dir"):
                _check_output(run, None)
            current = run / "step_00000005"
            current.mkdir()
            (current / "manifest.json").write_text("{}")
            restored = CheckpointInfo(5, current, {})
            latest = run / "latest.json"
            latest.write_text('{"step":5,"checkpoint":"step_00000005"}')
            with self.assertRaisesRegex(ValueError, "pointer"):
                _check_output(run, restored)
            for output in (run, current, current / "data" / "branch", run / "step_00000006",
                           run / "STEP_00000005" / "data" / "branch", run / "Step_00000006"):
                with self.subTest(output=output), self.assertRaisesRegex(FileExistsError, "--out-dir"):
                    _check_output(output, None)
            _check_output(run / "branch", restored)
            self.assertFalse((run / "branch").exists())
            self.assertEqual(settings.read_text(), "prior settings")

    def test_output_guard_does_not_replace_linked_run_files(self):
        from examples.training.train import _check_output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("latest.json", "config.json"):
                run = root / name.removesuffix(".json")
                run.mkdir()
                (run / name).symlink_to(root / "missing")
                with self.subTest(name=name), self.assertRaisesRegex(FileExistsError, "linked"):
                    _check_output(run, None)

    def test_integer_rates_keep_resume_metadata_and_emit_float_controls(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from examples.model.nanogpt import NanoGPTConfig
        from examples.training.config import TrainConfig, learning_rate, resume_contract

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            path.write_text(json.dumps({"learning_rate": 1, "min_lr": 0, "warmup_steps": 1, "decay_steps": 3}))
            training = TrainConfig.from_json(path)
        contract = resume_contract(NanoGPTConfig(), training, SimpleNamespace(signature={}), 1, "cpu")
        for name in ("learning_rate", "min_lr"):
            self.assertIs(type(contract["training"][name]), int)
        for schedule, expected in (("constant", (1.,) * 5), ("cosine", (1., 1., .5, 0., 0.))):
            config = replace(training, lr_schedule=schedule)
            for step, value in enumerate(expected):
                with self.subTest(schedule=schedule, step=step):
                    rate = learning_rate(config, step)
                    self.assertIs(type(rate), float)
                    self.assertAlmostEqual(rate, value)

    def test_matrix_batch_budget_round_trips_through_the_recipe(self):
        from types import SimpleNamespace
        from examples.model.nanogpt import NanoGPTConfig
        from examples.training.config import resume_contract
        from examples.training.train import parse_args

        dataset = SimpleNamespace(signature={})
        for args, budget in (([], 0), (["--optimizer-matrix-batch-bytes", "65536"], 65536)):
            _, model, training = parse_args(args)
            self.assertEqual(training.optimizer_matrix_batch_bytes, budget)
            contract = resume_contract(NanoGPTConfig(**model), training, dataset, 1, "cpu")
            self.assertNotIn("optimizer_matrix_batch_bytes", contract["training"])

    def test_model_and_training_files_are_independent(self):
        from examples.model.nanogpt import NanoGPTConfig
        from examples.training.train import parse_args

        root = ROOT / "examples"
        model_path = root / "model/nanogpt/configs/gpt2.json"
        shared = NanoGPTConfig.from_json(model_path)
        _, model, training = parse_args(["--model-config", str(model_path)])
        self.assertEqual(NanoGPTConfig(**model), shared)
        self.assertEqual((shared.n_layer, shared.n_embd), (12, 768))
        self.assertEqual((training.steps, training.dtype, training.warmup_steps), (10, "float32", 2))

        _, model, training = parse_args(["--config", str(root / "training/configs/gpt2.json")])
        self.assertEqual((model["n_layer"], model["n_embd"]), (2, 64))
        self.assertEqual((training.steps, training.dtype), (600000, "bfloat16"))

    def test_overrides_are_applied_before_validation(self):
        from examples.training.train import parse_args

        with tempfile.TemporaryDirectory() as directory:
            model_path, training_path = Path(directory) / "model.json", Path(directory) / "training.json"
            model_path.write_text(json.dumps({"n_embd": 15, "n_head": 2}))
            training_path.write_text(json.dumps({"learning_rate": 1e-6, "min_lr": 6e-5}))
            _, model, training = parse_args([
                "--model-config", str(model_path), "--config", str(training_path),
                "--n-embd", "16", "--learning-rate", ".002",
            ])
            self.assertEqual((model["n_embd"], model["n_head"]), (16, 2))
            self.assertEqual((training.learning_rate, training.min_lr), (.002, 6e-5))

    def test_configuration_scope_and_object_shape_are_strict(self):
        from examples.model.nanogpt import NanoGPTConfig
        from examples.training.config import TrainConfig

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for loader, foreign in ((NanoGPTConfig.from_json, {"steps": 3}),
                                    (TrainConfig.from_json, {"n_layer": 3})):
                for value in (foreign, {"model": {}, "training": {}}, {"typo": 1}):
                    with self.subTest(loader=loader, value=value):
                        path.write_text(json.dumps(value))
                        with self.assertRaises(TypeError):
                            loader(path)
                for value in ([], None, 3):
                    with self.subTest(loader=loader, value=value):
                        path.write_text(json.dumps(value))
                        with self.assertRaisesRegex(ValueError, "JSON object"):
                            loader(path)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class NanoGPTCLITests(unittest.TestCase):
    def run_train(self, output, *arguments, expected_error=None):
        result = subprocess.run([sys.executable, "-B", "-m", "examples.training.train",
            "--out-dir", str(output), "--n-layer", "1", "--n-head", "2", "--n-embd", "16",
            "--block-size", "8", "--batch-size", "2", "--microbatches", "2",
            "--dropout", ".2", "--eval-interval", "1", "--eval-batches", "1", *arguments],
            cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            text=True, capture_output=True, timeout=60)
        if expected_error is not None:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(expected_error, result.stderr)
            self.assertEqual(result.stdout, "")
            return
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def assert_nested_equal(self, left, right):
        import torch
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(type(left), type(right))
            self.assertEqual(len(left), len(right))
            for first, second in zip(left, right):
                self.assert_nested_equal(first, second)
        else:
            self.assertEqual(left, right)

    def test_resume_matches_uninterrupted_dropout_and_scheduled_optimizers(self):
        for optimizer in ("adamw", "muon"):
            with self.subTest(optimizer=optimizer), tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-cli-") as directory:
                complete, resumed = Path(directory) / "complete", Path(directory) / "resumed"
                schedule = ("--optimizer", optimizer, "--warmup-steps", "1", "--decay-steps", "4",
                            "--save-interval", "1", "--checkpoint-staging-mib", "1")
                full_log = self.run_train(complete, "--steps", "4", *schedule)
                first_log = self.run_train(resumed, "--steps", "2", *schedule, "--checkpoint-mode", "sync",
                                           "--bucket-target-bytes", str(4 << 20), "--optimizer-group-bytes", str(64 << 20))
                resumed_log = self.run_train(resumed, "--steps", "4", "--resume", str(resumed), *schedule)
                self.assertEqual(first_log[0]["bucket_target_bytes"], 4 << 20)
                self.assertEqual(resumed_log[0]["bucket_target_bytes"], 256 << 20)
                self.assertEqual(first_log[0]["optimizer_group_bytes"], 64 << 20)
                self.assertEqual(resumed_log[0]["optimizer_group_bytes"], 256 << 20)
                self.assertEqual(resumed_log[0]["start_step"], 2)
                self.assertEqual(full_log[0]["checkpoint_mode"], "async")
                queued = [record for record in full_log if record["event"] == "checkpoint_queued"]
                self.assertEqual([record["step"] for record in queued], [1, 2, 3, 4])
                self.assertTrue(all(0 < record["staging_bytes"] <= 1 << 20 for record in queued))
                self.assertTrue(all(record["staging_seconds"] >= 0 and record["backpressure_seconds"] >= 0
                                    for record in queued))
                self.assertEqual([record["step"] for record in full_log if record["event"] == "checkpoint"], [1, 2, 3, 4])
                self.assertEqual((full_log[-1]["event"], full_log[-1]["step"]), ("checkpoint", 4))
                self.assertFalse(any(record["event"] == "checkpoint_queued" for record in first_log))
                rates = [record["lr"] for record in full_log if record["event"] == "train"]
                self.assertGreater(rates[1], rates[2])
                self.assertGreater(rates[2], rates[3])
                for event in ("train", "eval"):
                    full = [{key: value for key, value in record.items() if key != "seconds"}
                            for record in full_log if record["event"] == event and record["step"] > 2]
                    resumed_values = [{key: value for key, value in record.items() if key != "seconds"}
                                      for record in resumed_log if record["event"] == event]
                    self.assertEqual(full, resumed_values)
                first = read_payload(complete / "step_00000004")
                second = read_payload(resumed / "step_00000004")
                self.assert_nested_equal(first, second)

    def test_only_the_output_runs_latest_checkpoint_can_resume_in_place(self):
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-resume-") as directory:
            source, branch = Path(directory) / "source", Path(directory) / "branch"
            self.run_train(source, "--steps", "5", "--save-interval", "3")
            historical, latest = source / "step_00000003", source / "step_00000005"
            pointer = (source / "latest.json").read_bytes()
            settings = (source / "config.json").read_bytes()

            # Step four is unoccupied. Publishing it would roll latest back.
            self.run_train(source, "--resume", str(historical), "--steps", "4", expected_error="--out-dir")
            self.assertFalse((source / "step_00000004").exists())
            self.assertEqual((source / "latest.json").read_bytes(), pointer)
            self.assertEqual((source / "config.json").read_bytes(), settings)

            forked = self.run_train(branch, "--resume", str(historical), "--steps", "5")
            self.assertEqual(forked[0]["start_step"], 3)
            self.assert_nested_equal(read_payload(latest), read_payload(branch / latest.name))
            # Matching step numbers and state do not confer ownership of another run.
            self.run_train(source, "--resume", str(branch), "--steps", "6", expected_error="--out-dir")
            self.assertEqual((source / "latest.json").read_bytes(), pointer)
            self.assertEqual((source / "config.json").read_bytes(), settings)
            # On a case-sensitive filesystem use a directory link for the alias.
            alias = source.with_name("SOURCE")
            if not alias.exists():
                alias.symlink_to(source, target_is_directory=True)
            self.assertTrue(alias.samefile(source))
            continued = self.run_train(alias, "--resume", str(latest), "--steps", "6")
            self.assertEqual(continued[0]["start_step"], 5)
            self.assertEqual(json.loads((source / "latest.json").read_text())["step"], 6)

    def test_prepared_text_infers_vocabulary_and_muon_defaults_to_heads(self):
        from examples.training.prepare import prepare_text
        with tempfile.TemporaryDirectory(prefix="tierweave-nanogpt-text-") as directory:
            root = Path(directory)
            source, data, output = root / "text.txt", root / "data", root / "run"
            source.write_text("abcdef\n" * 200, encoding="utf-8")
            prepare_text(source, data)
            records = self.run_train(output, "--steps", "2", "--data-dir", str(data), "--optimizer", "muon")
            self.assertEqual(records[0]["muon_unit"], "head")
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["model"]["vocab_size"], 7)
            self.assertEqual(config["training"]["lr_schedule"], "cosine")
            payload = read_payload(output / "step_00000002")
            state = payload["states"]["store"]["state"]
            self.assertEqual(payload["states"]["progress"]["state"], {"step": 2, "consumed_tokens": 64})
            self.assertEqual(len(state["optimizer_tasks"]), 2)
            self.assertIn("embedding.token.weight", state["parameters"])
            self.assertNotIn("head.projection.weight", state["parameters"])

    def test_muon_cosine_and_invalid_options(self):
        from examples.training.train import parse_args
        from examples.training.config import TrainConfig, learning_rate
        _, _, muon = parse_args(["--optimizer", "muon", "--lr-schedule", "cosine"])
        self.assertEqual(muon.lr_schedule, "cosine")
        self.assertEqual(muon.checkpoint_mode, "async")
        _, _, sync = parse_args(["--checkpoint-mode", "sync", "--checkpoint-staging-mib", "7"])
        self.assertEqual((sync.checkpoint_mode, sync.checkpoint_staging_mib), ("sync", 7))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--optimizer", "muon", "--lr-schedule", "invalid"])
        for arguments in (["--checkpoint-mode", "invalid"], ["--checkpoint-staging-mib", "-1"],
                          ["--bucket-target-bytes", "0"], ["--optimizer-group-bytes", "0"]):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(arguments)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"typo": 1}')
            with self.assertRaisesRegex(TypeError, "typo"):
                TrainConfig.from_json(path)
        config = TrainConfig(warmup_steps=2, decay_steps=4)
        self.assertAlmostEqual(learning_rate(config, 0), config.learning_rate / 2)
        self.assertAlmostEqual(learning_rate(config, 1), config.learning_rate)
        self.assertAlmostEqual(learning_rate(config, 3), (config.learning_rate + config.min_lr) / 2)
        self.assertEqual(learning_rate(config, 4), config.min_lr)


if __name__ == "__main__":
    unittest.main()
