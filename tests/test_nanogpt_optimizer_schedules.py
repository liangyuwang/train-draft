"""Exercise named learning-rate schedules from JSON through the example update loops."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.model.nanogpt import NanoGPTConfig
from examples.training.config import LearningRateSchedule, OptimizerRule, TrainConfig, optimizer_controls, resume_contract


def _settings():
    return {
        "steps": 2, "batch_size": 2, "microbatches": 1, "eval_interval": 0, "checkpoint_mode": "sync",
        "learning_rate": .001, "lr_schedule": "constant", "min_lr": 0,
        "optimizer_rules": [
            {"pattern": "blocks.*.mlp.up.weight", "lr_group": "up"},
            {"pattern": "blocks.0.mlp.down.weight", "weight_decay": 0},
        ],
        "lr_groups": {"up": {"learning_rate": .004, "lr_schedule": "cosine", "warmup_steps": 2,
                             "decay_steps": 4, "min_lr": .001}},
    }


def _contract(training):
    return resume_contract(NanoGPTConfig(), training, SimpleNamespace(signature={}), 1, "cpu")["training"]


class NamedScheduleTests(unittest.TestCase):
    def test_old_resume_contract_and_single_control(self):
        config = TrainConfig()
        self.assertEqual(optimizer_controls(config), {"optimizer.lr": .0006})
        self.assertAlmostEqual(optimizer_controls(config, 0)["optimizer.lr"], .00006)
        self.assertEqual(_contract(config), {
            "batch_size": 4, "microbatches": 2, "optimizer": "adamw", "muon_unit": "head",
            "learning_rate": .0006, "weight_decay": .1, "beta1": .9, "beta2": .95, "lr_schedule": "cosine",
            "warmup_steps": 10, "decay_steps": 1000, "min_lr": .00006, "grad_clip": 1.,
            "dtype": "float32", "residency": "resident", "activation_policy": "recompute", "attention": "sdpa",
            "compile_blocks": False, "compile_backend": "inductor", "compile_optimizer": False,
            "optimizer_compile_backend": "inductor", "seed": 1337,
        })

    def test_rules_and_independent_schedules_survive_json_and_rank_exchange(self):
        from examples.training.train import parse_args

        settings = _settings()
        settings["optimizer_rules"].append({"pattern": "head.norm.weight", "lr_group": "norm"})
        settings["lr_groups"]["norm"] = {"learning_rate": 0}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps({"training": settings}))
            config = TrainConfig.from_json(path)
            _, _, overridden = parse_args(["--config", str(path), "--learning-rate", ".003"])
            self.assertEqual(overridden, replace(config, learning_rate=.003))
        self.assertEqual(config.optimizer_rules, tuple(OptimizerRule(**r) for r in settings["optimizer_rules"]))
        self.assertEqual(config.lr_groups["norm"], LearningRateSchedule(0))
        self.assertEqual(pickle.loads(pickle.dumps(config)), config)
        self.assertEqual(TrainConfig(**json.loads(json.dumps(asdict(config)))), config)
        self.assertIs(type(_contract(config)["lr_groups"]["norm"]["learning_rate"]), int)
        self.assertNotEqual(_contract(config), _contract(replace(config, optimizer_rules=config.optimizer_rules[::-1])))
        with self.assertRaises(TypeError):
            config.lr_groups["norm"] = LearningRateSchedule(1)
        for step, expected in ((None, .004), (0, .002), (1, .004), (2, .004), (3, .0025), (4, .001)):
            controls = optimizer_controls(config, step)
            self.assertEqual(controls, {"optimizer.lr": .001, "optimizer.up.lr": expected, "optimizer.norm.lr": 0.})
            self.assertTrue(all(type(value) is float for value in controls.values()))

    def test_reject_malformed_rules_and_schedule_bindings(self):
        rule = {"pattern": "head.norm.weight", "lr_group": "norm"}
        with self.assertRaisesRegex(ValueError, "at least one override"):
            TrainConfig(optimizer_rules=[{"pattern": "head.norm.weight"}])
        with self.assertRaisesRegex(ValueError, "ASCII"):
            TrainConfig(optimizer_rules=[dict(rule, lr_group="not.valid")])
        for bad in (None, "head", {}, [1], [{}], [rule, rule],
                    [dict(rule, pattern=" x")], [dict(rule, pattern=False)], [dict(rule, extra=3)],
                    [dict(rule, weight_decay=True)], [dict(rule, weight_decay=-1)], [dict(rule, weight_decay=float("nan"))],
                    [dict(rule, optimizer="sgd")], [dict(rule, muon_unit="row")],
                    [dict(rule, optimizer="adamw", muon_unit="head")]):
            with self.subTest(rules=bad), self.assertRaises((TypeError, ValueError)):
                TrainConfig(optimizer_rules=bad, lr_groups={"norm": {"learning_rate": .01}})
        for bad in (None, [], {}, {"other": {"learning_rate": .01}}, {"norm": .01},
                    {"norm": {}}, {"norm": {"learning_rate": "1"}}, {"norm": {"learning_rate": float("inf")}},
                    {"norm": {"learning_rate": True}}, {"norm": {"learning_rate": 1, "extra": 2}},
                    {"norm": {"learning_rate": 1, "min_lr": 2}}, {"norm": {"learning_rate": 1, "warmup_steps": False}},
                    {"norm": {"learning_rate": 1, "lr_schedule": "cosine", "warmup_steps": 2, "decay_steps": 2}}):
            with self.subTest(groups=bad), self.assertRaises((TypeError, ValueError)):
                TrainConfig(optimizer_rules=[rule], lr_groups=bad)
        with self.assertRaisesRegex(ValueError, "Unused"):
            TrainConfig(lr_groups={"unused": LearningRateSchedule(.001)})


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ScheduleEntryPointTests(unittest.TestCase):
    def test_grpo_accepts_zero_main_rate_only_with_a_positive_group(self):
        from examples.grpo.train import parse_args

        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({"training": _settings()}))
            args = parse_args(["--config", str(config), "--learning-rate", "0"])
            self.assertEqual(optimizer_controls(args.training, 0), {"optimizer.lr": 0., "optimizer.up.lr": .002})
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--learning-rate", "0"])

    def test_training_grpo_and_opd_use_the_same_update_index(self):
        import torch
        from examples.grpo import train as grpo
        from examples.opd import train as opd
        from examples.training import train
        from examples.training.session import make_session
        from tierweave.training import TrainingEngine

        model = NanoGPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=8)
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        expected = [{"optimizer.lr": .001, "optimizer.up.lr": rate} for rate in (.002, .004)]
        with (
            TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]), redirect_stdout(io.StringIO()),
            patch.dict(os.environ, WORLD_SIZE="1", RANK="0", OMP_NUM_THREADS="1"),
            patch.object(TrainingEngine, "train_step", autospec=True, side_effect=TrainingEngine.train_step) as steps,
        ):
            root = Path(directory)
            config, geometry, out = root / "config.json", root / "model.json", root / "run"
            config.write_text(json.dumps({"training": _settings()}))
            geometry.write_text(json.dumps(asdict(model)))
            shared = ["--config", str(config)]
            train.main([*shared, "--model-config", str(geometry), "--out-dir", str(out)])
            self.assertEqual([call.kwargs["controls"] for call in steps.call_args_list], expected)
            saved = json.loads((out / "config.json").read_text())
            up = saved["optimizer_policy"]["assignments"]["blocks.0.mlp.up.weight"]
            self.assertEqual(up["winner"], "blocks.*.mlp.up.weight")
            self.assertEqual(up["optimizer"]["bindings"], {"lr": "optimizer.up.lr"})

            steps.reset_mock()
            opd.run(opd.parse_args([*shared, "--student-model-config", str(geometry), "--teacher-checkpoint", str(out)]))
            self.assertEqual([call.kwargs["controls"] for call in steps.call_args_list], expected)

            steps.reset_mock()
            args = grpo.parse_args([*shared, "--policy-epochs", "2"])
            with make_session(model, args.training) as session:
                placement = SimpleNamespace(trainers=(0,), training=args.training)
                trainer = grpo.Trainer(session, args, placement, 0, None)
                grpo.policy_steps(trainer, torch.tensor([[1, 2]]), torch.tensor([[[3], [4]]]),
                                  torch.zeros(1, 2, 1), torch.tensor([[0., 1.]]))
                self.assertEqual([call.kwargs["controls"] for call in steps.call_args_list], expected)
                batch = (session, torch.tensor([[1, 2, 3]]), torch.zeros(1, 1), torch.ones(1, 1), 1.)
                opd.update_student(*batch, lr=.01)
                self.assertEqual(steps.call_args.kwargs["controls"], {"optimizer.lr": .01})
                with self.assertRaises(ValueError):
                    opd.update_student(*batch, lr=.01, controls=expected[0])
