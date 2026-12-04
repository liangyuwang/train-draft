"""Runtime optimizer admission rejects invalid controls before graph execution."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.runtime import Executor, TorchBackend
from tierweave.training import (
    Microbatch, ParameterSpec, ParameterStore, StepBehavior, StepField, TrainingEngine,
)
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.adapters.functional import FunctionalBlock
from tierweave.training.optimizers import RuntimeOptimizerConfig, get_optimizer


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class RuntimeOptimizerEngineTests(unittest.TestCase):
    def fields(self):
        return {
            "optim.lr": StepField("float", .02),
            "optim.momentum": StepField("float", .8),
            "optim.ns_steps": StepField("int", 2),
            "optim.nesterov": StepField("bool", True),
        }

    def make_engine(self, *, fields=None, configs=None):
        import torch

        calls = []

        class Objective(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7)
                self.second = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3) / -9)

            def forward(self, coefficients):
                calls.append("forward")
                return (self.first * coefficients[0]).sum() + (self.second * coefficients[1]).sum()

        if configs is None:
            config = RuntimeOptimizerConfig(orthogonal_dtype="float32", ns_steps=2, bindings={
                "lr": "optim.lr", "momentum": "optim.momentum",
                "ns_steps": "optim.ns_steps", "nesterov": "optim.nesterov",
            })
            configs = dict.fromkeys(("first", "second"), config)
        module = Objective()
        store = ParameterStore("cpu", max_pinned_bytes=1 << 16)
        self.addCleanup(store.close)
        for name, parameter in module.named_parameters():
            store.register(ParameterSpec(name, dtype="float32", optimizer=configs[name]), parameter.detach().clone())
        block = FunctionalBlock(module, {name: name for name in configs}, activation_policy="retain")
        backend = TorchBackend("cpu", cpu_workers=2)
        self.addCleanup(backend.close)
        engine = TrainingEngine(store, (Invocation("objective", block),), Executor(backend),
            behavior=StepBehavior(runtime=self.fields() if fields is None else fields))
        return engine, calls

    def batch(self, step=0):
        import torch

        return Microbatch(torch.linspace(-.4, .7, 12).reshape(2, 2, 3) + step * .13, None)

    @staticmethod
    def loss(output, _target):
        return output

    def snapshot(self, engine):
        return {key: {
            "master": entry.master.clone(), "backing": entry.backing.clone(),
            "gradient": entry.gradient.clone(),
            "states": {name: value.clone() for name, value in entry.optimizer_state.items()},
            "versions": (entry.version, entry.master_version, entry.optimizer_step),
        } for key, entry in engine.store.entries.items()}

    def assert_unchanged(self, engine, before):
        import torch

        for key, saved in before.items():
            entry = engine.store.entries[key]
            for name in ("master", "backing", "gradient"):
                torch.testing.assert_close(getattr(entry, name), saved[name], rtol=0, atol=0)
            for name, value in saved["states"].items():
                torch.testing.assert_close(entry.optimizer_state[name], value, rtol=0, atol=0)
            self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), saved["versions"])

    def test_invalid_controls_are_rejected_before_execution_on_cold_and_warm_cache(self):
        cases = (
            ({"optim.lr": -.01}, ValueError),
            ({"optim.momentum": 1.0}, ValueError),
            ({"optim.momentum": -.1}, ValueError),
            ({"optim.ns_steps": 0}, ValueError),
            ({"optim.lr": True}, TypeError),
            ({"optim.ns_steps": 1.5}, TypeError),
            ({"optim.nesterov": 1}, TypeError),
        )
        for method in ("train_step", "compile_step"):
            for warm in (False, True):
                for controls, error in cases:
                    with self.subTest(method=method, warm=warm, controls=controls):
                        engine, calls = self.make_engine()
                        if warm:
                            engine.train_step((self.batch(),), self.loss)
                        for entry in engine.store.entries.values():
                            entry.gradient.fill_(.123)
                        before, call_count = self.snapshot(engine), len(calls)
                        cached = tuple(engine._plan_cache.values())
                        with patch.object(engine.executor, "run", side_effect=AssertionError("Executed invalid step")), \
                                self.assertRaises(error):
                            getattr(engine, method)((self.batch(),), self.loss, controls=controls)
                        self.assert_unchanged(engine, before)
                        self.assertEqual(len(calls), call_count)
                        self.assertEqual(engine.version, int(warm))
                        self.assertEqual(tuple(engine._plan_cache.values()), cached)

    def test_missing_or_mistyped_binding_is_rejected_before_callbacks_or_writes(self):
        cases = (
            ("optim.momentum", None, ValueError),
            ("optim.lr", StepField("bool", False), TypeError),
            ("optim.momentum", StepField("str", "high"), TypeError),
            ("optim.ns_steps", StepField("float", 2.), TypeError),
            ("optim.nesterov", StepField("int", 1), TypeError),
        )
        for method in ("train_step", "compile_step"):
            for control, field, error in cases:
                with self.subTest(method=method, control=control):
                    fields = self.fields()
                    if field is None:
                        del fields[control]
                    else:
                        fields[control] = field
                    engine, calls = self.make_engine(fields=fields)
                    before = self.snapshot(engine)
                    with self.assertRaises(error):
                        getattr(engine, method)((self.batch(),), self.loss)
                    self.assert_unchanged(engine, before)
                    self.assertFalse(calls)
                    self.assertFalse(engine._plan_cache)

    def test_parameter_controls_change_updates_while_the_template_is_reused(self):
        import torch

        configs = {key: RuntimeOptimizerConfig(orthogonal_dtype="float32", weight_decay=.1,
            bindings={"lr": f"{key}.lr", "momentum": f"{key}.momentum", "ns_steps": "optim.ns_steps"})
            for key in ("first", "second")}
        fields = {f"{key}.{name}": StepField("float", value)
                  for key in configs for name, value in (("lr", .02), ("momentum", .8))}
        fields["optim.ns_steps"] = StepField("int", 2)
        engine, _ = self.make_engine(fields=fields, configs=configs)
        masters = {key: entry.master.clone() for key, entry in engine.store.entries.items()}
        states = {key: get_optimizer(config).initial_state(masters[key], config) for key, config in configs.items()}
        schedule = ((.09, .003, .4, .8, 1), (.02, .05, .7, .2, 3), (0., .01, .1, .6, 2))
        template = None
        for step, (first_lr, second_lr, first_momentum, second_momentum, ns_steps) in enumerate(schedule):
            controls = {"first.lr": first_lr, "second.lr": second_lr,
                        "first.momentum": first_momentum, "second.momentum": second_momentum,
                        "optim.ns_steps": ns_steps}
            batch = self.batch(step)
            for index, (key, base) in enumerate(configs.items()):
                effective = replace(base, lr=controls[f"{key}.lr"], momentum=controls[f"{key}.momentum"],
                                    ns_steps=ns_steps)
                algorithm = get_optimizer(base)
                direction, states[key] = algorithm.update_direction(batch.input[index], states[key], effective, step + 1)
                algorithm.apply_master_(masters[key], direction, effective)
            engine.train_step((batch,), self.loss, controls=controls)
            self.assertEqual(len(engine._plan_cache), 1)
            current = next(iter(engine._plan_cache.values())).template
            if template is None:
                template = current
            self.assertIs(current, template)
            self.assertIsNone(current.graph.execution_bindings)
            for key, expected in masters.items():
                entry = engine.store.entries[key]
                torch.testing.assert_close(entry.master, expected)
                torch.testing.assert_close(entry.optimizer_state["momentum"], states[key]["momentum"])
                self.assertIs(entry.spec.optimizer, configs[key])

    def test_compiled_graph_executes_with_its_snapshot_after_source_controls_change(self):
        import torch

        compiled_engine, calls = self.make_engine()
        training_engine, _ = self.make_engine()
        controls = {"optim.lr": .007, "optim.momentum": .4, "optim.ns_steps": 3, "optim.nesterov": False}
        original = dict(controls)
        batches = (self.batch(),)
        plan = compiled_engine.compile_step(batches, self.loss, controls=controls)
        self.assertFalse(calls)
        self.assertFalse(compiled_engine._plan_cache)
        controls.update({"optim.lr": -1., "optim.momentum": 2., "optim.ns_steps": 0})
        execution = compiled_engine.executor.run(plan.graph, outputs=(plan.result_id,))
        expected = training_engine.train_step(batches, self.loss, controls=original)
        self.assertAlmostEqual(execution.outputs[plan.result_id], expected.local_loss, places=7)
        for key, entry in compiled_engine.store.entries.items():
            reference = training_engine.store.entries[key]
            torch.testing.assert_close(entry.master, reference.master)
            torch.testing.assert_close(entry.optimizer_state["momentum"], reference.optimizer_state["momentum"])
            self.assertEqual((entry.version, entry.optimizer_step), (1, 1))
        snapshots = plan.graph.execution_bindings.optimizer_configs
        self.assertTrue(snapshots)
        self.assertTrue(all(config.lr == original["optim.lr"] for config in snapshots.values()))


if __name__ == "__main__":
    unittest.main()
