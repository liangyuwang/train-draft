"""Runtime optimizer controls preserve admitted state and phase contracts."""
from dataclasses import asdict, dataclass, replace
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.step_context import StepContext, bind_step_context
from tierweave.training.optimizers import (
    MuonOptimizer, OptimizerConfig, OptimizerRuntimeAdmission, RuntimeOptimizerConfig,
    get_optimizer, register_optimizer, resolve_optimizer_config,
)
from tierweave.training.optimizers.contracts import OptimizerStateSpec


class _ChangingPlan(MuonOptimizer):
    kind = "test.runtime.changing_plan"
    recipe = "test.runtime.changing_plan.v1"

    def state_specs(self, shape, config):
        states = super().state_specs(shape, config)
        return states + (OptimizerStateSpec("extra", shape),) if config.ns_steps > 5 else states


register_optimizer(_ChangingPlan())


class _ScalarExtension(MuonOptimizer):
    kind = "test.runtime.scalar_extension"
    recipe = "test.runtime.scalar_extension.v1"
    runtime_fields = MuonOptimizer.runtime_fields | {"gain"}


register_optimizer(_ScalarExtension())


@dataclass(frozen=True)
class _ExtendedConfig(RuntimeOptimizerConfig):
    gain: float = .5

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.gain <= 1:
            raise ValueError("gain must be in [0, 1]")


def _entry(config, shape=(4, 6)):
    return SimpleNamespace(spec=SimpleNamespace(optimizer=config), backing=SimpleNamespace(shape=shape))


class OptimizerRuntimeTests(unittest.TestCase):
    def test_base_configuration_keeps_existing_schema_and_identity(self):
        config = OptimizerConfig()
        self.assertNotIn("bindings", asdict(config))
        self.assertIs(resolve_optimizer_config(config), config)

    def test_bindings_are_immutable_canonical_and_serializable(self):
        source = {"momentum": "opt.momentum", "lr": "opt.lr"}
        config = RuntimeOptimizerConfig(bindings=source)
        source["lr"] = "changed"
        self.assertEqual(config.bindings, (("lr", "opt.lr"), ("momentum", "opt.momentum")))
        self.assertEqual(pickle.loads(pickle.dumps(config)), config)
        self.assertEqual(hash(config), hash(pickle.loads(pickle.dumps(config))))
        self.assertNotEqual(config, replace(config, bindings={"lr": "other.lr"}))

    def test_unsupported_and_structural_bindings_are_rejected(self):
        for name in ("kind", "orthogonal_dtype", "beta1", "missing", "bindings"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                RuntimeOptimizerConfig(bindings={name: "value"})
        with self.assertRaises(ValueError):
            RuntimeOptimizerConfig(bindings=(("lr", "a"), ("lr", "b")))

    def test_muon_controls_resolve_without_mutating_base(self):
        values = {"lr": .03, "weight_decay": .2, "momentum": .8, "nesterov": False,
                  "ns_steps": 2, "eps": 1e-5}
        config = RuntimeOptimizerConfig(bindings={key: key for key in values})
        resolved = resolve_optimizer_config(config, StepContext(1, "train", values))
        for key, value in values.items():
            self.assertEqual(getattr(resolved, key), value)
        self.assertEqual(resolved.bindings, config.bindings)
        self.assertEqual(config.lr, .02)
        self.assertEqual(config.ns_steps, 5)

    def test_adamw_controls_resolve(self):
        values = {"lr": .001, "weight_decay": .1, "beta1": .8, "beta2": .95, "eps": 1e-6}
        config = RuntimeOptimizerConfig(kind="adamw", bindings={key: key for key in values})
        resolved = resolve_optimizer_config(config, StepContext(0, "train", values))
        for key, value in values.items():
            self.assertEqual(getattr(resolved, key), value)

    def test_standalone_context_is_explicit_and_missing_controls_fail(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "opt.lr"})
        with self.assertRaisesRegex(ValueError, "explicit step context"):
            resolve_optimizer_config(config)
        with self.assertRaisesRegex(ValueError, "Missing step control"):
            resolve_optimizer_config(config, StepContext(0, "train"))
        with bind_step_context(StepContext(0, "train", {"opt.lr": .07})):
            self.assertEqual(resolve_optimizer_config(config).lr, .07)

    def test_task_binding_reads_admitted_snapshot(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "opt.lr"})
        effective = replace(config, lr=.12)
        ctx = SimpleNamespace(bindings=SimpleNamespace(optimizer_configs={id(config): effective}))
        with bind_step_context(StepContext(0, "train", {"opt.lr": .99})):
            self.assertIs(resolve_optimizer_config(config, ctx), effective)
            with self.assertRaisesRegex(ValueError, "admitted step snapshot"):
                resolve_optimizer_config(config, SimpleNamespace(bindings=SimpleNamespace()))

    def test_runtime_control_types_are_strict(self):
        for field, value in (("lr", True), ("lr", "0.2"), ("ns_steps", True),
                             ("ns_steps", 2.0), ("nesterov", 1), ("momentum", None)):
            with self.subTest(field=field, value=value):
                config = RuntimeOptimizerConfig(bindings={field: "value"})
                with self.assertRaises(TypeError):
                    resolve_optimizer_config(config, StepContext(0, "train", {"value": value}))
        resolved = resolve_optimizer_config(RuntimeOptimizerConfig(bindings={"lr": "lr"}),
                                            StepContext(0, "train", {"lr": 0}))
        self.assertIs(type(resolved.lr), float)

    def test_runtime_control_ranges_are_validated(self):
        for field, value in (("lr", -.1), ("weight_decay", -1), ("momentum", 1),
                             ("momentum", -.1), ("ns_steps", 0), ("eps", 0)):
            with self.subTest(field=field, value=value):
                config = RuntimeOptimizerConfig(bindings={field: "value"})
                with self.assertRaises(ValueError):
                    resolve_optimizer_config(config, StepContext(0, "train", {"value": value}))

    def test_custom_scalar_and_config_validation_are_preserved(self):
        config = _ExtendedConfig(kind=_ScalarExtension.kind, bindings={"gain": "gain"})
        resolved = resolve_optimizer_config(config, StepContext(0, "train", {"gain": .75}))
        self.assertIsInstance(resolved, _ExtendedConfig)
        self.assertEqual(resolved.gain, .75)
        with self.assertRaisesRegex(ValueError, "gain must be"):
            resolve_optimizer_config(config, StepContext(1, "train", {"gain": 2.0}))

    def test_admission_snapshots_only_runtime_configs(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "lr"})
        snapshot = OptimizerRuntimeAdmission().resolve(
            {"w": _entry(config), "other": _entry(OptimizerConfig())}, None,
            StepContext(0, "train", {"lr": .07}))
        self.assertEqual(set(snapshot), {id(config)})
        self.assertEqual(snapshot[id(config)].lr, .07)
        with self.assertRaises(TypeError):
            snapshot[id(config)] = config

    def test_remote_only_task_and_local_alias_use_task_math_shape(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "lr"})
        alias = replace(config)
        shape = (2, 4, 6)
        task = SimpleNamespace(optimizer=config, math_shape=shape,
                               math_plan=get_optimizer(config).plan(shape, config),
                               shards=(SimpleNamespace(key="local"),))
        plan = SimpleNamespace(tasks=(task,))
        # The physical shard is flat; admission must use complete mathematical
        # units declared by the distributed task for both config identities.
        snapshot = OptimizerRuntimeAdmission().resolve({"local": _entry(alias, (48,))}, plan,
                                                      StepContext(0, "train", {"lr": .04}))
        self.assertEqual(set(snapshot), {id(config), id(alias)})
        remote = OptimizerRuntimeAdmission().resolve({}, plan, StepContext(0, "train", {"lr": .08}))
        self.assertEqual(remote[id(config)].lr, .08)

    def test_warm_admission_does_not_rebuild_plans_or_reflect_bindings(self):
        from tierweave.training.optimizers import runtime
        config = RuntimeOptimizerConfig(bindings={"momentum": "momentum", "lr": "lr"})
        entries = {"w": _entry(config)}
        admission, algorithm = OptimizerRuntimeAdmission(), get_optimizer(config)
        with patch.object(algorithm, "plan", wraps=algorithm.plan) as plan:
            admission.resolve(entries, None, StepContext(0, "train", {"lr": .01, "momentum": .9}))
            cold_calls = plan.call_count
            # Construct the immutable context before disabling sorting.
            context = StepContext(1, "train", {"lr": .03, "momentum": .7})
            with patch.object(runtime, "get_type_hints", side_effect=AssertionError("warm reflection")), \
                 patch("builtins.sorted", side_effect=AssertionError("warm sorting")):
                result = admission.resolve(entries, None, context)
            self.assertEqual(plan.call_count, cold_calls)
        self.assertEqual(result[id(config)].momentum, .7)

    def test_custom_optimizer_cannot_change_structural_plan(self):
        config = RuntimeOptimizerConfig(kind=_ChangingPlan.kind, bindings={"ns_steps": "steps"})
        admission, entries = OptimizerRuntimeAdmission(), {"w": _entry(config)}
        admission.resolve(entries, None, StepContext(0, "train", {"steps": 3}))
        for index in (1, 2):
            with self.assertRaisesRegex(ValueError, "state or phase contract"):
                admission.resolve(entries, None, StepContext(index, "train", {"steps": 6}))

    def test_failed_prepare_cannot_poison_cache(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "lr"})
        task = SimpleNamespace(optimizer=config, math_shape=(4, 6),
                               math_plan=get_optimizer(config).plan((6, 4), config), shards=())
        plan, admission = SimpleNamespace(tasks=(task,)), OptimizerRuntimeAdmission()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "base configuration differs"):
                admission.resolve({}, plan, StepContext(0, "train", {"lr": .02}))

    def test_algorithm_declarations_cannot_change_between_steps(self):
        config = RuntimeOptimizerConfig(bindings={"lr": "lr"})
        admission, entries = OptimizerRuntimeAdmission(), {"w": _entry(config)}
        context = StepContext(0, "train", {"lr": .02})
        admission.resolve(entries, None, context)
        algorithm = get_optimizer(config)
        with patch.object(algorithm, "plan_generation", algorithm.plan_generation + 1):
            with self.assertRaisesRegex(ValueError, "declarations changed"):
                admission.resolve(entries, None, context)


if __name__ == "__main__":
    unittest.main()
