"""Registered algorithms drive precision, preview and cache identity."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.training.optimizers.contracts import OptimizerPhaseSpec, OptimizerStateSpec
from tierweave.training import EngineConfig, TrainingEngine, compile_training_preview
from tierweave.training.optimizers import Optimizer, OptimizerConfig, register_optimizer
from tierweave.training.policy.precision import resolve_parameter_precision
from tierweave.training.state.store import ParameterSpec, ParameterStore

from test_block_precision_preview import cpu_gradient_description
from test_training_plan_cache import metadata_engine
from test_vpp_engine import description as vpp_description


class _MomentumOnly(Optimizer):
    kind = "test.precision_momentum"
    recipe = "tests.momentum_only.v1"

    def state_specs(self, shape, config):
        return (OptimizerStateSpec("momentum", shape),)

    def phases(self, config):
        return (OptimizerPhaseSpec("momentum_update", "elementwise",
            supported_devices=("cpu",), reads_state=True, writes_state=True),)

    def execute_phase(self, name, value, state, config, step):
        momentum = state["momentum"] * config.momentum + value * (1 - config.momentum)
        return momentum, {"momentum": momentum}


register_optimizer(_MomentumOnly())


class OptimizerPrecisionTests(unittest.TestCase):
    def test_custom_momentum_state_does_not_imply_a_device_transform(self):
        description = cpu_gradient_description(kind=_MomentumOnly.kind)
        payload = compile_training_preview(description).to_dict()
        self.assertFalse(payload["metadata"]["runtime_verified"])
        parameter = payload["metadata"]["invocations"][0]["calls"][0]["precision"]["parameters"][0]
        self.assertEqual(parameter["optimizer_kind"], _MomentumOnly.kind)
        self.assertEqual(parameter["optimizer_recipe"], _MomentumOnly.recipe)
        self.assertEqual(parameter["optimizer_phases"][0]["kind"], "elementwise")
        self.assertIsNone(parameter["optimizer_cpu_offload_boundary"])
        self.assertIsNone(parameter["muon_orthogonal_dtype"])
        self.assertEqual(parameter["optimizer_execution"]["phases"][0]["device"], "cpu")
        self.assertNotIn("muon_orthogonalization", parameter["roles"])
        for resource in payload["metadata"]["resources"]:
            for slots in resource["transfer_slots"].values():
                self.assertNotIn("optimizer_transform_in", slots)
                self.assertNotIn("optimizer_transform_out", slots)
        for rank in payload["ranks"]:
            self.assertFalse(any("/transform_" in task["id"] for task in rank["tasks"]))

    def test_preview_rejects_unsupported_actual_execution_device(self):
        model = cpu_gradient_description(kind=_MomentumOnly.kind)
        parameter = replace(model.parameters[0], gradient_residency="device")
        with self.assertRaisesRegex(ValueError, "does not support.*cuda"):
            compile_training_preview(replace(model, parameters=(parameter,)))

    def test_store_and_preview_admit_cpu_only_phases_after_device_gradients_reduce_on_cpu(self):
        model = cpu_gradient_description(kind=_MomentumOnly.kind)
        parameter = replace(model.parameters[0], gradient_residency="device", gradient_reduction_device="cpu")
        preview = compile_training_preview(replace(model, parameters=(parameter,))).to_dict()
        precision = preview["metadata"]["invocations"][0]["calls"][0]["precision"]["parameters"][0]
        self.assertEqual(precision["optimizer_execution"]["phases"][0]["device"], "cpu")

        # Exercise the store's preallocation check with the same execution-device metadata.
        store = SimpleNamespace(device=SimpleNamespace(type=model.device_type))
        spec = ParameterSpec(parameter.placement.key, optimizer=parameter.optimizer,
                             gradient_residency="device", gradient_reduction_device="cpu")
        ParameterStore._optimizer_plan(store, spec, parameter.placement.shape)
        with self.assertRaisesRegex(ValueError, "does not support.*cuda"):
            ParameterStore._optimizer_plan(store, replace(spec, gradient_reduction_device=None),
                                           parameter.placement.shape)

    def test_custom_algorithm_composes_with_vpp_replica_groups_and_module_communication(self):
        model = vpp_description(cpu_grad=True, communicating=True, retain=True)
        parameters = tuple(replace(parameter, optimizer=replace(parameter.optimizer, kind=_MomentumOnly.kind))
                           if parameter.gradient_residency == "cpu" else parameter
                           for parameter in model.parameters)
        payload = compile_training_preview(replace(model, parameters=parameters)).to_dict()
        self.assertEqual(payload["validation"]["joint_graphs"], "passed")
        self.assertEqual(len(payload["ranks"]), 4)
        for rank in payload["ranks"]:
            self.assertFalse(any("/transform_" in task["id"] for task in rank["tasks"]))

    def test_custom_plan_identity_and_lr_have_different_cache_effects(self):
        config = OptimizerConfig(kind=_MomentumOnly.kind)
        first = resolve_parameter_precision(ParameterSpec("weight", optimizer=config))
        second = resolve_parameter_precision(ParameterSpec("weight", optimizer=replace(config, lr=.001)))
        self.assertEqual(first.signature, second.signature)
        self.assertNotEqual(first.signature, replace(first, optimizer_recipe="tests.momentum_only.v2").signature)
        self.assertNotEqual(first.signature, replace(first,
            optimizer_phases=(replace(first.optimizer_phases[0], name="other_phase"),)).signature)
        _, store, calls = metadata_engine()
        entry = store.entries["weight"]
        entry.spec = replace(entry.spec, optimizer=config, gradient_residency="cpu")
        engine = TrainingEngine(store, calls, None, config=EngineConfig())
        signature = engine._current_storage_signature()
        entry.spec = replace(entry.spec, optimizer=replace(config, lr=.001))
        self.assertEqual(engine._current_storage_signature(), signature)

    def test_engine_checks_owner_execution_support_during_setup(self):
        _, store, calls = metadata_engine()
        store.device.type = "cuda"
        entry = store.entries["weight"]
        entry.spec = replace(entry.spec, optimizer=OptimizerConfig(kind=_MomentumOnly.kind),
                             gradient_residency="cpu")
        TrainingEngine(store, calls, None)
        entry.spec = replace(entry.spec, gradient_residency="device")
        with self.assertRaisesRegex(ValueError, "does not support.*cuda"):
            TrainingEngine(store, calls, None)


if __name__ == "__main__":
    unittest.main()
