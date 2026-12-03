"""Component transfer capacities reflect the packets actually exchanged."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.training.state.layout import BucketLayout
from tierweave.training.adapters.contracts import Invocation
from tierweave.core import ParameterRegion
from tierweave.runtime import ExecutionResult, Residency
from tierweave.training import EngineConfig, Microbatch, ParameterSpec, TrainingEngine
from tierweave.training.state.buffers import buffer_slot_bytes, buffer_slot_layouts


def packet(identifier="bucket", *, dtype="bfloat16", master="device", state="device",
           gradient="device", gradient_dtype="float32", items=None):
    items = items or (("weight", 6, ("first_moment", "second_moment")),)
    regions, offset = [], 0
    parameters = {}
    for key, numel, names in items:
        regions.append(ParameterRegion(key, offset, numel, (2, numel // 2)))
        parameters[key] = (numel, dtype, "resident", names)
        offset += numel
    bucket = BucketLayout(identifier, tuple(parameters), "replicas", 0, 0, dtype,
                          "resident", offset, tuple(regions), gradient, master, state, gradient_dtype)
    return parameters, bucket


def slots(parameters, buckets, *, rank=0, window=2):
    return buffer_slot_layouts(parameters, buckets, rank, 1, window,
                               invocation_keys=(tuple(parameters),), grad_transfer_window=3)


class ComponentBufferTests(unittest.TestCase):
    def test_component_packets_budget_only_cpu_inputs_and_required_host_outputs(self):
        cases = (
            # Master, state, incoming FP32, host FP32, device FP32, BF16 mirror.
            ("device", "cpu", 12, 12, 18, 6),
            ("cpu", "device", 0, 6, 18, 0),
            ("device", "device", 0, 0, 18, 6),
        )
        for master, state, incoming, host_fp32, device_fp32, mirror in cases:
            with self.subTest(master=master, state=state):
                parameters, bucket = packet(master=master, state=state)
                host, device = slots(parameters, (bucket,))
                expected_host = {"float32": host_fp32, **({"bfloat16": mirror} if mirror else {})}
                expected_device = {"float32": device_fp32, **({"bfloat16": mirror} if mirror else {})}
                self.assertEqual(host["component_in"], ({"float32": incoming}, 2))
                self.assertEqual(device["component_in"], host["component_in"])
                self.assertEqual(host["component_out"], (expected_host, 2))
                self.assertEqual(device["component_out"], (expected_device, 2))
                self.assertEqual(buffer_slot_bytes({"input": host["component_in"]}), incoming * 4 * 2)
                self.assertEqual(buffer_slot_bytes({"output": host["component_out"]}),
                                 (host_fp32 * 4 + mirror * 2) * 2)
                self.assertEqual(buffer_slot_bytes({"output": device["component_out"]}),
                                 (device_fp32 * 4 + mirror * 2) * 2)
                self.assertEqual(host["optimizer_in"], ({"float32": 0}, 2))
                self.assertEqual(host["optimizer_out"], ({"float32": 0}, 2))

    def test_cpu_gradient_is_transferred_once_as_fp32_component_input(self):
        parameters, bucket = packet(gradient="cpu")
        host, device = slots(parameters, (bucket,))
        self.assertEqual(host["component_in"], ({"float32": 6}, 2))
        self.assertEqual(device["component_in"], host["component_in"])
        self.assertEqual(host["gradients"], ({"float32": 6, "bfloat16": 6}, 3))
        self.assertNotIn("gradients", device)
        # The receive window accepts either produced dtype; the optimizer
        # input contains just the accumulated CPU FP32 gradient.
        self.assertEqual(buffer_slot_bytes(host), 204)
        self.assertEqual(buffer_slot_bytes(device), 216)

    def test_replica_reserves_publication_but_no_owner_optimizer_packets(self):
        parameters, bucket = packet(master="device", state="cpu")
        parameters = {key: (*values[:3], ()) for key, values in parameters.items()}
        host, device = slots(parameters, (bucket,), rank=1)
        for layouts in (host, device):
            self.assertNotIn("component_in", layouts)
            self.assertNotIn("component_out", layouts)
            self.assertEqual(layouts["optimizer_in"], ({"float32": 0}, 2))
            self.assertEqual(layouts["optimizer_out"], ({"float32": 0}, 2))
        self.assertEqual(buffer_slot_bytes(host), 48)
        self.assertEqual(buffer_slot_bytes(device), 24)

    def test_heterogeneous_state_schemas_use_actual_per_parameter_packet_shapes(self):
        parameters, bucket = packet(state="cpu", items=(
            ("muon", 4, ("momentum",)), ("adam", 6, ("first_moment", "second_moment")),
        ))
        host, device = slots(parameters, (bucket,))
        # 4 momentum + 2 * 6 Adam elements, not 3 * 10 union-schema padding.
        self.assertEqual(host["component_in"], ({"float32": 16}, 2))
        self.assertEqual(host["component_out"], ({"float32": 16, "bfloat16": 10}, 2))
        self.assertEqual(device["component_out"], ({"float32": 26, "bfloat16": 10}, 2))
        self.assertEqual(buffer_slot_bytes({"input": host["component_in"]}), 128)

    def test_float32_backing_mirror_merges_with_state_and_direction_capacity(self):
        parameters, bucket = packet(dtype="float32", state="cpu")
        host, device = slots(parameters, (bucket,))
        self.assertEqual(host["component_in"], ({"float32": 12}, 2))
        self.assertEqual(host["component_out"], ({"float32": 18}, 2))
        self.assertEqual(device["component_out"], ({"float32": 24}, 2))
        self.assertEqual(buffer_slot_bytes({"output": host["component_out"]}), 144)
        self.assertEqual(buffer_slot_bytes({"output": device["component_out"]}), 192)

    def test_mixed_buckets_reserve_independent_dtype_maxima_per_reusable_slot(self):
        first_parameters, first = packet("bf16", state="cpu")
        second_parameters, second = packet("fp32", dtype="float32", state="cpu",
                                           items=(("other", 8, ("momentum",)),))
        host, device = slots({**first_parameters, **second_parameters}, (first, second))
        self.assertEqual(host["component_in"], ({"float32": 12}, 2))
        self.assertEqual(host["component_out"], ({"float32": 16, "bfloat16": 6}, 2))
        self.assertEqual(device["component_out"], ({"float32": 24, "bfloat16": 6}, 2))

    def test_bf16_device_gradient_adds_no_full_fp32_gradient_transfer_buffer(self):
        parameters, bucket = packet(gradient_dtype="bfloat16")
        host, device = slots(parameters, (bucket,))
        self.assertEqual((host, device), slots(parameters, (replace(bucket, grad_storage_dtype="float32"),)))
        for layouts in (host, device):
            self.assertNotIn("gradients", layouts)
            self.assertEqual(layouts["component_in"], ({"float32": 0}, 2))
        # FP32 output is exactly Adam's two candidate states plus direction;
        # there is no fourth full-size field for a gradient accumulator.
        self.assertEqual(device["component_out"], ({"float32": 18, "bfloat16": 6}, 2))
        self.assertEqual(buffer_slot_bytes(host), 72)
        self.assertEqual(buffer_slot_bytes(device), 192)


def metadata_engine():
    def tensor(dtype="float32"):
        return SimpleNamespace(shape=(2, 2), dtype=dtype, device=SimpleNamespace(type="cpu", index=None),
                               numel=lambda: 4, element_size=lambda: 4)

    call = Invocation("block", SimpleNamespace(parameter_keys=("weight",), activation_policy="recompute"))
    store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"),
        pool=SimpleNamespace(capacity_bytes=1 << 20), begin_step=Mock(), entries={"weight": SimpleNamespace(
            spec=ParameterSpec("weight", residency=Residency.RESIDENT, dtype="float32"),
            backing=tensor(), gradient=tensor(), optimizer_state={"momentum": tensor()}, version=0)})
    executor = SimpleNamespace(backend=SimpleNamespace(), capacities={}, max_in_flight=64,
                               run=Mock(side_effect=lambda graph, outputs: ExecutionResult({outputs[0]: 0.0}, (), 0.0)))
    return TrainingEngine(store, (call,), executor, config=EngineConfig()), store, Microbatch(tensor())


class ComponentStorageCacheTests(unittest.TestCase):
    def test_cached_steps_reject_changed_component_placement_or_gradient_dtype(self):
        for field, value in (("master_weight_residency", "device"),
                             ("optimizer_state_residency", "device"),
                             ("grad_storage_dtype", "bfloat16")):
            with self.subTest(field=field):
                engine, store, batch = metadata_engine()
                with patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step:
                    engine.train_step((batch,), lambda *_: None)
                    store.entries["weight"].spec = replace(store.entries["weight"].spec, **{field: value})
                    with self.assertRaisesRegex(ValueError, "Parameter placement or optimizer state schema changed"):
                        engine.train_step((batch,), lambda *_: None)
                    self.assertEqual(compile_step.call_count, 1)
                self.assertEqual(engine.executor.run.call_count, 1)

    def test_phase_registration_rejects_changed_storage_metadata(self):
        for field, value in (("master_weight_residency", "device"),
                             ("optimizer_state_residency", "device"),
                             ("grad_storage_dtype", "bfloat16")):
            with self.subTest(field=field):
                engine, store, _ = metadata_engine()
                store.entries["weight"].spec = replace(store.entries["weight"].spec, **{field: value})
                with self.assertRaisesRegex(ValueError, "rebuild before registering phases"):
                    engine.register_phase("changed")


if __name__ == "__main__":
    unittest.main()
