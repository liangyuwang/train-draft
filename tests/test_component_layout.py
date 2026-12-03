"""Placement-aware persistent arenas and reduced-precision gradient metadata."""
from dataclasses import replace
import itertools
import unittest

from tierweave.training.state.layout import BucketLayout, ParameterLayoutSpec, PersistentBufferSpec
from tierweave.core import GroupSpec, MemoryDomain, ParameterRegion, ResourceTopology
from tierweave.training.planning.profiles import InfeasiblePlacementError
from tierweave.training.planning.buckets import plan_bucket_layout


def parameter(key="weight", **kwargs):
    return ParameterLayoutSpec(key, (2, 2), 0, "replicas", owner_rank=0, **kwargs)


def plan(parameters, *, target=1024, topology=None, limits=None):
    return plan_bucket_layout(parameters, (GroupSpec("replicas", "custom", (0, 1)),),
                              rank_stages={0: 0, 1: 0}, bucket_target_bytes=target,
                              topology=topology, state_memory_limits=limits)


class ComponentLayoutTests(unittest.TestCase):
    def test_component_placements_and_gradient_dtype_reach_owner_arenas(self):
        for master, state, gradient_dtype in itertools.product(
            ("cpu", "device"), ("cpu", "device"), ("float32", "bfloat16")
        ):
            with self.subTest(master=master, state=state, gradient_dtype=gradient_dtype):
                spec = parameter(master_weight_residency=master,
                                 optimizer_state_residency=state,
                                 grad_storage_dtype=gradient_dtype)
                result = plan((spec,))
                bucket = result.buckets[0]
                self.assertEqual((bucket.master_weight_residency, bucket.optimizer_state_residency,
                                  bucket.grad_storage_dtype), (master, state, gradient_dtype))
                master_buffer, _ = result.region("weight", "master")
                state_buffer, _ = result.region("weight", "state", "momentum")
                gradient_buffer, _ = result.region("weight", "gradient")
                self.assertEqual((master_buffer.location, state_buffer.location), (master, state))
                self.assertEqual((master_buffer.ranks, state_buffer.ranks), ((0,), (0,)))
                self.assertEqual((master_buffer.dtype, state_buffer.dtype), ("float32", "float32"))
                gradient_bytes = 8 if gradient_dtype == "bfloat16" else 16
                self.assertEqual((gradient_buffer.dtype, gradient_buffer.nbytes),
                                 (gradient_dtype, gradient_bytes))
                owner_device = 16 * (int(master == "device") + int(state == "device"))
                self.assertEqual(spec.owner_device_state_bytes, owner_device)
                self.assertEqual(spec.owner_cpu_state_bytes, 32 - owner_device)
                self.assertEqual(result.state_bytes_by_rank, {0: 32, 1: 0})
                self.assertEqual(result.cpu_bytes_by_location, {0: 40 - owner_device, 1: 8})
                self.assertEqual(result.device_bytes_by_rank,
                                 {0: 8 + gradient_bytes + owner_device, 1: 8 + gradient_bytes})

    def test_bf16_bucket_target_uses_actual_gradient_bytes(self):
        fp32 = plan((parameter("a"), parameter("b")), target=16)
        bf16 = plan((parameter("a", grad_storage_dtype="bfloat16"),
                     parameter("b", grad_storage_dtype="bfloat16")), target=16)
        self.assertEqual(len(fp32.buckets), 2)
        self.assertEqual(len(bf16.buckets), 1)
        self.assertEqual(bf16.buckets[0].keys, ("a", "b"))
        gradient, first = bf16.region("a", "gradient")
        same_gradient, second = bf16.region("b", "gradient")
        self.assertIs(gradient, same_gradient)
        self.assertEqual((gradient.nbytes, first.offset_elements, second.offset_elements), (16, 0, 4))

    def test_mixed_component_placements_have_distinct_buckets_and_arenas(self):
        specs = (parameter("cpu"), parameter("master", master_weight_residency="device"),
                 parameter("state", optimizer_state_residency="device"),
                 parameter("bf16", grad_storage_dtype="bfloat16"))
        result = plan(specs)
        self.assertEqual(len(result.buckets), len(specs))
        for spec in specs:
            self.assertEqual(result.region(spec.key, "master")[0].location, spec.master_weight_residency)
            self.assertEqual(result.region(spec.key, "state", "momentum")[0].location,
                             spec.optimizer_state_residency)
            self.assertEqual(result.region(spec.key, "gradient")[0].dtype, spec.grad_storage_dtype)
        self.assertNotEqual(result.region("cpu", "master")[0].id,
                            result.region("master", "master")[0].id)
        self.assertNotEqual(result.region("cpu", "state", "momentum")[0].id,
                            result.region("state", "state", "momentum")[0].id)
        self.assertFalse(any(buffer.kind in {"master", "state"} for buffer in result.buffers_for_rank(1)))

    def test_cpu_domain_capacity_excludes_device_master_and_state(self):
        topology = ResourceTopology({0: 0, 1: 0}, (MemoryDomain("host", (0, 1), capacity_bytes=16),))
        device = parameter(master_weight_residency="device", optimizer_state_residency="device")
        result = plan((device,), topology=topology)
        self.assertEqual(result.cpu_bytes_by_domain, {"host": 16})
        with self.assertRaises(InfeasiblePlacementError):
            plan((replace(device, master_weight_residency="cpu"),), topology=topology)
        with self.assertRaises(InfeasiblePlacementError):
            plan((device,), topology=topology, limits={0: 31, 1: 0})

    def test_shared_cpu_gradient_admits_device_owner_components(self):
        topology = ResourceTopology({0: 0, 1: 0}, (MemoryDomain("host", (0, 1), capacity_bytes=24),))
        spec = parameter(gradient_residency="cpu", master_weight_residency="device",
                         optimizer_state_residency="device")
        result = plan((spec,), topology=topology)
        self.assertEqual(result.cpu_bytes_by_domain, {"host": 24})
        self.assertEqual(result.device_bytes_by_rank, {0: 40, 1: 8})
        self.assertEqual(result.region("weight", "gradient")[0].cpu_locations, (0, 0))
        self.assertEqual(result.hierarchies[0].representatives, (0,))

    def test_component_metadata_changes_signature_and_serializes(self):
        original = plan((parameter(),))
        for field, value in (("master_weight_residency", "device"),
                             ("optimizer_state_residency", "device"),
                             ("grad_storage_dtype", "bfloat16")):
            with self.subTest(field=field):
                result = plan((parameter(**{field: value}),))
                self.assertNotEqual(original.signature, result.signature)
                document = result.to_dict()
                self.assertEqual(document["schema_version"], 5)
                self.assertEqual(document["parameters"][0][field], value)
                self.assertEqual(document["buckets"][0][field], value)
                self.assertEqual(document["device_bytes_by_rank"],
                                 {str(rank): size for rank, size in result.device_bytes_by_rank.items()})

    def test_invalid_component_combinations_fail_before_planning(self):
        invalid = ({"master_weight_residency": "host"}, {"optimizer_state_residency": "host"},
                   {"grad_storage_dtype": "float16"},
                   {"gradient_residency": "cpu", "grad_storage_dtype": "bfloat16"},
                   {"residency": "streamed", "master_weight_residency": "device"})
        bucket = plan((parameter(),)).buckets[0]
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    parameter(**values)
                with self.assertRaises(ValueError):
                    replace(bucket, **values)

    def test_buffer_storage_constraints_and_plan_alignment_are_enforced(self):
        region = ParameterRegion("weight", 0, 4, (2, 2))
        for kind, dtype, location in (("gradient", "bfloat16", "cpu"),
                                      ("gradient", "float16", "device"),
                                      ("master", "bfloat16", "device"),
                                      ("state", "bfloat16", "cpu")):
            with self.subTest(kind=kind, dtype=dtype, location=location), self.assertRaises(ValueError):
                PersistentBufferSpec("invalid", kind, dtype, 4, (0,), (region,),
                                     "momentum" if kind == "state" else None, location)
        result = plan((parameter(master_weight_residency="device"),))
        with self.assertRaisesRegex(ValueError, "parameter's placement"):
            replace(result, buckets=(replace(result.buckets[0], master_weight_residency="cpu"),))
        master, _ = result.region("weight", "master")
        with self.assertRaisesRegex(ValueError, "Buffer dtype, location or ranks"):
            replace(result, buffers=tuple(replace(buffer, location="cpu") if buffer.id == master.id else buffer
                                          for buffer in result.buffers))


if __name__ == "__main__":
    unittest.main()
