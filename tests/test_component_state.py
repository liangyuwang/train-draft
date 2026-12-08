"""Component placement and update tests; tensor tests need an existing PyTorch."""
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, TaskContext
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore


class ComponentSpecificationTests(unittest.TestCase):
    def test_component_locations_are_independent_and_default_to_cpu(self):
        default = ParameterSpec("weight")
        self.assertEqual((default.master_weight_residency, default.optimizer_state_residency,
                          default.grad_storage_dtype), ("cpu", "cpu", "float32"))
        for master in ("cpu", "device"):
            for state in ("cpu", "device"):
                spec = ParameterSpec("weight", master_weight_residency=master,
                                     optimizer_state_residency=state, grad_storage_dtype="bfloat16")
                self.assertEqual(spec.master_weight_residency, master)
                self.assertEqual(spec.optimizer_state_residency, state)

    def test_rejects_unsupported_storage_and_component_dependencies(self):
        for settings in ({"master_weight_residency": "remote"},
                         {"optimizer_state_residency": "remote"},
                         {"grad_storage_dtype": "float16"},
                         {"gradient_residency": "cpu", "grad_storage_dtype": "bfloat16"},
                         {"master_weight_residency": "device", "residency": Residency.STREAMED}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ParameterSpec("weight", **settings)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch; no dependencies are installed")
class ComponentStateTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.ctx = TaskContext("component-test", {}, None)
        self.config = OptimizerConfig(kind="adamw", lr=0.03, weight_decay=0.1, beta1=0.8, beta2=0.95)
        self.initial = torch.tensor([[1., -2.], [3., -4.]])

    def store(self, master, state, *, gradient="device", storage="float32", planned=False, device="cpu",
              dtype="float32"):
        spec = ParameterSpec("weight", dtype=dtype, optimizer=self.config,
                             master_weight_residency=master, optimizer_state_residency=state,
                             gradient_residency=gradient, grad_storage_dtype=storage)
        if planned:
            declaration = ParameterLayoutSpec(
                "weight", (2, 2), 0, "replicas", dtype=dtype, owner_rank=0,
                state_names=("first_moment", "second_moment"), gradient_residency=gradient,
                master_weight_residency=master, optimizer_state_residency=state,
                grad_storage_dtype=storage,
            )
            layout = plan_bucket_layout((declaration,), (GroupSpec("replicas", "dense_dp", (0,)),),
                                        rank_stages={0: 0}, rank_hosts={0: 0}, bucket_target_bytes=16)
            store = ParameterStore.from_plan(layout, {"weight": spec}, {"weight": self.initial},
                                             device=device, max_pinned_bytes=65536)
        else:
            store = ParameterStore(device, max_pinned_bytes=65536)
            store.register(spec, self.initial)
        store.configure_slots(1, 1, invocation_keys=(("weight",),), grad_transfer_window=1)
        return store

    def component_update(self, store, coefficient=1.0):
        bucket = store.bucket_order[0]
        packet = store.stage_component_update(bucket, coefficient)
        store.load_component_update(packet, self.ctx)
        store.compute_component_update(packet, self.ctx)
        store.commit_component_device(packet, self.ctx)
        store.copy_component_update(packet, self.ctx)
        store.apply_component_update(packet)
        return packet

    def publish(self, store, version):
        bucket = store.bucket_order[0]
        if store.buckets[bucket].device_publication:
            tensor = store.prepare_device_bucket_publication(bucket, version, self.ctx)
            store.commit_device_bucket_publication(bucket, version, tensor)
        elif store.buckets[bucket].gradient_residency == "cpu":
            store.prepare_cpu_publication(bucket, version)
            staged = store.stage_cpu_publication(bucket, version)
            store.load_cpu_publication(staged, self.ctx)
            staged.release()
            store.commit_cpu_publication(bucket, version)
        else:
            staged = store.publication_stage_bucket(bucket, version)
            tensor = store.load_publication_bucket(staged, self.ctx)
            staged.release()
            store.commit_local_bucket_publication(bucket, version, tensor)

    def test_component_combinations_match_adamw_and_retire_slots_across_steps(self):
        torch = self.torch
        for master, state in (("device", "cpu"), ("cpu", "device"), ("device", "device")):
            for gradient in ("device", "cpu"):
                for planned in (False, True):
                    with self.subTest(master=master, state=state, gradient=gradient, planned=planned):
                        store = self.store(master, state, gradient=gradient, planned=planned)
                        reference = torch.nn.Parameter(self.initial.clone())
                        optimizer = torch.optim.AdamW([reference], lr=self.config.lr,
                            weight_decay=self.config.weight_decay, betas=(self.config.beta1, self.config.beta2),
                            eps=self.config.eps)
                        for version in range(2):
                            store.begin_step(version)
                            value = torch.tensor([[0.3, -0.2], [0.1, 0.4]]) + version * 0.1
                            # This unit test isolates update placement from the
                            # separately tested shared-accumulator/DMA protocol.
                            store.gradient("weight").copy_(value)
                            reference.grad = value * 0.75
                            optimizer.step()
                            old_backing = store.entries["weight"].backing.clone()
                            packet = self.component_update(store, 0.75)
                            entry = store.entries["weight"]
                            torch.testing.assert_close(entry.master, reference)
                            torch.testing.assert_close(entry.optimizer_state["first_moment"],
                                                       optimizer.state[reference]["exp_avg"])
                            torch.testing.assert_close(entry.optimizer_state["second_moment"],
                                                       optimizer.state[reference]["exp_avg_sq"])
                            if gradient == "cpu":
                                torch.testing.assert_close(entry.backing, old_backing)
                            self.publish(store, version + 1)
                            if store.buckets[store.bucket_order[0]].device_publication:
                                torch.testing.assert_close(entry.backing, self.initial)
                                self.assertEqual(entry.weight.backing_version, 0)
                            else:
                                torch.testing.assert_close(entry.backing, reference)
                            torch.testing.assert_close(entry.gpu_weight, reference)
                            self.assertTrue(packet.consumed)
                            store.weights.require_drained()
                            self.assertFalse(store._cpu_publication_mirrors)
                        checkpoint = store.state_dict()
                        torch.testing.assert_close(checkpoint["parameters"]["weight"]["backing"], reference)
                        self.assertEqual(entry.weight.backing_version, 2)
                        del entry
                        store.close()

    def test_bfloat16_accumulation_avoids_explicit_full_gradient_cast(self):
        torch = self.torch
        store = self.store("cpu", "device", storage="bfloat16")
        expected = torch.zeros_like(self.initial, dtype=torch.bfloat16)
        store.begin_step(0)
        for value in (torch.full_like(self.initial, 1.0), torch.full_like(self.initial, 0.005),
                      torch.full_like(self.initial, -0.002).to(torch.bfloat16)):
            expected = (expected.float() + value.float()).to(torch.bfloat16)
            with patch.object(torch.Tensor, "float", side_effect=AssertionError("Unexpected full gradient cast")):
                store.accumulate("weight", value)
            torch.testing.assert_close(store.gradient("weight"), expected, rtol=0, atol=0)
        self.assertEqual(store.gradient("weight").dtype, torch.bfloat16)
        self.component_update(store, 0.75)
        self.publish(store, 1)
        store.weights.require_drained()

    def test_cpu_authoritative_state_keeps_fp32_optimizer_packets_with_bfloat16_gradients(self):
        torch = self.torch
        store = self.store("cpu", "cpu", storage="bfloat16")
        store.begin_step(0)
        store.accumulate("weight", torch.tensor([[0.13, 0.27], [-0.31, 0.49]]))
        stored = store.gradient("weight").clone()
        reference = torch.nn.Parameter(self.initial.clone())
        optimizer = torch.optim.AdamW([reference], lr=self.config.lr,
            weight_decay=self.config.weight_decay, betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps)
        reference.grad = stored.float() * 0.31
        optimizer.step()
        bucket = store.bucket_order[0]
        staged = store.stage_optimizer_bucket(bucket)
        self.assertTrue(all(value.dtype == torch.float32 for value in staged.host.tensors.values()))
        loaded = store.load_optimizer_bucket(staged, self.ctx)
        staged.release()
        candidate = store.compute_bucket_update(bucket, loaded, self.ctx, coefficient=0.31)
        host = store.copy_bucket_update_to_cpu(candidate, self.ctx)
        store.release_bucket_update(candidate, loaded)
        store.apply_bucket_update(host)
        self.publish(store, 1)
        torch.testing.assert_close(store.entries["weight"].master, reference)
        torch.testing.assert_close(store.gradient("weight"), stored, rtol=0, atol=0)
        torch.testing.assert_close(store.entries["weight"].optimizer_state["first_moment"],
                                   optimizer.state[reference]["exp_avg"])
        store.weights.require_drained()

    def test_invalid_gradient_contributions_leave_the_accumulator_unchanged(self):
        torch = self.torch
        for storage in ("float32", "bfloat16"):
            with self.subTest(storage=storage):
                store = self.store("cpu", "device", storage=storage)
                store.begin_step(0)
                store.accumulate("weight", torch.ones_like(self.initial))
                before = store.gradient("weight").clone()
                for value in (torch.ones_like(self.initial, dtype=torch.float64),
                              torch.ones(2), torch.ones(2, 2, device="meta"), self.initial.to_sparse()):
                    with self.assertRaisesRegex(ValueError, "shape/device.*float32"):
                        store.accumulate("weight", value)
                    torch.testing.assert_close(store.gradient("weight"), before, rtol=0, atol=0)
                store.accumulate("weight", None)
                torch.testing.assert_close(store.gradient("weight"), before, rtol=0, atol=0)

    def test_candidates_leave_authoritative_state_unchanged_and_readers_block_commit(self):
        torch = self.torch
        store = self.store("device", "device")
        store.begin_step(0)
        store.accumulate("weight", torch.ones_like(self.initial))
        packet = store.stage_component_update(store.bucket_order[0])
        self.assertIsNone(packet.host_input)
        store.load_component_update(packet, self.ctx)
        store.compute_component_update(packet, self.ctx)
        torch.testing.assert_close(store.entries["weight"].master, self.initial)
        for value in store.entries["weight"].optimizer_state.values():
            self.assertEqual(torch.count_nonzero(value).item(), 0)
        staged = store.stage_weights(("weight",), 0)
        lease = store.load_weights(staged, self.ctx)
        staged.release()
        with self.assertRaisesRegex(RuntimeError, "readers"):
            store.commit_component_device(packet, self.ctx)
        store.release_weights(lease)
        store.commit_component_device(packet, self.ctx)
        self.assertIsNone(packet.host_output)
        store.apply_component_update(packet)
        self.publish(store, 1)
        store.weights.require_drained()

    def test_checkpoint_moves_authoritative_state_between_component_placements(self):
        torch = self.torch
        source = self.store("device", "device")
        source.begin_step(0)
        source.accumulate("weight", torch.ones_like(self.initial))
        self.component_update(source)
        self.publish(source, 1)
        self.assertEqual(source.entries["weight"].weight.backing_version, 0)
        checkpoint = source.state_dict()
        self.assertEqual(source.entries["weight"].weight.backing_version, 1)
        saved = checkpoint["parameters"]["weight"]
        torch.testing.assert_close(saved["backing"], source.entries["weight"].gpu_weight)
        for value in (saved["backing"], saved["master"], *saved["optimizer_state"].values()):
            self.assertEqual(value.device.type, "cpu")
        target = self.store("cpu", "device")
        target.load_state_dict(checkpoint)
        torch.testing.assert_close(target.entries["weight"].master, source.entries["weight"].master)
        self.assertEqual(target.entries["weight"].optimizer_step, 1)
        self.assertEqual(target.entries["weight"].version, 1)

    def test_low_precision_device_publication_needs_no_host_staging_between_snapshots(self):
        torch = self.torch
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                store = self.store("device", "device", planned=True, dtype=dtype)
                self.addCleanup(store.close)
                entry = store.entries["weight"]
                original_backing = entry.backing.clone()
                pointer = entry.gpu_weight.data_ptr()
                with patch.object(store.pool, "allocate", side_effect=AssertionError("Unexpected host staging")):
                    for version in range(2):
                        store.begin_step(version)
                        store.accumulate("weight", torch.full_like(self.initial, 0.37 + version))
                        self.component_update(store)
                        self.publish(store, version + 1)
                        expected = entry.master.to(getattr(torch, dtype))
                        torch.testing.assert_close(entry.gpu_weight, expected, rtol=0, atol=0)
                        torch.testing.assert_close(entry.backing, original_backing, rtol=0, atol=0)
                        self.assertEqual(entry.weight.backing_version, 0)
                        self.assertEqual(entry.gpu_weight.data_ptr(), pointer)
                        lease = store.acquire_weights(("weight",), version + 1)
                        torch.testing.assert_close(lease.tensors["weight"], expected, rtol=0, atol=0)
                        store.release_weights(lease)
                saved = store.state_dict()["parameters"]["weight"]
                torch.testing.assert_close(saved["backing"], expected, rtol=0, atol=0)
                self.assertEqual(entry.weight.backing_version, 2)

    def test_device_bucket_commit_validates_every_member_before_advancing_any_version(self):
        declarations = tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas", dtype="float32",
            state_names=("first_moment", "second_moment"), master_weight_residency="device",
            optimizer_state_residency="device") for key in ("a", "b"))
        layout = plan_bucket_layout(declarations, (GroupSpec("replicas", "dense_dp", (0,)),),
                                    rank_stages={0: 0}, rank_hosts={0: 0}, bucket_target_bytes=64)
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=self.config,
            master_weight_residency="device", optimizer_state_residency="device") for key in ("a", "b")}
        store = ParameterStore.from_plan(layout, specs, {key: self.initial for key in specs}, device="cpu")
        self.addCleanup(store.close)
        self.assertEqual(len(store.bucket_order), 1)
        bucket = store.bucket_order[0]
        store.prepare_unchanged_bucket_publication(bucket, 1)
        damaged = store.entries["b"].weight
        target = damaged.gpu_weight
        invalid_targets = (self.torch.empty(4), self.torch.empty_like(target, dtype=self.torch.float16),
                           self.torch.empty_like(target, device="meta"))
        for invalid in invalid_targets:
            with self.subTest(prepare_target=(invalid.shape, invalid.dtype, invalid.device)):
                damaged.gpu_weight = invalid
                with self.assertRaises(ValueError):
                    store.prepare_device_bucket_publication(bucket, 1, self.ctx)
                self.assertTrue(all(entry.weight.pending_version is None for entry in store.entries.values()))
                self.assertTrue(all(entry.version == 0 for entry in store.entries.values()))
                damaged.gpu_weight = target
        tensor = store.prepare_device_bucket_publication(bucket, 1, self.ctx)
        for invalid in invalid_targets:
            with self.subTest(commit_target=(invalid.shape, invalid.dtype, invalid.device)):
                damaged.gpu_weight = invalid
                with self.assertRaises(ValueError):
                    store.commit_device_bucket_publication(bucket, 1, tensor)
                self.assertTrue(all(entry.version == 0 for entry in store.entries.values()))
                damaged.gpu_weight = target
        for field, invalid in (("gpu_version", -1), ("backing_version", 2)):
            with self.subTest(field=field):
                original = getattr(damaged, field)
                setattr(damaged, field, invalid)
                with self.assertRaisesRegex(RuntimeError, "replica versions"):
                    store.commit_device_bucket_publication(bucket, 1, tensor)
                self.assertTrue(all(entry.version == 0 for entry in store.entries.values()))
                setattr(damaged, field, original)
        store.commit_device_bucket_publication(bucket, 1, tensor)

    def test_device_components_remain_owner_only(self):
        store = ParameterStore("cpu", rank=1)
        spec = ParameterSpec("weight", owner_rank=0, master_weight_residency="device",
                             optimizer_state_residency="device", grad_storage_dtype="bfloat16")
        entry = store.register(spec, self.initial)
        self.assertIsNone(entry.master)
        self.assertFalse(entry.optimizer_state)
        self.assertEqual(entry.gradient.dtype, self.torch.bfloat16)

    def test_cuda_allocations_follow_independent_component_placements(self):
        if not self.torch.cuda.is_available():
            self.skipTest("Requires an existing CUDA device")
        for master, state in (("device", "cpu"), ("cpu", "device"), ("device", "device")):
            for planned in (False, True):
                with self.subTest(master=master, state=state, planned=planned):
                    store = self.store(master, state, device="cuda", planned=planned)
                    entry = store.entries["weight"]
                    self.assertEqual(entry.master.device.type, "cuda" if master == "device" else "cpu")
                    for value in entry.optimizer_state.values():
                        self.assertEqual(value.device.type, "cuda" if state == "device" else "cpu")

    def test_cuda_component_update_matches_cpu_reference_after_transfer_completion(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("Requires an existing CUDA device")
        value = torch.tensor([[0.3, -0.2], [0.1, 0.4]])
        reference = torch.nn.Parameter(self.initial.clone())
        optimizer = torch.optim.AdamW([reference], lr=self.config.lr,
            weight_decay=self.config.weight_decay, betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps)
        reference.grad = value * 0.75
        optimizer.step()
        for master, state in (("device", "cpu"), ("cpu", "device"), ("device", "device")):
            with self.subTest(master=master, state=state):
                store = self.store(master, state, device="cuda")
                store.begin_step(0)
                store.accumulate("weight", value.to(store.device))
                bucket = store.bucket_order[0]
                packet = store.stage_component_update(bucket, 0.75)
                store.load_component_update(packet, self.ctx)
                store.compute_component_update(packet, self.ctx)
                store.commit_component_device(packet, self.ctx)
                store.copy_component_update(packet, self.ctx)
                # Direct store calls have no executor events. Wait explicitly
                # at this test's CPU consumer and staging-retirement boundary.
                torch.cuda.synchronize(store.device)
                store.apply_component_update(packet)
                if store.buckets[bucket].device_publication:
                    payload = store.prepare_device_bucket_publication(bucket, 1, self.ctx)
                    torch.cuda.synchronize(store.device)
                    store.commit_device_bucket_publication(bucket, 1, payload)
                else:
                    staged = store.publication_stage_bucket(bucket, 1)
                    payload = store.load_publication_bucket(staged, self.ctx)
                    torch.cuda.synchronize(store.device)
                    staged.release()
                    store.commit_local_bucket_publication(bucket, 1, payload)
                torch.testing.assert_close(store.entries["weight"].master.cpu(), reference)
                torch.testing.assert_close(store.entries["weight"].gpu_weight.cpu(), reference)
                checkpoint = store.state_dict()
                self.assertEqual(checkpoint["parameters"]["weight"]["master"].device.type, "cpu")
                store.weights.require_drained()

    def test_cuda_bfloat16_accumulation_rounds_each_native_add_without_a_full_cast(self):
        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("Requires an existing CUDA device")
        store = self.store("device", "device", storage="bfloat16", device="cuda")
        store.begin_step(0)
        expected = torch.zeros_like(self.initial, dtype=torch.bfloat16)
        for scalar, dtype in ((1.0, torch.float32), (0.005, torch.bfloat16), (-0.002, torch.float16)):
            value = torch.full_like(self.initial, scalar, dtype=dtype)
            expected = (expected.float() + value.float()).to(torch.bfloat16)
            device_value = value.to(store.device)
            with patch.object(torch.Tensor, "float", side_effect=AssertionError("Unexpected full gradient cast")):
                store.accumulate("weight", device_value)
            torch.testing.assert_close(store.gradient("weight").cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
