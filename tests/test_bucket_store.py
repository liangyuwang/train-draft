"""Packed-store numerical definitions for an existing torch environment only."""
import importlib.util
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from tierweave.core import GroupSpec, TaskContext
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.optimizer_buckets import cpu_adamw_split
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; no installation attempted")
class BucketStoreTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.ctx = TaskContext("cpu-test", {}, None)

    def test_rebound_storage_matches_uninterrupted_adamw_on_a_warm_plan(self):
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import Microbatch, TrainingEngine
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        key = "0.weight"
        config = OptimizerConfig(kind="adamw", lr=.1, weight_decay=0.)

        def train(rebind):
            store = ParameterStore("cpu", max_pinned_bytes=65536)
            self.addCleanup(store.close)
            entry = store.register(ParameterSpec(key, dtype="float32", optimizer=config), torch.ones(1, 1))
            model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
            with TorchBackend("cpu") as backend:
                engine = TrainingEngine(store, gpt_invocations(model), Executor(backend))
                for value in (1., -1.):
                    if rebind and value < 0:
                        entry.gradient = entry.gradient.clone()
                        entry.backing = entry.backing.clone()
                        entry.gpu_weight = entry.gpu_weight.clone()
                    engine.train_step([Microbatch(torch.tensor([[value]]))], lambda output, target: output.sum())
            self.assertEqual(entry.version, 2)
            self.assertEqual(entry.optimizer_step, 2)
            self.assertEqual(entry.gradient.item(), -1.)
            self.assertEqual(store.bucket_gradient(key).data_ptr(), entry.gradient.data_ptr())
            self.assertEqual(store.bucket_backing(key).data_ptr(), entry.backing.data_ptr())
            torch.testing.assert_close(entry.gpu_weight, entry.master)
            return entry.master, dict(entry.optimizer_state)

        torch.testing.assert_close(train(True), train(False), rtol=0, atol=0)

    def test_registered_bucket_rejects_invalid_storage_before_zeroing(self):
        torch = self.torch
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        config = OptimizerConfig(kind="adamw")
        first, second = (store.register(ParameterSpec(key, dtype="float32", optimizer=config), torch.ones(2, 2))
                         for key in ("first", "second"))
        store.begin_step(0)
        first.gradient.fill_(7.)
        first.gradient = first.gradient.clone()
        original = second.gradient
        for invalid in (original.view(4), original.double(), original.t(), second.backing, first.gradient,
                        first.master, first.optimizer_state["first_moment"]):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                second.gradient = invalid
                with self.assertRaisesRegex(ValueError, "gradient"):
                    store.begin_step(0)
                self.assertEqual(first.gradient.sum().item(), 28.)
                self.assertEqual(second.backing.sum().item(), 4.)
        second.gradient = original
        store.begin_step(0)
        self.assertEqual(store.bucket_gradient("first").data_ptr(), first.gradient.data_ptr())
        self.assertEqual(first.gradient.count_nonzero().item(), 0)

    def test_registered_rebind_respects_readers_and_keeps_warm_views(self):
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        entry = store.register(ParameterSpec("w", dtype="float32", optimizer=OptimizerConfig(kind="adamw")),
                               self.torch.ones(2))
        store.begin_step(0)
        gradient = store.bucket_gradient("w")
        with patch.object(store, "_bucket_view_replacements", side_effect=AssertionError("rescanned storage")):
            entry.gradient.fill_(5.)
            store.begin_step(0)
            self.assertIs(store.bucket_gradient("w"), gradient)
            self.assertEqual(gradient.count_nonzero().item(), 0)
        lease = store.acquire_weights(("w",), 0)
        try:
            entry.gradient = self.torch.full((4,), 2.)[1:3]
            with self.assertRaisesRegex(RuntimeError, "drained"):
                store.bucket_gradient("w")
        finally:
            store.release_weights(lease)
        self.assertEqual(store.bucket_gradient("w").data_ptr(), entry.gradient.data_ptr())
        self.assertEqual(store.bucket_gradient("w").tolist(), [2., 2.])
        entry.weight.backing = entry.backing.clone()
        self.assertEqual(store.bucket_backing("w").data_ptr(), entry.backing.data_ptr())
        # Replacing the shared record must also move its invalidation hook.
        entry.weight = store.weights.entries["w"] = replace(entry.weight)
        store.begin_step(0)
        entry.backing = entry.backing.clone()
        self.assertEqual(store.bucket_backing("w").data_ptr(), entry.backing.data_ptr())

    def test_warm_store_rejects_one_sided_weight_registry_changes_before_zeroing(self):
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        entry = store.register(ParameterSpec("w", dtype="float32"), self.torch.ones(2, 2))
        records = store.weights.entries
        for change in ("replace", "remove", "add"):
            with self.subTest(change=change):
                store.begin_step(0)
                entry.gradient.fill_(3.)
                if change == "replace":
                    records["w"] = replace(entry.weight, gpu_weight=entry.gpu_weight.clone())
                elif change == "remove":
                    del records["w"]
                else:
                    records["extra"] = replace(entry.weight, spec=replace(entry.weight.spec, key="extra"))
                try:
                    with self.assertRaisesRegex(ValueError, "registered weight"):
                        store.begin_step(0)
                    self.assertEqual(entry.gradient.sum().item(), 12.)
                finally:
                    records.pop("extra", None)
                    records["w"] = entry.weight

    def test_planned_bucket_requires_the_declared_region_before_any_writes(self):
        for target in (1, 4096):
            store, _, _, _ = self.make_store(residency=Residency.RESIDENT, target=target)
            self.addCleanup(store.close)
            first, second = store.entries["matrix"], store.entries["vector"]
            store.begin_step(0)
            for field in ("gradient", "backing", "gpu_weight"):
                original = getattr(second, field)
                wrong_region = getattr(first, field).view(-1)[:3]
                for invalid in (original.clone(), wrong_region):
                    with self.subTest(target=target, field=field, same_arena=invalid is wrong_region):
                        first.gradient.fill_(5.)
                        setattr(second, field, invalid)
                        with self.assertRaisesRegex(ValueError, field):
                            store.begin_step(0)
                        self.assertEqual(first.gradient.sum().item(), 30.)
                        setattr(second, field, original.view_as(original))
                        store.begin_step(0)
                        self.assertEqual(first.gradient.count_nonzero().item(), 0)
            second.weight.gpu_weight = second.gpu_weight.clone()
            with self.assertRaisesRegex(ValueError, "gpu_weight"):
                store.prepare_unchanged_bucket_publication(store.bucket_order[-1], 1)
            self.assertEqual(second.master_version, 0)

    def test_host_reduction_recycles_one_slot_and_keeps_owner_results_in_wire_dtype(self):
        torch = self.torch
        group = GroupSpec("replicas", "dense_dp", (0,))
        config = OptimizerConfig(kind="adamw")
        initial = {key: torch.zeros(3) for key in ("left", "right")}
        specs = {key: ParameterSpec(key, optimizer=config, grad_storage_dtype="bfloat16",
                                    gradient_reduction_device="cpu") for key in initial}
        descriptions = tuple(ParameterLayoutSpec(key, (3,), 0, group.name, grad_storage_dtype="bfloat16",
            state_names=("first_moment", "second_moment"), gradient_reduction_device="cpu") for key in initial)
        layout = plan_bucket_layout(descriptions, (group,), rank_stages={0: 0}, bucket_target_bytes=6)
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", max_pinned_bytes=4096)
        self.addCleanup(store.close)
        store.configure_slots(1, 1, grad_transfer_window=1)
        snapshot = store.state_dict()
        self.assertEqual(sum(b.nbytes for b in layout.buffers if b.kind == "reduced_gradient"), 12)
        for index, bucket in enumerate(layout.buckets, start=1):
            key, = bucket.keys
            store.gradient(key).fill_(index)
            packet = store.stage_gradient_reduction(bucket.id, self.ctx)
            self.assertEqual(packet.tensor.dtype, torch.bfloat16)
            packet.tensor.add_(10)
            store.finish_gradient_reduction(bucket.id, packet, self.ctx)
            self.assertEqual(store.pool.active_leases, 0)
            self.assertEqual(store.gradient(key).tolist(), [index] * 3)
        for index, bucket in enumerate(layout.buckets, start=1):
            key, = bucket.keys
            self.assertEqual(store.optimizer_gradient(key).tolist(), [index + 10] * 3)
        store.load_state_dict(snapshot)
        self.assertTrue(all(store.optimizer_gradient(key).count_nonzero().item() == 0 for key in initial))

    def test_abandoned_reduction_holds_host_slot_until_backend_drain(self):
        from tierweave.runtime import TorchBackend
        store = ParameterStore("cpu", max_pinned_bytes=4096)
        self.addCleanup(store.close)
        config = OptimizerConfig(kind="adamw")
        store.register(ParameterSpec("w", optimizer=config, gradient_reduction_device="cpu"),
                       self.torch.ones(3))
        store.configure_slots(1, 1, grad_transfer_window=1)
        store.gradient("w").fill_(3)
        with TorchBackend("cpu") as backend:
            packet = store.stage_gradient_reduction("w", TaskContext("d2h", {}, backend))
            self.assertEqual(store.pool.active_leases, 1)
        self.assertTrue(packet.host.released)
        self.assertEqual(store.pool.active_leases, 0)
        self.assertEqual(store.optimizer_gradient("w").tolist(), [0, 0, 0])

    def make_store(self, *, residency=Residency.STREAMED, rank=0, replicas=(0,), target=4096,
                   optimizer_compile_options=None):
        torch = self.torch
        values = {"matrix": torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7 + 0.123456,
                  "vector": torch.tensor([0.234567, -0.345678, 0.456789])}
        specs = {
            "matrix": ParameterSpec("matrix", dtype="bfloat16", residency=residency,
                                    optimizer=OptimizerConfig(kind="muon", lr=0.01)),
            "vector": ParameterSpec("vector", dtype="bfloat16", residency=residency,
                                    optimizer=OptimizerConfig(kind="adamw", lr=0.01)),
        }
        metadata = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "replicas", dtype=specs[key].dtype,
            residency=residency.value, owner_rank=0,
            state_names=("momentum",) if key == "matrix" else ("first_moment", "second_moment"),
            ready_order=index,
        ) for index, (key, value) in enumerate(values.items()))
        plan = plan_bucket_layout(metadata, (GroupSpec("replicas", "dense_dp", replicas),),
                                  rank_stages={member: 0 for member in replicas}, bucket_target_bytes=target)
        store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=rank, max_pinned_bytes=16384,
                                         optimizer_compile_options=optimizer_compile_options)
        return store, plan, specs, values

    def configure(self, store):
        store.configure_slots(1, 1, invocation_keys=(tuple(store.entries),))

    def update_bucket(self, store, bucket_id):
        adamw, muon = cpu_adamw_split(store.buckets[bucket_id], lambda key: store.entries[key].spec.optimizer)
        self.assertEqual((adamw.keys, muon.keys), (("vector",), ("matrix",)))
        staging = store.stage_optimizer_bucket(muon)
        loaded = store.load_optimizer_bucket(staging, self.ctx)
        staging.release()  # CPU fallback transfers complete synchronously.
        update = store.compute_bucket_update(muon, loaded, self.ctx)
        copied = store.copy_bucket_update_to_cpu(update, self.ctx)
        store.release_bucket_update(update, loaded)
        store.apply_bucket_update(copied, bucket=muon)
        gradients = store.copy_cpu_adamw_gradients(adamw, self.ctx)
        store.apply_cpu_adamw(adamw, gradients.version, 1.0, self.ctx, gradients=gradients)

    def test_failed_owner_gradient_copy_holds_slot_until_confirmed_drain(self):
        from tierweave.runtime import TorchBackend

        store, _, _, _ = self.make_store()
        self.addCleanup(store.close)
        self.configure(store)
        bucket, = store.buckets.values()
        adamw, _ = cpu_adamw_split(bucket, lambda key: store.entries[key].spec.optimizer)
        copy = self.torch.Tensor.copy_
        def fail_after_copy(target, source, **kwargs):
            copy(target, source, **kwargs)
            raise RuntimeError("partial copy")

        complete = Mock(side_effect=RuntimeError("completion unknown"))
        with TorchBackend("cpu") as backend:
            with patch.object(self.torch.Tensor, "copy_", fail_after_copy), patch.object(
                    store.weights, "device_operations", replace(store.device_operations, complete_external_event=complete)):
                with self.assertRaisesRegex(RuntimeError, "partial copy") as error:
                    store.copy_cpu_adamw_gradients(adamw, TaskContext("d2h", {}, backend))
            self.assertEqual(str(error.exception.__cause__), "completion unknown")
            self.assertEqual(store.pool.active_leases, 1)
        self.assertEqual(store.pool.active_leases, 0)
        self.assertEqual(store.entries["vector"].optimizer_step, 0)

    def test_abandoned_mixed_optimizer_branches_retire_only_after_backend_drain(self):
        class Bindings:
            pass

        store, _, _, _ = self.make_store()
        self.addCleanup(store.close)
        self.configure(store)
        bucket, = store.buckets.values()
        adamw, muon = cpu_adamw_split(bucket, lambda key: store.entries[key].spec.optimizer)
        backend = Mock(spec=["close"])
        ctx = TaskContext("optimizer", {}, backend, bindings=Bindings())
        gradient = store.copy_cpu_adamw_gradients(adamw, ctx)
        staging = store.stage_optimizer_bucket(muon, ctx=ctx)
        loaded = store.load_optimizer_bucket(staging, ctx)
        staging.release()
        update = store.compute_bucket_update(muon, loaded, ctx)
        # An exception can arrive after allocating the output slot but before
        # returning a HostUpdate to the graph.
        with patch.object(self.torch.Tensor, "copy_", side_effect=RuntimeError("output DMA failed")):
            with self.assertRaisesRegex(RuntimeError, "output DMA failed"):
                store.copy_bucket_update_to_cpu(update, ctx)

        def check_live_during_drain():
            self.assertEqual((store.pool.active_leases, store.weights.device_pool.active_leases), (2, 2))
            self.assertFalse(gradient.host.released)
        backend.close.side_effect = check_live_during_drain
        store.abort_cpu_optimizer_work(ctx.bindings, backend)
        backend.close.assert_called_once_with()
        self.assertEqual((store.pool.active_leases, store.weights.device_pool.active_leases), (0, 0))
        self.assertFalse(loaded.states)
        self.assertIsNone(update.direction)
        self.assertFalse(store._live_cpu_transfers)
        for entry in store.entries.values():
            self.assertEqual((entry.master_version, entry.optimizer_step), (0, 0))
        # A queued owner copy from the failed step cannot open a new slot.
        with self.assertRaisesRegex(RuntimeError, "failed step"):
            store.copy_cpu_adamw_gradients(adamw, ctx)
        self.assertEqual(store.pool.active_leases, 0)

    def test_failed_staging_releases_only_its_own_host_slot(self):
        # Explicit optimizer compilation stages both buckets' candidate state.
        store, _, _, _ = self.make_store(target=24, optimizer_compile_options={"backend": "eager"})
        self.addCleanup(store.close)
        store.configure_slots(1, 2, invocation_keys=(tuple(store.entries),))
        left, right = store.bucket_order
        first = store.stage_optimizer_bucket(left)
        with patch.object(store, "_optimizer_packet_views", side_effect=RuntimeError("packet failed")):
            with self.assertRaisesRegex(RuntimeError, "packet failed"):
                store.stage_optimizer_bucket(right)
        self.assertEqual(store.pool.active_leases, 1)
        self.assertTrue(first.host.tensors)
        second = store.stage_optimizer_bucket(right)
        second.release()
        first.release()
        self.assertEqual(store.pool.active_leases, 0)

    def publish_local(self, store, bucket_id, version):
        bucket = store.buckets[bucket_id]
        tensor = None
        if bucket.residency == Residency.RESIDENT.value:
            staging = store.publication_stage_bucket(bucket_id, version)
            tensor = store.load_publication_bucket(staging, self.ctx)
            staging.release()
        store.commit_local_bucket_publication(bucket_id, version, tensor)

    def test_final_arenas_alias_parameters_across_bucket_boundaries(self):
        store, plan, _, values = self.make_store(residency=Residency.RESIDENT, target=24)
        self.assertEqual(len(store.bucket_order), 2)
        for key, entry in store.entries.items():
            for kind, value in (("backing", entry.backing), ("gradient", entry.gradient),
                                ("resident", entry.gpu_weight), ("master", entry.master)):
                buffer, region = plan.region(key, kind)
                self.assertEqual(value.data_ptr(), store.arenas[buffer.id].data_ptr()
                                 + region.offset_elements * value.element_size())
            # Master precision comes from the original values, not BF16 backing.
            self.torch.testing.assert_close(entry.master, values[key], rtol=0, atol=0)
        first, second = (store.entries[key] for key in plan.parameter_order)
        self.assertEqual(first.gradient.untyped_storage().data_ptr(), second.gradient.untyped_storage().data_ptr())
        first.gradient.fill_(2)
        self.torch.testing.assert_close(store.bucket_gradient(plan.bucket_for_parameter("matrix").id),
                                       self.torch.full((6,), 2.0))

    def test_bucket_update_matches_individual_complete_parameter_updates(self):
        torch = self.torch
        for residency in Residency:
            with self.subTest(residency=residency):
                store, _, specs, values = self.make_store(residency=residency)
                self.configure(store)
                reference = ParameterStore("cpu", max_pinned_bytes=16384)
                for key in values:
                    reference.register(specs[key], values[key])
                for version in range(2):
                    store.begin_step(version)
                    reference.begin_step(version)
                    for key in values:
                        gradient = torch.arange(values[key].numel(), dtype=torch.float32).view(values[key].shape) / 13 + version + 0.2
                        store.accumulate(key, gradient)
                        reference.accumulate(key, gradient)
                    for bucket_id in store.bucket_order:
                        self.update_bucket(store, bucket_id)
                        self.publish_local(store, bucket_id, version + 1)
                    for key in values:
                        staged = reference.stage_optimizer(key)
                        loaded = reference.load_optimizer(staged, self.ctx)
                        staged.release()
                        update = reference.compute_update(key, loaded, self.ctx)
                        copied = reference.copy_update_to_cpu(update, self.ctx)
                        loaded.release()
                        update.release()
                        reference.apply_update(copied)
                        tensor = None
                        if residency is Residency.RESIDENT:
                            staged = reference.publication_stage(key, version + 1)
                            tensor = reference.load_publication(staged, self.ctx)
                            staged.release()
                        reference.commit_local_publication(key, version + 1, tensor)
                        torch.testing.assert_close(store.entries[key].master, reference.entries[key].master)
                        for name in store.entries[key].optimizer_state:
                            torch.testing.assert_close(store.entries[key].optimizer_state[name], reference.entries[key].optimizer_state[name])
                    store.weights.require_drained()
                    self.assertEqual(store.weights.device_pool.active_leases, 0)

    def test_owner_publication_skips_d2h_and_replica_keeps_resident_storage(self):
        for residency in Residency:
            with self.subTest(residency=residency):
                owner, _, _, _ = self.make_store(residency=residency, replicas=(0, 1))
                replica, _, _, _ = self.make_store(residency=residency, rank=1, replicas=(0, 1))
                self.configure(owner)
                self.configure(replica)
                bucket_id = owner.bucket_order[0]
                resident_pointers = {key: entry.gpu_weight.data_ptr() for key, entry in replica.entries.items()
                                     if entry.gpu_weight is not None}
                for entry in owner.entries.values():
                    entry.gradient.fill_(0.25)
                self.update_bucket(owner, bucket_id)
                source = owner.publication_stage_bucket(bucket_id, 1)
                receive = replica.publication_stage_bucket(bucket_id, 1)
                payload = owner.load_publication_bucket(source, self.ctx)
                received = replica.load_publication_bucket(receive, self.ctx)
                received.copy_(payload)  # A completed broadcast in the CPU definition.
                source.release()
                receive.release()
                with self.assertRaisesRegex(RuntimeError, "without D2H"):
                    owner.copy_bucket_publication_to_cpu(bucket_id, 1, payload, self.ctx)
                owner.commit_owner_bucket_publication(bucket_id, 1, payload)
                copied = replica.copy_bucket_publication_to_cpu(bucket_id, 1, received, self.ctx)
                replica.commit_bucket_publication(copied)
                for key in owner.entries:
                    self.torch.testing.assert_close(owner.entries[key].backing, replica.entries[key].backing)
                    if key in resident_pointers:
                        self.assertEqual(replica.entries[key].gpu_weight.data_ptr(), resident_pointers[key])
                owner.weights.require_drained()
                replica.weights.require_drained()

    def test_checkpoint_restores_into_existing_arenas_and_rejects_mixed_bucket_steps(self):
        store, _, _, _ = self.make_store(residency=Residency.RESIDENT)
        self.configure(store)
        pointers = {name: tensor.data_ptr() for name, tensor in store.arenas.items()}
        saved = store.state_dict()
        for entry in store.entries.values():
            entry.master.add_(3)
            entry.backing.zero_()
        store.load_state_dict(saved)
        self.assertEqual(pointers, {name: tensor.data_ptr() for name, tensor in store.arenas.items()})
        for key, entry in store.entries.items():
            self.torch.testing.assert_close(entry.master, saved["parameters"][key]["master"])
            self.torch.testing.assert_close(entry.gpu_weight, saved["parameters"][key]["backing"])
        before = {key: entry.master.clone() for key, entry in store.entries.items()}
        saved["parameters"]["vector"]["optimizer_step"] = 1
        with self.assertRaisesRegex(ValueError, "bucket members"):
            store.load_state_dict(saved)
        for key, entry in store.entries.items():
            self.torch.testing.assert_close(entry.master, before[key])

    def test_prewarmed_slots_reuse_storage_with_new_generation(self):
        from tierweave.runtime.memory import PinnedPool

        pool = PinnedPool(32, pin=False)
        pool.prepare("transfer", {"float32": 8}, 1)
        template = self.torch.arange(4, dtype=self.torch.float32)
        first = pool.allocate({"a": template}, copy=True, group="transfer")
        pointer, generation = first.tensors["a"].data_ptr(), first.generation
        with self.assertRaises(MemoryError):
            pool.allocate({"a": template}, group="transfer")
        first.release()
        self.assertEqual(pool.active_leases, 0)
        self.assertEqual(pool.used_bytes, 0)
        self.assertEqual(pool.reserved_bytes, 32)
        second = pool.allocate({"a": template}, group="transfer")
        self.assertEqual(second.tensors["a"].data_ptr(), pointer)
        self.assertEqual(second.generation, generation + 1)
        first.release()  # An old idempotent release must not free the next lease.
        self.assertEqual(pool.active_leases, 1)
        second.release()


if __name__ == "__main__":
    unittest.main()
