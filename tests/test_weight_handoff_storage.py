"""Live handoff leases, private generation commit and training source layout."""
import importlib.util
import unittest
from dataclasses import replace
from threading import Thread
from unittest.mock import patch

from tierweave.core import GroupSpec, ParameterShard, TaskContext
from tierweave.runtime.weights import Residency, WeightEntry, WeightSpec, WeightStore
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore, weight_source


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class WeightHandoffStorageTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self.ctx = TaskContext("weight handoff", {}, None)

    def test_export_leases_current_resident_and_streamed_tensors_without_clones(self):
        store = WeightStore("cpu")
        resident = store.register(WeightSpec("a", dtype="bfloat16"), self.value)
        streamed = store.register(WeightSpec("b", residency=Residency.STREAMED, dtype="float32"), self.value)
        payload = store.prepare_resident_publication("a", 1, self.ctx, self.value + 20)
        store.commit_resident_publication("a", 1, payload)
        store.prepare_publication("b", self.value + 30, 1)
        store.commit_local_publication("b", 1)
        with self.assertRaisesRegex(LookupError, "transfer failed"):
            with store.export_weights(("a", "b", "a"), 1) as tensors:
                self.assertIs(tensors["a"], resident.gpu_weight)
                self.assertIs(tensors["b"], streamed.backing)
                self.assertEqual(resident.backing_version, 0)
                self.torch.testing.assert_close(tensors["a"], (self.value + 20).bfloat16())
                self.assertEqual((resident.active_leases, streamed.active_leases), (1, 1))
                rejected = []

                def publish():
                    try:
                        store.prepare_publication("b", self.value, 2)
                    except RuntimeError as error:
                        rejected.append(error)

                thread = Thread(target=publish)
                thread.start()
                thread.join()
                self.assertEqual(len(rejected), 1)
                with self.assertRaises(RuntimeError):
                    store.restore("a", resident.backing, 0)
                raise LookupError("transfer failed")
        self.assertEqual(tensors, {})
        self.assertEqual((resident.active_leases, streamed.active_leases), (0, 0))
        store.require_version(1)
        store.prepare_publication("b", self.value, 2)
        with self.assertRaisesRegex(RuntimeError, "uncommitted"):
            with store.export_weights(("a", "b"), 1):
                self.fail("pending generation was admitted")
        self.assertEqual(resident.active_leases, 0)

    def test_packed_streamed_reads_preserve_raw_member_storage_and_offsets(self):
        from tierweave.core.parameter_layout import ParameterPack
        from tierweave.runtime.parameter_layout import split_packed

        store = WeightStore("cpu")
        pack = ParameterPack.from_shapes("gate_up", (("gate", (2, 3)), ("up", (2, 3))),
                                         (2, 2, 3), permutation=(1, 2, 0))
        raw = self.torch.arange(12, dtype=self.torch.uint8).view(pack.shape)
        views = split_packed(raw, pack)
        for key, tensor in views.items():
            spec = WeightSpec(key, residency=Residency.STREAMED, dtype="uint8")
            store.entries[key] = WeightEntry(spec, tensor)
        store.configure_parameter_layouts((pack,))
        with store.export_weights(pack.keys, 0) as tensors:
            for member in pack.members:
                value = tensors[member.key]
                self.assertIs(value, views[member.key])
                self.assertEqual(value.storage_offset(), member.offset_elements)
                self.assertEqual(value.untyped_storage().data_ptr(), raw.untyped_storage().data_ptr())

    def test_cpu_publication_protects_shared_backing_before_transport_commit(self):
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        entry = store.register(ParameterSpec("w", dtype="float32", residency=Residency.STREAMED,
            gradient_residency="cpu", optimizer=OptimizerConfig(kind="adamw")), self.value)
        store.begin_step(0)
        entry.gradient.fill_(1)
        store.apply_cpu_adamw("w", 0, 1., self.ctx)
        store.prepare_cpu_publication("w", 1)
        for version in (0, 1):
            with self.assertRaisesRegex(RuntimeError, "uncommitted"):
                with store.weights.export_weights(("w",), version):
                    self.fail("publication in progress was admitted")
        store.commit_cpu_publication("w", 1)
        with store.weights.export_weights(("w",), 1) as weights:
            self.torch.testing.assert_close(weights["w"], entry.master)
            self.assertIs(weights["w"], entry.backing)

    def test_private_receive_is_atomic_and_preserves_actual_weight_versions(self):
        for version in (0, 9):
            with self.subTest(version=version):
                store = WeightStore("cpu")
                spec = WeightSpec("raw", dtype="uint8")
                target = store.allocate_received(spec, self.value.shape, version)
                stream_spec = WeightSpec("scale", residency=Residency.STREAMED, dtype="float32")
                scalar = store.allocate_received(stream_spec, (), version)
                with self.assertRaises(ValueError):
                    store.allocate_received(WeightSpec("other"), (1,), version + 1)
                with self.assertRaises(RuntimeError):
                    store.register(WeightSpec("other"), self.value)
                with self.assertRaises(RuntimeError):
                    store.allocate_received(spec, self.value.shape, version)
                target.copy_(self.value)
                scalar.fill_(3.25)
                self.assertEqual(store.entries, {})
                with self.assertRaisesRegex(RuntimeError, "published"):
                    store.require_version(version)
                with patch.object(self.torch.Tensor, "copy_", side_effect=RuntimeError("copy failed")):
                    with self.assertRaisesRegex(RuntimeError, "copy failed"):
                        store.finish_received()
                self.assertEqual(store.entries, {})
                store.finish_received()
                store.require_version(version)
                self.assertIs(store.entries["raw"].gpu_weight, target)
                self.assertIs(store.entries["scale"].backing, scalar)
                self.torch.testing.assert_close(store.entries["raw"].backing, self.value.byte())
                self.assertEqual(store.entries["scale"].backing.item(), 3.25)
                with self.assertRaises(RuntimeError):
                    store.finish_received()
                with self.assertRaises(RuntimeError):
                    store.allocate_received(WeightSpec("other"), (1,), version)

    def test_training_source_uses_canonical_declarations_and_never_exports_optimizer_state(self):
        from tierweave.resharding.layout import Slot

        store = ParameterStore("cpu", rank=1)
        self.addCleanup(store.close)
        entry = store.register(ParameterSpec("physical", dtype="bfloat16", owner_rank=1), self.value)
        store.register(ParameterSpec("bias", owner_rank=1, optimizer=OptimizerConfig(kind="adamw")),
                       self.torch.ones(2))
        declaration = ParameterShard("model.qkv", (6, 3), 0, ((1, 2), (4, 5)))
        source = weight_source(store, participant=7, parameter_shards={"physical": declaration})
        self.assertIs(source.store, store.weights)
        by_name = {tensor.id[1]: tensor for tensor in source.layout.tensors}
        self.assertEqual(set(by_name), {"model.qkv", "bias"})
        qkv = by_name["model.qkv"]
        self.assertEqual(qkv.dtype, "bfloat16")
        self.assertEqual(qkv.shards[0].slots, (Slot(7, "physical"),))
        self.assertEqual([piece.global_offset for piece in qkv.shards[0].pieces], [(1, 0), (4, 0)])
        with source.store.export_weights(("physical",), 0) as tensors:
            self.assertIs(tensors["physical"], entry.gpu_weight)
            self.assertNotEqual(tensors["physical"].data_ptr(), entry.master.data_ptr())
        with self.assertRaisesRegex(ValueError, "shape"):
            weight_source(store, parameter_shards={"physical": ParameterShard("wrong", (7, 3))})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            weight_source(store, parameter_shards={"missing": declaration})

    def test_engine_source_reuses_model_partition_and_rejects_an_ambiguous_tp_key(self):
        from tierweave.core import ParameterShardingContract, declare_parameter_sharding
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import FunctionalBlock, Invocation, TrainingEngine

        module = self.torch.nn.Linear(3, 2, bias=False)
        partition = ParameterShard("weight", (4, 3), 0, ((2, 4),))
        declare_parameter_sharding(module, ParameterShardingContract(
            GroupSpec("tp", "tensor", (0, 1)), 0, (partition,)))
        store = ParameterStore("cpu")
        self.addCleanup(store.close)
        store.register(ParameterSpec("physical", dtype="float32", optimizer=OptimizerConfig(kind="adamw")),
                       module.weight.detach())
        calls = (Invocation("block", FunctionalBlock(module, {"weight": "physical"})),)
        with TorchBackend("cpu") as backend:
            engine = TrainingEngine(store, calls, Executor(backend))
            with self.assertRaisesRegex(ValueError, "canonical"):
                weight_source(engine)
            with self.assertRaisesRegex(ValueError, "model partition"):
                weight_source(engine, parameter_shards={"physical": ParameterShard("model.w", (2, 3))})
            canonical = replace(partition, key="model.w")
            source = weight_source(engine, parameter_shards={"physical": canonical})
            self.assertEqual(source.layout.tensors[0].id, ("weight", "model.w"))
            self.assertEqual(source.layout.tensors[0].shards[0].pieces[0].global_offset, (2, 0))

    def test_optimizer_binding_supplies_global_name_and_shards_without_opening_training_state(self):
        from tierweave.training.optimizers.distributed import OptimizerParameterShard
        from tierweave.training.planning import plan_bucket_layout
        from tierweave.training.state.layout import ParameterLayoutSpec

        tp = GroupSpec("tp", "tp", (0, 1))
        groups = (tp, *(GroupSpec(f"dp/{rank}", "replica", (rank,)) for rank in tp.ranks))
        bindings, parameters, specs, values = [], [], {}, {}
        for rank in tp.ranks:
            key = f"w/local/{rank}"
            shard = ParameterShard("weight", (4, 3), 0, ((rank * 2, rank * 2 + 2),))
            bindings.append(OptimizerParameterShard("layers.0.w", key, rank, tp, shard))
            parameters.append(ParameterLayoutSpec(key, shard.local_shape, 0, f"dp/{rank}"))
            specs[key] = ParameterSpec(key)
            values[key] = self.value + rank
        plan = plan_bucket_layout(parameters, groups, rank_stages={0: 0, 1: 0}, bucket_target_bytes=4096,
                                  optimizer_parameter_shards=bindings,
                                  optimizer_configs={"layers.0.w": OptimizerConfig()})
        store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=1)
        self.addCleanup(store.close)
        with patch.object(store, "state_dict", side_effect=AssertionError("snapshot")), \
                patch.object(store.weights, "materialize_backing", side_effect=AssertionError("host copy")):
            tensor, = weight_source(store).layout.tensors
        self.assertEqual(tensor.id, ("weight", "layers.0.w"))
        self.assertEqual(tensor.shards[0].pieces[0].global_offset, (2, 0))
        with self.assertRaisesRegex(ValueError, "optimizer shard identity"):
            weight_source(store, parameter_shards={"w/local/1": bindings[1].shard})

    def test_cuda_resident_receive_materializes_only_on_request_after_version_zero(self):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        for version in (0, 5):
            store = WeightStore("cuda")
            spec = WeightSpec("a", dtype="float32")
            tensor = store.allocate_received(spec, self.value.shape, version)
            tensor.copy_(self.value)
            store.finish_received()
            self.assertEqual(store.entries["a"].backing_version, 0)
            if version:
                self.torch.testing.assert_close(store.entries["a"].backing, self.torch.zeros_like(self.value))
            store.materialize_backing()
            self.assertEqual(store.entries["a"].backing_version, version)
            self.torch.testing.assert_close(store.entries["a"].backing, self.value)
