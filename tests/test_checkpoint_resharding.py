"""Global checkpoint identities relocate owners without reading target tensors."""
from copy import deepcopy
from dataclasses import replace
import importlib.util
from unittest.mock import patch
import unittest

from tierweave.core import GroupSpec, ParameterPack, ParameterShard
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
from tierweave.training.checkpointing import ParameterStoreState
from tierweave.training.checkpointing.resharding.contracts import TensorRegion
from tierweave.training.checkpointing.resharding.planner import plan_store_reshard
from tierweave.training.checkpointing.tensor_references import TensorReference
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class CheckpointReshardingTests(unittest.TestCase):
    def store(self, rank, owner, key="w", *, global_id="model.weight", config=None):
        import torch

        store = ParameterStore("cpu", rank=rank, max_pinned_bytes=1 << 20)
        self.addCleanup(store.close)
        store.register(ParameterSpec(key, owner_rank=owner, dtype="float32",
                                     optimizer=config or OptimizerConfig(kind="adamw")),
                       torch.arange(6, dtype=torch.float32).reshape(2, 3))
        return ParameterStoreState(store, parameter_shards={key: ParameterShard(global_id, (2, 3))})

    @staticmethod
    def sources(providers):
        import torch

        records, tensors = [], {}
        for provider in providers:
            rank = provider.store.rank
            slot = 0

            def visit(value):
                nonlocal slot
                if isinstance(value, torch.Tensor):
                    ref = TensorReference(rank, f"{slot:08d}", tuple(value.shape),
                                          str(value.dtype).removeprefix("torch."))
                    slot += 1
                    tensors[ref] = value
                    return ref
                if isinstance(value, dict):
                    return {key: visit(item) for key, item in value.items()}
                if isinstance(value, (tuple, list)):
                    items = [visit(item) for item in value]
                    return tuple(items) if isinstance(value, tuple) else items
                return value

            records.append({"descriptor": provider.descriptor().as_dict(), "state": visit(provider.state_dict())})
        return records, tensors

    @staticmethod
    def epoch(provider):
        import torch

        with torch.no_grad():
            for entry in provider.store.entries.values():
                entry.weight.version = entry.weight.backing_version = entry.master_version = 7
                if entry.gpu_weight is not None:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.weight.gpu_version = 7
                if entry.master is not None:
                    entry.optimizer_step = 5
                    entry.master.add_(.25)
                    for index, value in enumerate(entry.optimizer_state.values()):
                        value.fill_(.1 + index)
            for state in provider.store.optimizer_unit_states.values():
                state.version, state.optimizer_step = 7, 5
                for value in state.states.values():
                    value.fill_(.4)

    def test_owner_key_and_replica_count_change_preserves_authoritative_step(self):
        import torch
        from tierweave.training.checkpointing.resharding import transfers

        sources = [self.store(rank, 0) for rank in range(2)]
        for provider in sources:
            self.epoch(provider)
        records, tensors = self.sources(sources)
        targets = [self.store(rank, 2, "renamed") for rank in range(3)]
        descriptors = [provider.descriptor().as_dict() for provider in targets]
        for target in targets:
            with (
                patch.object(target, "state_dict", side_effect=AssertionError("Must not copy target tensors")),
                patch.object(transfers, "plan_reshard", wraps=transfers.plan_reshard) as planner,
            ):
                # Descriptor iteration order may differ from participant order.
                plan = plan_store_reshard(records[::-1], target, descriptors[::-1])
            planner.assert_called_once()
            source_layout = planner.call_args.args[0]
            for tensor in source_layout.tensors:
                for shard in tensor.shards:
                    self.assertEqual(len(shard.slots), 1)
            state = plan.materialize({ref: tensors[ref] for ref in plan.references})
            target.validate_state_dict(state)
            self.assertEqual(state["parameters"]["renamed"]["optimizer_step"], 5)
            target.load_state_dict(state)
            entry = target.store.entries["renamed"]
            self.assertEqual((entry.version, entry.optimizer_step), (7, 5))
            self.assertEqual(entry.master is not None, target.store.rank == 2)
            torch.testing.assert_close(entry.backing, torch.arange(6, dtype=torch.float32).reshape(2, 3))
            if entry.master is not None:
                torch.testing.assert_close(entry.master, sources[0].store.entries["w"].master)
            backing = next(item for item in plan.checks if item.identity == ("weight", "model.weight"))
            candidates = tuple(record["state"]["parameters"]["w"]["backing"] for record in records)
            self.assertEqual(backing.references, candidates)
            self.assertIn(candidates[0], plan.references)
            self.assertNotIn(candidates[1], plan.references)
            self.assertEqual(backing.region, TensorRegion((2, 3)))

    def test_bucket_and_physical_pack_changes_keep_canonical_values(self):
        import torch

        providers = []
        group = GroupSpec("dp", "replica", (0,))
        parameters = [ParameterLayoutSpec(key, (2, 3), 0, group.name, dtype="float32") for key in ("a", "b")]
        initial = {key: torch.arange(6, dtype=torch.float32).reshape(2, 3) + index
                   for index, key in enumerate(("a", "b"))}
        pack = ParameterPack.from_shapes("pair", tuple((key, (2, 3)) for key in initial),
                                         (2, 2, 3), permutation=(1, 2, 0))
        for target in (False, True):
            layout = plan_bucket_layout(parameters, (group,), rank_stages={0: 0},
                bucket_target_bytes=(1 << 20) if target else 1,
                parameter_layouts=(pack,) if target else ())
            store = ParameterStore.from_plan(layout, {key: ParameterSpec(key, dtype="float32") for key in initial},
                                             initial, device="cpu", rank=0)
            self.addCleanup(store.close)
            providers.append(ParameterStoreState(store, parameter_shards={
                key: ParameterShard(f"model.{key}", (2, 3)) for key in initial}))
        self.epoch(providers[0])
        records, tensors = self.sources(providers[:1])
        target = providers[1]
        plan = plan_store_reshard(records, target, [target.descriptor().as_dict()])
        restored = plan.materialize(tensors)
        target.validate_state_dict(restored)
        target.load_state_dict(restored)
        for key, entry in target.store.entries.items():
            torch.testing.assert_close(entry.backing, providers[0].store.entries[key].backing)
            torch.testing.assert_close(entry.optimizer_state["momentum"],
                                       providers[0].store.entries[key].optimizer_state["momentum"])

    def test_changed_or_undeclared_logical_state_is_rejected_before_tensor_reads(self):
        source = self.store(0, 0)
        records, _ = self.sources([source])
        cases = (
            self.store(0, 0, config=OptimizerConfig(kind="adamw", lr=.04)),
            self.store(0, 0, global_id="another.weight"),
        )
        for target in cases:
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "mathematics|global parameters"):
                plan_store_reshard(records, target, [target.descriptor().as_dict()])
        target = self.store(0, 0)
        undeclared = ParameterStoreState(target.store)
        with self.assertRaisesRegex(ValueError, "global parameter identities"):
            plan_store_reshard(records, undeclared, [undeclared.descriptor().as_dict()])

    def test_missing_authority_bad_tensor_metadata_and_replica_step_are_rejected(self):
        providers = [self.store(rank, rank) for rank in range(2)]
        records, _ = self.sources(providers)
        target = self.store(0, 0)
        descriptors = [target.descriptor().as_dict()]
        bad = deepcopy(records)
        bad[1]["state"]["parameters"]["w"]["optimizer_step"] = 1
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            plan_store_reshard(bad, target, descriptors)
        bad = deepcopy(records)
        ref = bad[0]["state"]["parameters"]["w"]["backing"]
        bad[0]["state"]["parameters"]["w"]["backing"] = replace(ref, shape=(3, 2))
        with self.assertRaisesRegex(ValueError, "tensor shape"):
            plan_store_reshard(bad, target, descriptors)
        nonowner = self.store(0, 1)
        incomplete, _ = self.sources([nonowner])
        with self.assertRaisesRegex(ValueError, "authoritative master"):
            plan_store_reshard(incomplete, target, descriptors)

    def test_mixed_versions_and_changed_global_shape_are_rejected(self):
        sources = [self.store(rank, 0) for rank in range(2)]
        records, _ = self.sources(sources)
        records[1]["state"]["parameters"]["w"]["version"] = 1
        target = self.store(0, 0)
        with self.assertRaisesRegex(ValueError, "parameter version"):
            plan_store_reshard(records, target, [target.descriptor().as_dict()])
        records, _ = self.sources(sources)
        source = deepcopy(records[0])
        source["descriptor"]["logical"]["parameters"][0]["global_shape"] = [4, 3]
        source["descriptor"]["layout"]["parameters"][0]["logical"].update(
            global_shape=[4, 3], axis=0, ranges=[[0, 2]])
        with self.assertRaisesRegex(ValueError, "TP/EP shard regions"):
            plan_store_reshard([source], target, [target.descriptor().as_dict()])

    def test_partition_conversion_rejects_incompatible_epochs_and_local_matrix_mathematics(self):
        import torch

        for kind, message in (("adamw", "optimizer steps disagree"), ("muon", "elementwise AdamW")):
            with self.subTest(kind=kind):
                config = OptimizerConfig(kind=kind)
                sources = []
                for rank in range(2):
                    provider = self.store(rank, rank, config=config)
                    shard = ParameterShard("model.weight", (4, 3), 0, ((2 * rank, 2 * rank + 2),))
                    sources.append(ParameterStoreState(provider.store, parameter_shards={"w": shard}))
                records, _ = self.sources(sources)
                records[1]["state"]["parameters"]["w"]["optimizer_step"] = 1
                store = ParameterStore("cpu")
                self.addCleanup(store.close)
                store.register(ParameterSpec("full", dtype="float32", optimizer=config), torch.ones(4, 3))
                target = ParameterStoreState(store, parameter_shards={"full": ParameterShard("model.weight", (4, 3))})
                with self.assertRaisesRegex(ValueError, message):
                    plan_store_reshard(records, target, [target.descriptor().as_dict()])

    def test_explicit_unit_math_partitions_and_representations_must_survive_a_parameter_move(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        from tierweave.training.optimizers.units import OptimizerUnitLayout

        def providers(axis, mode):
            parameters, groups, bindings = fixture(axis=axis)
            parameters = [replace(item, dtype="float32") for item in parameters]
            units = {"w": OptimizerUnitLayout(0, 2)} if mode == "heads" else {}
            layout = plan(parameters, groups, bindings, optimizer_unit_layouts=units)
            values = {item.store_key: torch.ones(item.shard.local_shape) for item in bindings}
            result = []
            for item in bindings:
                key, rank = item.store_key, item.rank
                spec = ParameterSpec(key, dtype="float32", owner_rank=rank)
                if mode == "direct":
                    store = ParameterStore("cpu", rank=rank)
                    store.register(spec, values[key])
                    provider = ParameterStoreState(store, parameter_shards={key: replace(item.shard, key="w")})
                else:
                    store = ParameterStore.from_plan(layout, {key: spec}, {key: values[key]}, device="cpu", rank=rank)
                    provider = ParameterStoreState(store)
                self.addCleanup(store.close)
                result.append(provider)
            return result

        heads = providers(0, "heads")
        records, _ = self.sources(heads)
        for targets, message in ((providers(1, "heads"), "optimizer unit partitions"),
                                 (providers(1, "whole"), "whole/head unit definitions"),
                                 (providers(0, "direct"), "optimizer mathematics")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                plan_store_reshard(records, targets[0], [p.descriptor().as_dict() for p in targets])

    def test_saved_optimizer_signatures_are_validated_before_target_rewriting(self):
        provider = self.store(0, 0)
        records, _ = self.sources([provider])
        descriptors = [provider.descriptor().as_dict()]
        for field, value, message in (
            ("optimizer_task_plan", ("invalid",), "task plan signature"),
            ("optimizer_ownership", {"w": (1, ())}, "ownership signature"),
        ):
            bad = deepcopy(records)
            bad[0]["state"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                plan_store_reshard(bad, provider, descriptors)
        bad = deepcopy(records)
        bad[0]["state"]["parameters"]["w"]["optimizer_plan_signature"] = ("wrong.recipe",)
        with self.assertRaisesRegex(ValueError, "optimizer plan signature"):
            plan_store_reshard(bad, provider, descriptors)

    def test_whole_and_head_optimizer_task_source_signatures_remain_valid(self):
        import torch
        from tests.optimizer_task_fixtures import fixture, plan
        from tierweave.training.optimizers.units import OptimizerUnitLayout

        parameters, groups, bindings = fixture()
        parameters = [replace(value, dtype="float32") for value in parameters]
        for unit_layout in (None, OptimizerUnitLayout(0, 2)):
            with self.subTest(unit_layout=unit_layout):
                layout = plan(parameters, groups, bindings,
                              optimizer_unit_layouts={} if unit_layout is None else {"w": unit_layout})
                initial = {value.store_key: torch.ones(value.shard.local_shape) for value in bindings}
                sources, targets = [], []
                for sequence in (sources, targets):
                    for rank in range(2):
                        store = ParameterStore.from_plan(layout,
                            {key: ParameterSpec(key, dtype="float32") for key in initial},
                            initial, device="cpu", rank=rank)
                        self.addCleanup(store.close)
                        sequence.append(ParameterStoreState(store))
                for source in sources:
                    self.epoch(source)
                records, tensors = self.sources(sources)
                descriptors = [target.descriptor().as_dict() for target in targets]
                for target in targets:
                    selection = plan_store_reshard(records, target, descriptors)
                    restored = selection.materialize(tensors)
                    target.validate_state_dict(restored)
                    for value in restored.get("optimizer_tasks", {}).values():
                        self.assertEqual((value["version"], value["optimizer_step"]), (7, 5))
                bad = deepcopy(records)
                bad[0]["state"]["optimizer_task_plan"] = ("wrong.transport",)
                with self.assertRaisesRegex(ValueError, "task plan signature"):
                    plan_store_reshard(bad, targets[0], descriptors)
                bad = deepcopy(records)
                for record in bad:
                    record["descriptor"]["layout"]["optimizer_tasks"][0]["copy_index"] = 7
                with self.assertRaisesRegex(ValueError, "task mapping differs"):
                    plan_store_reshard(bad, targets[0], descriptors)


if __name__ == "__main__":
    unittest.main()
