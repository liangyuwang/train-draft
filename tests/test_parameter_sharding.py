"""TP regions, replica facts and safe training bindings for split parameters."""
from dataclasses import FrozenInstanceError, replace
from contextlib import closing
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from tierweave.core import (
    GroupSpec, ParameterShard, ParameterShardingContract, collect_parameter_sharding,
    declare_parameter_sharding, get_parameter_sharding, validate_parameter_sharding,
)


class ParameterShardingMetadataTests(unittest.TestCase):
    def test_disjoint_qkv_regions_and_replica_semantics(self):
        shard = ParameterShard("qkv.weight", (24, 8), 0, ((0, 4), (8, 12), (16, 20)))
        self.assertEqual(shard.local_shape, (12, 8))
        self.assertTrue(shard.is_sharded)
        self.assertEqual(ParameterShard("o", (8, 8), 1, ((4, 8),)).local_shape, (8, 4))
        replica = ParameterShard("bias", (8,), gradient_reduction="sum")
        self.assertFalse(replica.is_sharded)
        self.assertEqual(replica.local_shape, (8,))
        single = replace(shard, ranges=((0, 8), (8, 16), (16, 24)))
        self.assertFalse(single.is_sharded)
        with self.assertRaises(FrozenInstanceError):
            shard.axis = 1

    def test_invalid_regions_cannot_describe_a_training_shard(self):
        shard = ParameterShard("weight", (8, 4), 0, ((0, 4),))
        changes = (
            {"key": " "}, {"global_shape": (True, 4)}, {"axis": True}, {"axis": -1},
            {"axis": 2}, {"ranges": ()}, {"ranges": ((0, 0),)},
            {"ranges": ((0, 9),)}, {"ranges": ((-1, 4),)},
            {"ranges": ((0, 5), (4, 8))}, {"ranges": ((4, 8), (0, 4))},
            {"ranges": ((False, 4),)}, {"axis": None}, {"gradient_reduction": "sum"},
            {"gradient_reduction": "mean"},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                replace(shard, **change)
        group = GroupSpec("tp", "tp", (2, 4))
        for rank in (-1, 2, True):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                ParameterShardingContract(group, rank, (shard,))
        with self.assertRaisesRegex(ValueError, "unique"):
            ParameterShardingContract(group, 0, (shard, shard))

    def test_metadata_import_does_not_load_torch_or_training(self):
        source = """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch' or fullname.startswith('tierweave.training'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from tierweave.core.parameter_sharding import ParameterShard
assert ParameterShard('x', (8, 4), 1, ((0, 2),)).local_shape == (8, 2)
"""
        result = subprocess.run([sys.executable, "-B", "-c", source],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class ParameterShardingBindingTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.group = GroupSpec("tp", "tp", (0, 1))

    def module(self):
        module = self.torch.nn.Linear(4, 4, bias=False)
        contract = ParameterShardingContract(self.group, 0, (
            ParameterShard("weight", (8, 4), 0, ((0, 4),)),
        ))
        return declare_parameter_sharding(module, contract)

    def test_collect_preserves_model_paths_and_rejects_nested_double_coverage(self):
        module = self.module()
        model = self.torch.nn.Sequential(module, self.torch.nn.Linear(4, 4))
        declarations = collect_parameter_sharding(model)
        self.assertEqual(set(declarations), {"0.weight"})
        self.assertEqual(declarations["0.weight"][1].global_shape, (8, 4))
        self.assertIs(validate_parameter_sharding(module), get_parameter_sharding(module))
        declared = ParameterShardingContract(self.group, 0, (
            replace(declarations["0.weight"][1], key="0.weight"),
            ParameterShard("1.weight", (4, 4)), ParameterShard("1.bias", (4,)),
        ))
        declare_parameter_sharding(model, declared)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            collect_parameter_sharding(model)

    def test_declaration_rejects_wrong_coverage_and_shape_without_mutating_module(self):
        module = self.module()
        original = get_parameter_sharding(module)
        for replacement in (
            replace(original, parameters=()),
            replace(original, parameters=(ParameterShard("other", (4, 4)),)),
            replace(original, parameters=(ParameterShard("weight", (8, 4)),)),
        ):
            with self.assertRaises(ValueError):
                declare_parameter_sharding(module, replacement)
            self.assertIs(get_parameter_sharding(module), original)

    def test_tied_alias_regions_must_agree(self):
        module = self.module()
        module.alias = module.weight
        first = get_parameter_sharding(module).parameters[0]
        coherent = ParameterShardingContract(self.group, 0, (first, replace(first, key="alias")))
        declare_parameter_sharding(module, coherent)
        self.assertEqual(set(collect_parameter_sharding(module)), {"weight", "alias"})
        conflicting = replace(coherent, parameters=(first, replace(first, key="alias", ranges=((4, 8),))))
        with self.assertRaisesRegex(ValueError, "Tied"):
            declare_parameter_sharding(module, conflicting)

    def test_adapter_rejects_matrix_optimizer_for_a_storage_shard(self):
        from tierweave.training import OptimizerConfig, ParameterSpec
        from tierweave.training.adapters import FunctionalBlock
        from tierweave.training.policy.precision import resolve_parameter_precision

        block = FunctionalBlock(self.module(), {"weight": "qkv/tp/0"})
        def precision(kind):
            return resolve_parameter_precision(ParameterSpec("qkv/tp/0", dtype="float32",
                optimizer=OptimizerConfig(kind=kind)))
        block.validate_parameter_precision((precision("adamw"),))
        with self.assertRaisesRegex(ValueError, "complete logical matrix.*TP-sharded"):
            block.validate_parameter_precision((precision("muon"),))
        for kind in ("matrix", "reduction"):
            value = SimpleNamespace(key="qkv/tp/0", optimizer_kind="custom",
                                    optimizer_phases=(SimpleNamespace(kind=kind),))
            with self.subTest(phase=kind), self.assertRaisesRegex(ValueError, "not an independent"):
                block.validate_parameter_precision((value,))

    def test_complete_replicas_and_single_rank_matrices_allow_muon(self):
        from tierweave.training import OptimizerConfig, ParameterSpec
        from tierweave.training.adapters import FunctionalBlock
        from tierweave.training.policy.precision import resolve_parameter_precision

        precision = resolve_parameter_precision(ParameterSpec("w", dtype="float32",
            optimizer=OptimizerConfig(kind="muon")))
        for shard in (
            ParameterShard("weight", (4, 4), gradient_reduction="sum"),
            ParameterShard("weight", (4, 4), 0, ((0, 2), (2, 4))),
        ):
            module = self.torch.nn.Linear(4, 4, bias=False)
            declare_parameter_sharding(module, ParameterShardingContract(self.group, 0, (shard,)))
            block = FunctionalBlock(module, {"weight": "w"})
            block.validate_parameter_precision((precision,))

    def test_warm_admission_rejects_metadata_change_with_identical_local_shape(self):
        from tierweave.training.adapters import FunctionalBlock

        module = self.module()
        block = FunctionalBlock(module, {"weight": "w"})
        contract = get_parameter_sharding(module)
        declare_parameter_sharding(module, replace(contract, parameters=(
            replace(contract.parameters[0], ranges=((4, 8),)),
        )))
        with self.assertRaisesRegex(RuntimeError, "sharding declarations changed"):
            block.check_execution_contracts()
        with self.assertRaisesRegex(RuntimeError, "sharding declarations changed"):
            block.validate_parameter_layouts()

    def test_actual_replica_groups_must_preserve_shards_and_sum_sp_contributions(self):
        from tierweave.training.adapters import FunctionalBlock

        block = FunctionalBlock(self.module(), {"weight": "w"})
        local = GroupSpec("local", "replica", (0,))
        dp = GroupSpec("dp", "replica", (0, 2))
        block.validate_parameter_replication({"w": local}, 0)
        block.validate_parameter_replication({"w": dp}, 0)
        with self.assertRaisesRegex(ValueError, "complementary shards"):
            block.validate_parameter_replication({"w": self.group}, 0)
        with self.assertRaisesRegex(ValueError, "rank differs"):
            block.validate_parameter_replication({"w": self.group}, 1)
        with self.assertRaisesRegex(ValueError, "Missing actual"):
            block.validate_parameter_replication({}, 0)
        module = self.torch.nn.Linear(4, 4, bias=False)
        declare_parameter_sharding(module, ParameterShardingContract(self.group, 0, (
            ParameterShard("weight", (4, 4), gradient_reduction="sum"),
        )))
        replica = FunctionalBlock(module, {"weight": "w"})
        replica.validate_parameter_replication({"w": self.group}, 0)
        replica.validate_parameter_replication({"w": GroupSpec("dp-sp", "replica", (0, 1, 2, 3))}, 0)
        with self.assertRaisesRegex(ValueError, "token-gradient contributions"):
            replica.validate_parameter_replication({"w": dp}, 0)

    def test_engine_rejects_adamw_shard_registered_as_world_replica(self):
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import Invocation, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import FunctionalBlock

        module = self.module()
        block = FunctionalBlock(module, {"weight": "w"})
        with closing(ParameterStore("cpu", max_pinned_bytes=1 << 16)) as store:
            store.register(ParameterSpec("w", dtype="float32", optimizer=OptimizerConfig(kind="adamw")),
                           module.weight.detach())
            communicator = SimpleNamespace(groups=SimpleNamespace(
                rank=0, resolve=lambda name: (self.group, None),
            ))
            with TorchBackend("cpu") as backend:
                with self.assertRaisesRegex(ValueError, "complementary shards"):
                    TrainingEngine(store, (Invocation("attention", block),), Executor(backend),
                        communicator=communicator, parameter_groups={"w": "tp"}, parameter_order=("w",))

    def test_new_phase_cannot_add_sp_replica_contract_without_sum_group(self):
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import Invocation, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters import FunctionalBlock

        module = self.torch.nn.Linear(4, 4, bias=False)
        call = Invocation("attention", FunctionalBlock(module, {"weight": "w"}))
        replacement = self.torch.nn.Linear(4, 4, bias=False)
        declare_parameter_sharding(replacement, ParameterShardingContract(self.group, 0, (
            ParameterShard("weight", (4, 4), gradient_reduction="sum"),
        )))
        alternate = Invocation("attention", FunctionalBlock(replacement, {"weight": "w"}))
        with closing(ParameterStore("cpu", max_pinned_bytes=1 << 16)) as store:
            store.register(ParameterSpec("w", dtype="float32"), module.weight.detach())
            with TorchBackend("cpu") as backend:
                engine = TrainingEngine(store, (call,), Executor(backend))
                with self.assertRaisesRegex(ValueError, "token-gradient contributions"):
                    engine.register_phase("sp", (alternate,))

    def test_gpt_mapping_binds_store_keys_and_gradients_without_renaming_modules(self):
        from tierweave.training.adapters import gpt_invocations

        torch = self.torch
        module = torch.nn.Linear(3, 4)
        mapping = {"weight": "attention.weight/tp/1", "bias": "attention.bias/tp/1"}
        call, = gpt_invocations(module, activation_policy="retain", parameter_names=mapping)
        self.assertEqual(call.block.parameter_names, mapping)
        self.assertEqual(set(dict(module.named_parameters())), {"weight", "bias"})
        weights = {mapping[name]: parameter.detach().clone() for name, parameter in module.named_parameters()}
        value = torch.randn(2, 3, requires_grad=True)
        upstream = torch.randn(2, 4)
        reference = module(value)
        reference.backward(upstream)
        lease = SimpleNamespace(tensors=weights, version=0, released=False)
        record = call.block.forward(value.detach(), lease, 0)
        gradients = {}
        sink = SimpleNamespace(parameter_version=lambda key: 0,
                               accumulate=lambda key, gradient: gradients.__setitem__(key, gradient.clone()))
        actual_gradient = call.block.backward(record, upstream, lease, sink)
        torch.testing.assert_close(record.output, reference)
        torch.testing.assert_close(actual_gradient, value.grad)
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(gradients[mapping[name]], parameter.grad)
        record.release()

    def test_gpt_mapping_validates_complete_coverage_aliases_and_collisions(self):
        from tierweave.training.adapters import gpt_invocations

        module = self.torch.nn.Linear(3, 4)
        for mapping in ({"weight": "w"}, {"weight": "w", "bias": "w"},
                        {"weight": " ", "bias": "b"}, {"weight": "w", "bias": 3}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                gpt_invocations(module, parameter_names=mapping)
        module.alias = module.weight
        with self.assertRaisesRegex(ValueError, "aliases"):
            gpt_invocations(module, parameter_names={"weight": "w", "bias": "b", "alias": "other"})
        call, = gpt_invocations(module, parameter_names={"weight": "w", "bias": "b", "alias": "w"})
        self.assertEqual(call.block.parameter_keys, ("w", "b"))
        default, = gpt_invocations(module)
        self.assertEqual(default.block.parameter_names["alias"], "weight")


if __name__ == "__main__":
    unittest.main()
