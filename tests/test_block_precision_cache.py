"""Resolved precision participates in setup validation and cached graph use."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.training.adapters.contracts import BlockPlan, Invocation
from tierweave.training.policy.contracts import ResolvedBlockPrecision
from tierweave.runtime import Communicator, ProcessGroups
from tierweave.training import Microbatch, PipelineConfig, TrainingEngine
from tierweave.training.inspection.preview import _BlockMetadata, _NoExecution, _describe_store

from test_block_precision_preview import profile
from test_block_training_preview import communicating_description
from test_training_plan_cache import TensorMetadata, metadata_engine


class BlockPrecisionCacheTests(unittest.TestCase):
    def test_init_and_registered_legacy_phases_record_actual_precision(self):
        engine, _, calls = metadata_engine()
        resolved = engine.invocations[0].precision
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.parameters[0].weight_dtype, "float32")
        self.assertEqual(engine._local_block_plans[0].precision, resolved)
        engine.register_phase("other", calls)
        self.assertEqual(engine._phases["other"].invocations[0].precision, resolved)
        self.assertEqual(engine._phases["other"].local_plans[0].precision, resolved)

    def test_muon_precision_cannot_change_under_existing_cached_plan(self):
        engine, store, _ = metadata_engine()
        batch = (Microbatch(TensorMetadata()),)
        engine.train_step(batch, lambda *_: None)
        entry = store.entries["weight"]
        entry.spec = replace(entry.spec, optimizer=replace(entry.spec.optimizer, orthogonal_dtype="bfloat16"))
        with self.assertRaisesRegex(ValueError, "setup changed"):
            engine.register_phase("changed")
        with self.assertRaisesRegex(ValueError, "Parameter placement|precision"):
            engine.train_step(batch, lambda *_: None)
        self.assertEqual(engine.executor.run.call_count, 1)

    def test_phase_rejects_precision_different_from_fixed_parameter_storage(self):
        engine, _, calls = metadata_engine()
        parameter = replace(engine.invocations[0].precision.parameters[0], weight_dtype="bfloat16")
        changed = replace(calls[0], precision=ResolvedBlockPrecision((parameter,)))
        with self.assertRaisesRegex(ValueError, "precision|Precision"):
            engine.register_phase("changed", (changed,))

    def test_adapter_acknowledgment_is_rechecked_on_cache_hit(self):
        engine, _, calls = metadata_engine()
        declared = profile()
        block = SimpleNamespace(parameter_keys=("weight",), activation_policy="recompute",
                                precision_profile=declared)
        call = replace(calls[0], block=block, precision=replace(engine.invocations[0].precision, adapter=declared))
        engine.register_phase("adapter", (call,))
        batch = (Microbatch(TensorMetadata()),)
        engine.train_step(batch, lambda *_: None, phase="adapter")
        block.precision_profile = profile(recipe="changed.kernel.v1")
        with self.assertRaisesRegex(ValueError, "precision|profile|acknowledge"):
            engine.train_step(batch, lambda *_: None, phase="adapter")
        self.assertEqual(engine.executor.run.call_count, 1)

    def test_legacy_global_registry_accepts_inferred_local_precision_without_mutation(self):
        model = communicating_description(stages=1, microbatches=1)
        store = _describe_store(model, 0, 1 << 20)
        registry = {rank.rank: tuple(BlockPlan(call.id, call.activation_policy, call.communication)
                                    for call in rank.invocations) for rank in model.ranks}
        calls = tuple(Invocation(call.id, _BlockMetadata(call.parameter_keys, call.activation_policy),
                                 communication=call.communication) for call in model.ranks[0].invocations)
        groups = ProcessGroups(model.mesh, 0, {group.name: None for group in model.mesh.groups()}, "gloo")
        engine = TrainingEngine(store, calls, _NoExecution(), communicator=Communicator(groups),
            pipeline=PipelineConfig((), tuple(parameter.placement for parameter in model.parameters)),
            block_plans=registry, scheduling=model.scheduling)
        self.assertTrue(all(call.precision is not None for call in engine.invocations))
        self.assertTrue(all(plan.precision is None for plans in engine.block_plans.values() for plan in plans))
        engine.compile_step((Microbatch(object()),), lambda *_: None, capture_external_stream=False)


if __name__ == "__main__":
    unittest.main()
