"""Public training configuration contracts; definitions for later execution."""
from dataclasses import asdict, replace
import inspect
import json
import unittest
from unittest.mock import patch

from tierweave.configuration import EFFECT_DOMAINS
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.runtime import Residency, WeightStore
from tierweave.training import (
    CandidateValidation, EngineConfig, InvalidCandidateError, InvocationDescription,
    OptimizerConfig, ParameterDescription, ParameterStore, RankDescription,
    TrainingDescription, compile_training_preview, get_training_capabilities,
    get_training_registry, preview_training_candidate, validate_training_candidate,
)


def training_description(stages=2, replicas=2):
    mesh = ParallelMesh(stages * replicas, 1, stages)
    parameters = []
    for stage in range(stages):
        for name, residency in (("resident", Residency.RESIDENT), ("streamed", Residency.STREAMED)):
            parameters.append(ParameterDescription(
                ParameterPlacement(f"stage{stage}.{name}", stage, f"dense_dp/{stage}",
                                   mesh.rank(0, stage, 0), (4, 4), "float16"),
                residency, OptimizerConfig(kind="adamw"),
            ))
    ranks = []
    for rank in range(mesh.world_size):
        stage = mesh.coordinates(rank)[1]
        ranks.append(RankDescription(rank, (
            InvocationDescription("block", (f"stage{stage}.resident", f"stage{stage}.streamed")),
            InvocationDescription("repeat", (f"stage{stage}.resident",)),
        )))
    return TrainingDescription(mesh, parameters, ranks,
                               tuple(TensorSpec((2, 4), "float16") for _ in range(stages - 1)),
                               microbatches=3)


class TrainingConfigurationTests(unittest.TestCase):
    def test_registry_defaults_match_engine_and_both_store_constructors(self):
        registry = get_training_registry()
        resolved = registry.validate({})
        self.assertTrue(resolved.valid)
        self.assertTrue(registry.frozen)
        for name, value in asdict(EngineConfig()).items():
            self.assertEqual(resolved.resolved[f"engine.{name}"], value)
            self.assertEqual(resolved.origins[f"engine.{name}"], "default")
        expected = resolved.resolved["runtime.max_pinned_bytes"]
        for store in (WeightStore, ParameterStore):
            self.assertEqual(inspect.signature(store.__init__).parameters["max_pinned_bytes"].default, expected)
        self.assertEqual(set(resolved.resolved), {
            "engine.prefetch_depth", "engine.optimizer_window", "engine.check_finite",
            "engine.grad_transfer_window",
            "engine.coalescing_mode", "engine.coalescing_max_ops", "engine.coalescing_max_bytes",
            "engine.max_grad_norm", "engine.max_retained_bytes", "runtime.max_pinned_bytes",
            "engine.max_sharded_weight_bytes",
        })

    def test_options_describe_all_effects_and_collective_reconfiguration(self):
        registry = get_training_registry()
        for option in registry.options.values():
            self.assertEqual({effect.domain for effect in option.effects}, set(EFFECT_DOMAINS))
        for name in ("engine.prefetch_depth", "engine.optimizer_window"):
            option = registry.get(name)
            self.assertEqual(option.scope, "rank")
            self.assertIn("collectively", option.change_timing)
        self.assertIn("collectively", registry.get("runtime.max_pinned_bytes").change_timing)
        for name in ("engine.coalescing_mode", "engine.coalescing_max_ops", "engine.coalescing_max_bytes"):
            with self.subTest(option=name):
                option = registry.get(name)
                self.assertEqual(option.scope, "global")
                self.assertEqual(option.change_timing, "rebuild_engine_collectively")
                effects = {effect.domain: effect for effect in option.effects}
                for domain in ("update_semantics", "numerics", "performance"):
                    self.assertEqual(effects[domain].impact, "conditional")
                    self.assertTrue(effects[domain].conditions)
                self.assertEqual(effects["reproducibility"].impact, "unknown")
                self.assertEqual(effects["memory"].impact, "changes")

    def test_scalar_errors_accumulate_without_compiling_a_plan(self):
        candidate = {
            "engine.prefetch_depth": True,
            "engine.optimizer_window": 0,
            "engine.check_finite": "false",
            "engine.max_grad_norm": float("nan"),
            "runtime.max_pinned_bytes": -1,
            "parallel.tp": 2,
        }
        with patch('tierweave.training.inspection.configuration.compile_training_preview',
                   side_effect=AssertionError("Invalid scalar configuration must not compile")):
            result = validate_training_candidate(candidate, description=training_description())
        self.assertIsInstance(result, CandidateValidation)
        self.assertEqual(result.status, "invalid")
        self.assertIsNone(result.preview)
        self.assertEqual({issue.option for issue in result.errors}, set(candidate))
        self.assertEqual(result.effective_behavior, {})
        self.assertEqual(json.loads(result.to_json())["checks"]["registered_options"], "failed")

    def test_engine_constructor_uses_registry_validation_and_float_normalization(self):
        config = EngineConfig(max_grad_norm=1)
        resolved = get_training_registry().validate({"engine.max_grad_norm": 1})
        self.assertIs(type(config.max_grad_norm), float)
        self.assertEqual(config.max_grad_norm, resolved.resolved["engine.max_grad_norm"])
        for settings in ({"prefetch_depth": True}, {"optimizer_window": 0},
                         {"max_retained_bytes": -1}, {"max_retained_bytes": True},
                         {"max_grad_norm": 0}, {"max_grad_norm": float("inf")},
                         {"check_finite": 1}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                EngineConfig(**settings)

    def test_missing_context_is_explicit_and_does_not_claim_full_validation(self):
        with patch('tierweave.training.inspection.configuration.compile_training_preview',
                   side_effect=AssertionError("Missing context must not compile")):
            result = validate_training_candidate({})
        self.assertTrue(result.configuration.valid)
        self.assertFalse(result.valid)
        self.assertEqual(result.status, "needs_context")
        self.assertIn("training_description_required", {issue.code for issue in result.warnings})
        document = result.to_dict()
        self.assertIsNone(document["plan_id"])
        self.assertEqual(document["checks"]["static_plan"], "not_run")
        self.assertEqual(document["checks"]["hardware_availability"], "not_probed")
        wrong = validate_training_candidate({}, description=object())
        self.assertEqual(wrong.status, "invalid")
        self.assertEqual(wrong.errors[0].code, "invalid_training_description")

    def test_capabilities_distinguish_implementation_from_evidence_and_availability(self):
        catalog = get_training_capabilities()
        self.assertTrue(catalog.frozen)
        self.assertEqual(catalog.describe()["availability"], "not_probed")
        for name in ("inference", "distillation", "tuning.automatic"):
            self.assertEqual(catalog.get(name).status, "unsupported")
        for name in ("training.residency", "training.pipeline", "training.optimizer_offload",
                     "training.bucket_layout", "training.optimizer_policy", "training.whole_owner_transfer",
                     "training.sliced_transfer",
                     "inspection.training_fields", "communication.shard_collectives",
                     "training.activation_policy", "parallel.tp", "parallel.cp", "parallel.sp",
                     "modeling.functional_blocks", "inspection.training_plan", "planning.placement"):
            capability = catalog.get(name)
            self.assertEqual(capability.status, "implemented")
            self.assertTrue(capability.limitations)
            self.assertTrue(capability.evidence)
            self.assertTrue(all(item.status == "not_run" for item in capability.evidence))
        with self.assertRaises(RuntimeError):
            catalog.register(catalog.get("training.pipeline"))

    def test_mixed_residency_pipeline_candidate_returns_complete_validated_plan(self):
        model = training_description()
        result = validate_training_candidate({"engine.prefetch_depth": 1}, description=model)
        self.assertTrue(result.valid)
        self.assertEqual(result.status, "valid")
        preview = result.preview.to_dict()
        self.assertEqual(preview["validation"]["joint_graphs"], "passed")
        self.assertEqual(len(preview["ranks"]), model.mesh.world_size)
        self.assertEqual({parameter["residency"] for parameter in preview["metadata"]["parameters"]},
                         {"resident", "streamed"})
        for rank in preview["ranks"]:
            ids = {task["id"] for task in rank["tasks"]}
            self.assertIn("step0/commit_fence", ids)
            self.assertIn("step0/mb0/f0/load", ids)
            self.assertIn("step0/mb0/b0/release", ids)
        exported = result.to_dict(include_plan=True)
        self.assertEqual(exported["plan"]["plan_id"], exported["plan_id"])
        self.assertEqual(exported["checks"]["numerical_execution"], "not_run")
        self.assertEqual(exported["checks"]["performance"], "not_measured")
        self.assertIsNone(result.to_dict()["plan"])

    def test_clipping_warning_matches_effective_dependencies(self):
        model = training_description()
        clipped = validate_training_candidate({"engine.check_finite": False, "engine.max_grad_norm": 0.5},
                                              description=model)
        self.assertTrue(clipped.valid)
        self.assertIn("finite_check_implied_by_clipping", {issue.code for issue in clipped.warnings})
        self.assertEqual(clipped.effective_behavior,
                         {"global_statistics": True, "finite_acceptance": True, "gradient_clipping": True})
        for rank in clipped.preview.to_dict()["ranks"]:
            ids = {task["id"] for task in rank["tasks"]}
            self.assertIn("step0/global_statistics", ids)
            self.assertIn("step0/accept_gradients", ids)
        unchecked = validate_training_candidate({"engine.check_finite": False}, description=model)
        self.assertEqual(unchecked.effective_behavior,
                         {"global_statistics": False, "finite_acceptance": False, "gradient_clipping": False})
        for rank in unchecked.preview.to_dict()["ranks"]:
            self.assertNotIn("step0/global_statistics", {task["id"] for task in rank["tasks"]})

    def test_staging_rejection_has_structured_issue_and_no_preview(self):
        model = training_description()
        accepted = validate_training_candidate({}, description=model)
        requirements = [rank["compiler_required_staging_bytes"]
                        for rank in accepted.preview.to_dict()["metadata"]["resources"]]
        candidate = {"runtime.max_pinned_bytes": max(requirements) - 1}
        rejected = validate_training_candidate(candidate, description=model)
        self.assertTrue(rejected.configuration.valid)
        self.assertEqual(rejected.status, "invalid")
        self.assertIsNone(rejected.preview)
        self.assertEqual(rejected.errors[-1].code, "training_plan_rejected")
        self.assertEqual(rejected.to_dict()["checks"]["static_plan"], "failed")
        self.assertIn("Pinned staging budget", rejected.errors[-1].message)
        with self.assertRaises(InvalidCandidateError) as raised:
            preview_training_candidate(candidate, description=model)
        self.assertEqual(raised.exception.validation.status, "invalid")

    def test_direct_and_candidate_plans_have_equal_normalized_identifiers(self):
        model = training_description()
        candidate = {"engine.max_grad_norm": 1, "engine.prefetch_depth": 1}
        direct = compile_training_preview(model, config=EngineConfig(max_grad_norm=1, prefetch_depth=1))
        first = preview_training_candidate(candidate, description=model)
        second = preview_training_candidate(dict(reversed(tuple(candidate.items()))),
                                            description=replace(model, ranks=tuple(reversed(model.ranks))))
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.plan_id, direct.plan_id)
        default = preview_training_candidate({}, description=model)
        explicit = preview_training_candidate(dict(get_training_registry().validate({}).resolved), description=model)
        self.assertEqual(default.plan_id, explicit.plan_id)
        self.assertNotEqual(first.plan_id, default.plan_id)

    def test_descriptors_reject_unordered_metadata_and_normalize_durations(self):
        with self.assertRaisesRegex(TypeError, "ordered sequence"):
            InvocationDescription("block", {"first", "second"})
        with self.assertRaisesRegex(TypeError, "ordered sequence"):
            InvocationDescription("block", (key for key in ("first", "second")))
        call = InvocationDescription("block", ("first",), forward_seconds=1, backward_seconds=2)
        self.assertIs(type(call.forward_seconds), float)
        self.assertIs(type(call.backward_seconds), float)


if __name__ == "__main__":
    unittest.main()
