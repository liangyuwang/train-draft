"""Training declarations can be checked without an engine or tensor backend."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.training.adapters.contracts import BlockPlan, Invocation
from tierweave.core import GroupSpec, ParallelMesh, PipelineLayout, TensorSpec
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.core.precision import AdapterComputePrecision, AdapterPhasePrecision
from tierweave.training.policy.contracts import AdapterPrecisionProfile, ResolvedBlockPrecision
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import Residency
from tierweave.training.compilation.validation import chunk_invocations, matches_block_plans, validate_bucket_layout, validate_chunk_invocations, validate_pipeline_registry, validate_precision_boundaries


def fixture():
    mesh = ParallelMesh.from_logical_shape(pp_degree=1, expert_dp_degree=2)
    group = mesh.group_for_rank("dense_dp", 0)
    layout = PipelineLayout(mesh, 2, ((("a",), ("b",)),) * 2)
    parameters = tuple(ParameterPlacement(f"p{stage}", stage, group.name, 0, (2, 2), "float32")
                       for stage in range(2))
    entries = {item.key: SimpleNamespace(backing=SimpleNamespace(shape=item.shape),
        spec=SimpleNamespace(dtype=item.dtype, owner_rank=item.owner_rank,
            residency=Residency.STREAMED, gradient_residency="device")) for item in parameters}
    calls = tuple(Invocation(name, SimpleNamespace(parameter_keys=(f"p{stage}",)))
                  for stage, name in enumerate(("a", "b")))
    return layout, group, parameters, entries, calls


class TrainingValidationTests(unittest.TestCase):
    def test_registry_checks_all_replicas_and_complete_parameter_order(self):
        layout, group, parameters, entries, _ = fixture()
        arguments = dict(layout=layout, rank=1, parameters=parameters, entries=entries,
            parameter_groups={key: group.name for key in entries}, parameter_order=tuple(entries))
        validate_pipeline_registry(**arguments)
        with self.assertRaisesRegex(ValueError, "Missing local parameter"):
            validate_pipeline_registry(**{**arguments, "entries": {"p0": entries["p0"]}})
        with self.assertRaisesRegex(ValueError, "global pipeline registry"):
            validate_pipeline_registry(**{**arguments, "parameter_order": ("p0",)})
        with self.assertRaisesRegex(ValueError, "Invalid replica group or owner"):
            validate_pipeline_registry(**{**arguments,
                "parameters": (replace(parameters[0], owner_rank=2), parameters[1])})

    def test_chunk_views_preserve_identity_and_reject_cross_chunk_parameters(self):
        layout, _, parameters, _, calls = fixture()
        chunks = chunk_invocations(layout, 0, calls)
        self.assertIs(chunks[1][0], calls[1])
        validate_chunk_invocations(layout=layout, rank=0, calls=calls,
                                  parameters=parameters, block_plans=None)
        aliased = (calls[0], Invocation("b", calls[0].block))
        with self.assertRaisesRegex(ValueError, "cross-chunk"):
            validate_chunk_invocations(layout=layout, rank=0, calls=aliased,
                                      parameters=parameters, block_plans=None)
        with self.assertRaisesRegex(ValueError, "concatenate"):
            chunk_invocations(layout, 0, tuple(reversed(calls)))
        self.assertEqual(chunk_invocations(None, 0, calls), {0: calls})

    def test_bucket_metadata_checks_resolved_groups_and_storage_without_communicator(self):
        layout, group, parameters, entries, _ = fixture()
        specs = tuple(ParameterLayoutSpec(item.key, item.shape, item.stage, item.group,
            dtype=item.dtype, owner_rank=item.owner_rank, residency="streamed") for item in parameters)
        plan = plan_bucket_layout(specs, layout.topology.groups(),
            rank_stages=layout.rank_stages, bucket_target_bytes=32)
        arguments = dict(plan=plan, entries=entries, keys=tuple(entries),
            parameter_groups={key: group.name for key in entries}, local_buckets=plan.buckets,
            pipeline_layout=layout, parameters=parameters, actual_groups={group.name: group})
        validate_bucket_layout(**arguments)
        with self.assertRaisesRegex(ValueError, "require a communicator"):
            validate_bucket_layout(**{**arguments, "actual_groups": None})
        with self.assertRaisesRegex(ValueError, "replica membership"):
            validate_bucket_layout(**{**arguments, "actual_groups": {
                group.name: GroupSpec(group.name, group.kind, (0,))}})
        entries["p1"].spec.gradient_residency = "cpu"
        with self.assertRaisesRegex(ValueError, "bucket layout: p1"):
            validate_bucket_layout(**arguments)

    def test_adapter_precision_is_never_erased_by_legacy_registry_compatibility(self):
        legacy = BlockPlan("a")
        self.assertTrue(matches_block_plans((replace(legacy, precision=ResolvedBlockPrecision(())),), (legacy,)))
        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "worker": AdapterComputePrecision("test.v1", outputs={"activation": "bfloat16"})})})
        actual = replace(legacy, precision=ResolvedBlockPrecision((), profile))
        self.assertFalse(matches_block_plans((actual,), (legacy,)))
        self.assertTrue(matches_block_plans((actual,), (actual,)))
        call = Invocation("a", SimpleNamespace(parameter_keys=()), precision=actual.precision)
        with self.assertRaisesRegex(ValueError, "boundary dtype float32"):
            validate_precision_boundaries(chunks={0: (call,)}, rank=0,
                boundaries=(TensorSpec((2, 2), "float32"),),
                gradient_boundaries=(TensorSpec((2, 2), "float32"),))


if __name__ == "__main__":
    unittest.main()
