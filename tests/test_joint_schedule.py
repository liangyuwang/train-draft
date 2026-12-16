"""Joint PP/offload graph specifications; authored for later execution.

The integration implementation is statically checked in the development
environment. These tests contain no training/runtime installation mechanism.
"""
from types import SimpleNamespace
import unittest

from tierweave.core import CommunicationCall, ParallelMesh, validate_manifests
from tierweave.core import Lane, SchedulingPolicy, Task, TaskGraph
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training.state.layout import BucketLayout
from tierweave.core import ParameterRegion
from tierweave.compiler import RankGraphDescription, describe_rank_graph, validate_joint_graphs
from tierweave.training import plan_joint_communication
from tierweave.training import PipelineGraphBuilder, StageCallbacks
from tierweave.core import TensorSpec


def pipeline_metadata(mesh, microbatches=3, rank=0):
    communicator = SimpleNamespace(groups=SimpleNamespace(mesh=mesh, rank=rank))
    builder = PipelineGraphBuilder(mesh, rank,
        tuple(TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree - 1)), communicator)
    return builder.build(microbatches, StageCallbacks(lambda *_: None, lambda *_: None),
                         input_fn=lambda _: None, loss_grad_fn=lambda *_: None,
                         synchronize_step=False)


def registry(mesh):
    groups = {group.name: group for group in mesh.groups()}
    return tuple(ParameterPlacement(f"stage{stage}.weight", stage, f"dense_dp/{stage}",
                                    groups[f"dense_dp/{stage}"].ranks[0], (4, 4), "float32")
                 for stage in range(mesh.pp_degree))


class JointScheduleTests(unittest.TestCase):
    def test_cpu_reduction_option_changes_only_reduction_and_statistics_domains(self):
        mesh = ParallelMesh(4, 2, 2)
        params = registry(mesh)
        buckets = tuple(BucketLayout(item.key, (item.key,), item.group, item.stage, item.owner_rank,
            item.dtype, "streamed", 16, (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_reduction_device="cpu" if item.stage == 1 else None) for item in params)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), params, microbatches=3,
            parameter_order=tuple(item.key for item in params), buckets=buckets, statistics=True, clipping=True)
        for calls in plan.manifests.values():
            for call in calls:
                expected = ("cpu" if call.order == plan.update_orders["statistics"]
                            or call.order == plan.update_orders["reduce/stage1.weight"] else "device")
                self.assertEqual(call.domain, expected)
        validate_manifests(mesh.groups(), plan.manifests)

    def test_cpu_bucket_domains_do_not_reclassify_pp_or_device_buckets(self):
        mesh = ParallelMesh(4, 2, 2)
        parameters = registry(mesh)
        buckets = tuple(BucketLayout(
            item.key, (item.key,), item.group, item.stage, item.owner_rank,
            item.dtype, "streamed", 16, (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu" if item.stage == 1 else "device",
        ) for item in parameters)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
            microbatches=3, parameter_order=tuple(item.key for item in parameters), buckets=buckets)
        for calls in plan.manifests.values():
            for call in calls:
                if call.operation in {"send", "recv", "batch_p2p"}:
                    self.assertEqual(call.domain, "device")
                elif call.order == plan.update_orders["statistics"]:
                    self.assertEqual(call.domain, "cpu")
                elif call.operation in {"reduce", "broadcast"}:
                    self.assertEqual(call.domain, "cpu" if call.group == "dense_dp/1" else "device")
        validate_manifests(mesh.groups(), plan.manifests)

    def test_singleton_cpu_publication_keeps_its_logical_completion_call(self):
        mesh = ParallelMesh(2, 1, 2)
        parameters = registry(mesh)
        buckets = tuple(BucketLayout(
            item.key, (item.key,), item.group, item.stage, item.owner_rank,
            item.dtype, "streamed", 16, (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu",
        ) for item in parameters)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
            microbatches=3, parameter_order=tuple(item.key for item in parameters), buckets=buckets)
        for item in parameters:
            call = next(call for call in plan.manifests[item.owner_rank]
                        if call.order == plan.update_orders[f"publish/{item.key}"])
            self.assertEqual((call.operation, call.domain), ("broadcast", "cpu"))

    def test_all_modes_share_one_manifest_and_final_commit(self):
        for stages in (1, 2, 4):
            mesh = ParallelMesh(nodes=stages * 2, gpus_per_node=2, pp_degree=stages)
            parameters = registry(mesh)
            for statistics, clipping in ((False, False), (True, False), (False, True), (True, True)):
                plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
                    microbatches=3, parameter_order=tuple(p.key for p in reversed(parameters)),
                    statistics=statistics, clipping=clipping)
                validate_manifests(mesh.groups(), plan.manifests)
                self.assertEqual(plan.communication_nodes[-1], "commit")
                self.assertEqual(plan.commit_order, len(plan.communication_nodes) - 1)
                self.assertEqual("statistics" in plan.update_orders, statistics or clipping)
                self.assertNotIn("statistics_scale", plan.update_orders)
                for rank, manifest in plan.manifests.items():
                    self.assertEqual(manifest[-1].order, plan.commit_order)
                    self.assertEqual(manifest[-1].group, "world")
                    self.assertEqual(manifest[-1].shape, (1,))
                    if statistics or clipping:
                        call = next(call for call in manifest if call.order == plan.update_orders["statistics"])
                        self.assertEqual((call.operation, call.shape, call.dtype),
                                         ("all_reduce_sum" if clipping else "all_reduce_max",
                                          (2,) if clipping else (1,), "float32"))
                        self.assertEqual(set(plan.global_dependencies["statistics"]),
                                         {f"reduce/{parameter.key}" for parameter in parameters})
                    for parameter in parameters:
                        belongs = mesh.coordinates(rank)[1] == parameter.stage
                        self.assertEqual(any(call.order == plan.update_orders[f"reduce/{parameter.key}"]
                                             for call in manifest), belongs)

    def test_mixed_cpu_gradient_clipping_selects_one_cpu_statistics_collective_on_every_rank(self):
        mesh = ParallelMesh(4, 2, 2)
        parameters = registry(mesh)
        buckets = tuple(BucketLayout(
            item.key, (item.key,), item.group, item.stage, item.owner_rank,
            item.dtype, "streamed", 16, (ParameterRegion(item.key, 0, 16, item.shape),),
            gradient_residency="cpu" if item.stage == 1 else "device",
        ) for item in parameters)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
            microbatches=3, parameter_order=tuple(item.key for item in parameters),
            buckets=buckets, clipping=True)
        for manifest in plan.manifests.values():
            calls = {call.order: call for call in manifest}
            stats = calls[plan.update_orders["statistics"]]
            self.assertEqual((stats.domain, stats.operation, stats.shape, stats.dtype),
                             ("cpu", "all_reduce_sum", (2,), "float32"))
            self.assertNotIn("statistics_scale", plan.update_orders)
            self.assertEqual(calls[plan.commit_order].domain, "device")
        validate_manifests(mesh.groups(), plan.manifests)

    def test_late_stage_reduction_can_overlap_earlier_stage_drain(self):
        mesh = ParallelMesh(6, 1, 3)
        parameters = registry(mesh)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
            microbatches=3, parameter_order=tuple(p.key for p in reversed(parameters)))
        self.assertLess(plan.update_orders["reduce/stage2.weight"], max(plan.pp_orders.values()))
        for ordinal in plan.pp_orders.values():
            self.assertLess(ordinal, plan.commit_order)

    def test_publication_order_matches_optimizer_window_order(self):
        mesh = ParallelMesh(4, 1, 2)
        parameters = registry(mesh)
        order = tuple(p.key for p in parameters)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
                                        microbatches=3, parameter_order=order)
        self.assertLess(plan.update_orders[f"publish/{order[0]}"],
                        plan.update_orders[f"publish/{order[1]}"])
        self.assertIn(f"publish/{order[0]}", plan.global_dependencies[f"publish/{order[1]}"])

    def test_paired_exchanges_keep_one_ordinal_when_updates_are_interleaved(self):
        mesh = ParallelMesh(8, 1, 4)
        microbatches = 5
        metadata = pipeline_metadata(mesh, microbatches)
        parameters = registry(mesh)
        plan = plan_joint_communication(mesh, metadata, parameters,
            microbatches=microbatches, parameter_order=tuple(p.key for p in reversed(parameters)))
        paired_orders = set()
        for rank, calls in metadata.manifests.items():
            remapped = {call.order: call for call in plan.manifests[rank]}
            for call in calls:
                compiled = remapped[plan.pp_orders[call.order]]
                self.assertEqual(compiled.operation, call.operation)
                self.assertEqual(compiled.transfers, call.transfers)
                if call.operation == "batch_p2p":
                    paired_orders.add(call.order)
                    self.assertEqual(len(call.transfers), 2)
                    self.assertEqual({transfer.direction for transfer in call.transfers}, {"send", "recv"})
                    self.assertEqual(len({transfer.peer for transfer in call.transfers}), 1)
        pairs_per_lane = sum(microbatches - min(mesh.pp_degree - stage - 1, microbatches)
                             for stage in range(mesh.pp_degree - 1))
        self.assertEqual(len(paired_orders), pairs_per_lane * mesh.expert_dp_degree * mesh.gpus_per_node)
        self.assertEqual(len(plan.pp_orders), len(metadata.global_communication)
                         * mesh.expert_dp_degree * mesh.gpus_per_node)
        validate_manifests(mesh.groups(), plan.manifests)

    def test_singleton_publication_keeps_window_token_without_broadcast(self):
        mesh = ParallelMesh(3, 1, 3)
        parameters = registry(mesh)
        plan = plan_joint_communication(mesh, pipeline_metadata(mesh, 5), parameters,
            microbatches=5, parameter_order=tuple(p.key for p in parameters))
        for parameter in parameters:
            manifest = plan.manifests[parameter.owner_rank]
            orders = {call.order for call in manifest}
            self.assertIn(plan.update_orders[f"reduce/{parameter.key}"], orders)
            self.assertNotIn(plan.update_orders[f"publish/{parameter.key}"], orders)
            self.assertIn(f"publish/{parameter.key}", plan.global_dependencies["commit"])
        self.assertFalse(any(call.operation == "broadcast"
                             for manifest in plan.manifests.values() for call in manifest))
        validate_manifests(mesh.groups(), plan.manifests)

    def test_registry_rejects_cross_stage_aliases_wrong_owner_and_missing_keys(self):
        mesh = ParallelMesh(4, 1, 2)
        metadata = pipeline_metadata(mesh)
        bad = ParameterPlacement("shared", 0, "world", 0, (4, 4))
        with self.assertRaisesRegex(ValueError, "spans pipeline stages"):
            plan_joint_communication(mesh, metadata, (bad,), microbatches=3, parameter_order=("shared",))
        wrong_owner = ParameterPlacement("weight", 0, "dense_dp/0", 1, (4, 4))
        with self.assertRaisesRegex(ValueError, "group/owner"):
            plan_joint_communication(mesh, metadata, (wrong_owner,), microbatches=3,
                                     parameter_order=("weight",))
        parameters = registry(mesh)
        with self.assertRaisesRegex(ValueError, "every registry key"):
            plan_joint_communication(mesh, metadata, parameters, microbatches=3,
                                     parameter_order=(parameters[0].key,))
        with self.assertRaisesRegex(ValueError, "globally unique"):
            plan_joint_communication(mesh, metadata, (parameters[0], parameters[0]),
                                     microbatches=3, parameter_order=(parameters[0].key,))

    def test_pipeline_microbatch_metadata_and_fences_must_match(self):
        mesh = ParallelMesh(2, 1, 2)
        parameters = registry(mesh)
        for count in (2, 7):
            with self.subTest(microbatches=count), self.assertRaisesRegex(ValueError, "microbatch count"):
                plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
                                         microbatches=count, parameter_order=tuple(p.key for p in parameters))
        metadata = pipeline_metadata(mesh)
        changed = dict(metadata.manifests)
        changed[0] = (*changed[0], CommunicationCall(999, "world", "all_reduce_sum", (1,), "float32"))
        bad_metadata = SimpleNamespace(global_dependencies=metadata.global_dependencies,
                                       global_communication=metadata.global_communication, manifests=changed)
        with self.assertRaisesRegex(ValueError, "without its own step fence"):
            plan_joint_communication(mesh, bad_metadata, parameters, microbatches=3,
                                     parameter_order=tuple(p.key for p in parameters))

    def test_full_graph_descriptions_match_declared_communication(self):
        mesh = ParallelMesh(2, 1, 2)
        parameters = registry(mesh)
        joint = plan_joint_communication(mesh, pipeline_metadata(mesh), parameters,
                                        microbatches=3, parameter_order=tuple(p.key for p in parameters))
        descriptions = {}
        for rank, manifest in joint.manifests.items():
            graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=64))
            for call in manifest:
                graph.add(Task(f"comm{call.order}", Lane.COMM, lambda _: None,
                               communication_order=call.order,
                               communication_queue=call.communication_queue))
            descriptions[rank] = describe_rank_graph(graph)
        validate_joint_graphs(mesh, descriptions, joint.manifests)
        descriptions[0] = RankGraphDescription({}, {})
        with self.assertRaisesRegex(ValueError, "differ from its declared manifest"):
            validate_joint_graphs(mesh, descriptions, joint.manifests)

    def test_real_compute_dependency_cycle_is_rejected(self):
        mesh = ParallelMesh(2, 1, 2)
        group = mesh.group_for_rank("pp", 0).name
        manifests = {
            0: (CommunicationCall(0, group, "send", (2,), "float32", peer=1),
                CommunicationCall(1, group, "recv", (2,), "float32", peer=1)),
            1: (CommunicationCall(0, group, "recv", (2,), "float32", peer=0),
                CommunicationCall(1, group, "send", (2,), "float32", peer=0)),
        }
        descriptions = {
            0: RankGraphDescription({"send": ("compute",), "compute": ("recv",), "recv": ()},
                                    {"send": 0, "recv": 1}),
            1: RankGraphDescription({"recv": (), "send": ("recv",)}, {"recv": 0, "send": 1}),
        }
        with self.assertRaisesRegex(ValueError, "dependency cycle"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_joint_p2p_endpoints_require_the_same_global_ordinal(self):
        mesh = ParallelMesh(2, 1, 2)
        group = mesh.group_for_rank("pp", 0).name
        manifests = {
            0: (CommunicationCall(0, group, "send", (2,), "float32", peer=1),),
            1: (CommunicationCall(1, group, "recv", (2,), "float32", peer=0),),
        }
        descriptions = {
            0: RankGraphDescription({"send": ()}, {"send": 0}),
            1: RankGraphDescription({"recv": ()}, {"recv": 1}),
        }
        with self.assertRaisesRegex(ValueError, "same joint ordinal"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_collective_completion_waits_for_every_participant_launch(self):
        mesh = ParallelMesh(8, 1)
        calls = (CommunicationCall(0, "world", "all_reduce_sum", (2,), "float32"),
                 CommunicationCall(1, "world", "all_reduce_sum", (2,), "float32", domain="cpu"))
        manifests = dict.fromkeys(range(8), calls)

        def graph(device=(), host=()):
            return RankGraphDescription({"device": device, "host": host}, {"device": 0, "host": 1},
                                        communication_domains={"host": "cpu"})

        descriptions = dict.fromkeys(manifests, graph())
        descriptions[0] = graph(host=("device",))
        validate_joint_graphs(mesh, descriptions, manifests)
        # The individual rank graphs are acyclic. Only merging both remote
        # waits through the two world completions exposes this cycle.
        descriptions[7] = graph(device=("host",))
        with self.assertRaisesRegex(ValueError, "dependency cycle"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_parameter_metadata_is_immutable_and_validated(self):
        shape = [4, 8]
        parameter = ParameterPlacement("weight", 0, "dense_dp/0", 0, shape)
        shape[0] = 99
        self.assertEqual(parameter.shape, (4, 8))
        for settings in ({"stage": True}, {"owner_rank": -1}, {"shape": (0, 4)}, {"dtype": "int64"}):
            values = dict(key="weight", stage=0, group="dense_dp/0", owner_rank=0, shape=(4, 4))
            values.update(settings)
            with self.subTest(settings=settings), self.assertRaises((ValueError, TypeError)):
                ParameterPlacement(**values)


if __name__ == "__main__":
    unittest.main()
