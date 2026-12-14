"""Offline PP dependency/matching tests. These do not emulate NCCL kernels."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.runtime import Communicator, ProcessGroups
from tierweave.core import ParallelMesh, validate_manifests
from tierweave.core import Lane, Task, TaskGraph
from tierweave.runtime import Executor, ThreadBackend
from tierweave.training import PipelineGraphBuilder, StageCallbacks
from tierweave.core import TensorSpec
from tierweave.benchmarking import simulate


def _callbacks():
    return StageCallbacks(lambda ctx, mb, value: value, lambda ctx, mb, gradient: gradient)


def _plan(mesh, rank, microbatches, *, synchronize_step=True):
    groups = ProcessGroups(mesh, rank, {}, "nccl")
    boundaries = tuple(TensorSpec((2, 4 + stage), "bfloat16") for stage in range(mesh.pp_degree - 1))
    gradient_boundaries = tuple(TensorSpec(spec.shape, "float32") for spec in boundaries)
    builder = PipelineGraphBuilder(mesh, rank, boundaries, Communicator(groups), gradient_boundaries=gradient_boundaries)
    return builder.build(microbatches, _callbacks(), input_fn=lambda mb: mb,
                         loss_grad_fn=lambda ctx, mb, output: output,
                         synchronize_step=synchronize_step)


class DescriptorLowerer:
    """Compiler-only fixture: task actions are never numerical substitutes."""

    def __init__(self):
        self.setup_calls = 0
        self.forward_releases = {}
        self.calls = []

    def setup(self, graph):
        self.setup_calls += 1
        graph.add(Task("offload.begin", Lane.COMPUTE, lambda ctx: None))

    def input(self, graph, task_id, microbatch, dependencies):
        staged = task_id + ".host"
        graph.add(Task(staged, Lane.CPU, lambda ctx: None,
                       tuple(dict.fromkeys((*dependencies, "offload.begin")))))
        graph.add(Task(task_id, Lane.H2D, lambda ctx: None, (staged,)))

    def _compute(self, graph, task_id, dependencies):
        staged, loaded, computed = (task_id + suffix for suffix in (".host", ".h2d", ".compute"))
        graph.add(Task(staged, Lane.CPU, lambda ctx: None, ("offload.begin",)))
        graph.add(Task(loaded, Lane.H2D, lambda ctx: None, (staged,)))
        graph.add(Task(computed, Lane.COMPUTE, lambda ctx: None,
                       tuple(dict.fromkeys((*dependencies, loaded)))))
        graph.add(Task(task_id, Lane.COMPUTE, lambda ctx: None, (computed,)))
        released = task_id + ".release"
        graph.add(Task(released, Lane.CPU, lambda ctx: None, (staged, loaded, computed)))
        return released

    def forward(self, graph, task_id, microbatch, input_id, dependencies):
        self.calls.append((microbatch, "forward"))
        self.forward_releases[microbatch] = self._compute(graph, task_id, dependencies)

    def backward(self, graph, task_id, microbatch, gradient_id, dependencies):
        self.calls.append((microbatch, "backward"))
        released = self._compute(graph, task_id, dependencies)
        retirement = task_id + ".retired"
        graph.add(Task(retirement, Lane.CPU, lambda ctx: None,
                       (task_id, released, self.forward_releases[microbatch])))
        return retirement

    def loss_gradient(self, graph, task_id, microbatch, output_id):
        graph.add(Task(task_id, Lane.COMPUTE, lambda ctx: None, (output_id,)))


def _lowered_plan(mesh, rank, microbatches, lowerer=None):
    boundaries = tuple(TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree - 1))
    communicator = Communicator(ProcessGroups(mesh, rank, {}, "nccl"))
    return PipelineGraphBuilder(mesh, rank, boundaries, communicator).build(
        microbatches, lowerer=lowerer or DescriptorLowerer(), synchronize_step=False,
    )


class PipelineTests(unittest.TestCase):
    def test_all_stage_and_replica_manifests_match(self):
        mesh = ParallelMesh(4, 2, 2)
        plans = [_plan(mesh, rank, 5) for rank in range(mesh.world_size)]
        reference = plans[0].manifests
        validate_manifests(mesh.groups(), reference)
        for plan in plans:
            self.assertEqual(plan.manifests, reference)
            plan.graph.validate()
            self.assertEqual(len(plan.forward_ids), 5)
            self.assertEqual(len(plan.backward_ids), 5)

    def test_collapsed_matched_transfers_have_no_communication_cycle(self):
        # Merge send/recv into one completion event and include every rank's
        # ordered COMM-lane edges. A cycle would expose a potential GPU stream
        # deadlock even if each rank's compute graph alone were valid.
        for stages in (1, 2, 3, 4):
            for microbatches in (1, 2, 7):
                mesh = ParallelMesh(stages, 1, stages)
                plans = [_plan(mesh, rank, microbatches) for rank in range(stages)]
                merged = {}
                for rank, plan in enumerate(plans):
                    def key(task_id):
                        task = plan.graph.tasks[task_id]
                        if task.communication_order is not None:
                            return f"communication.{task.communication_order}"
                        return f"rank{rank}.{task_id}"

                    for task_id, deps in plan.graph.effective_dependencies().items():
                        merged.setdefault(key(task_id), set()).update(key(dep) for dep in deps)
                graph = TaskGraph()
                for task_id, deps in merged.items():
                    graph.add(Task(task_id, Lane.CPU, lambda ctx: None, tuple(deps)))
                graph.validate()

    def test_compute_and_send_can_overlap(self):
        plan = _plan(ParallelMesh(3, 1, 3), 0, 5)
        graph = TaskGraph()
        for task in plan.graph.tasks.values():
            duration = 1.0 if task.lane in {Lane.COMPUTE, Lane.COMM} else 0.0
            graph.add(replace(task, estimated_seconds=duration))
        spans = {span.task_id: span for span in simulate(graph).spans}
        forward_one = spans[plan.forward_ids[1]]
        send_zero = spans["pipeline.transfer.stage0.mb0.forward.send"]
        self.assertLess(max(forward_one.start, send_zero.start), min(forward_one.end, send_zero.end))

    def test_receive_allocation_is_gated_by_completed_backward(self):
        plan = _plan(ParallelMesh(4, 1, 4), 2, 6)
        self.assertEqual(plan.max_live_microbatches, 2)
        receive = plan.graph.tasks[plan.input_ids[2]]
        self.assertIn("pipeline.stage2.mb2.activation_slot", receive.dependencies)
        gate = plan.graph.tasks["pipeline.stage2.mb2.activation_slot"]
        self.assertIs(gate.lane, Lane.CPU)
        self.assertEqual(gate.dependencies, (plan.backward_ids[0],))

    def test_steady_state_posts_both_directions_as_one_completion(self):
        mesh = ParallelMesh(4, 1, 4)
        upstream = _plan(mesh, 1, 6, synchronize_step=False)
        downstream = _plan(mesh, 2, 6, synchronize_step=False)
        exchange = "pipeline.exchange.stage1.mb0"
        sent_forward = "pipeline.transfer.stage1.mb2.forward"
        sent_backward = "pipeline.transfer.stage2.mb0.backward"
        self.assertEqual(upstream.grad_ids[0], exchange)
        self.assertEqual(downstream.input_ids[2], exchange)
        self.assertIn(upstream.forward_ids[2], upstream.graph.tasks[exchange].dependencies)
        self.assertIn(downstream.backward_ids[0], downstream.graph.tasks[exchange].dependencies)
        self.assertIn("pipeline.stage2.mb2.activation_slot", downstream.graph.tasks[exchange].dependencies)
        for plan in (upstream, downstream):
            self.assertIs(plan.graph.tasks[exchange].lane, Lane.COMM)
            self.assertIn(exchange, plan.global_communication)
            for member in (sent_forward, sent_backward):
                self.assertNotIn(member, plan.global_dependencies)
                self.assertNotIn(member + ".send", plan.graph.tasks)
                self.assertNotIn(member + ".recv", plan.graph.tasks)
        ordinal = upstream.graph.tasks[exchange].communication_order
        self.assertEqual(ordinal, downstream.graph.tasks[exchange].communication_order)
        source = next(call for call in upstream.manifests[1] if call.order == ordinal)
        destination = next(call for call in upstream.manifests[2] if call.order == ordinal)
        self.assertEqual(source.operation, "batch_p2p")
        self.assertEqual(destination.operation, "batch_p2p")
        self.assertEqual([message.direction for message in source.transfers], ["send", "recv"])
        self.assertEqual([message.direction for message in destination.transfers], ["recv", "send"])
        self.assertEqual([message.dtype for message in source.transfers], ["bfloat16", "float32"])
        self.assertEqual([message.shape for message in source.transfers], [(2, 5), (2, 5)])

    def test_exchange_action_calls_one_batch_and_returns_its_receive(self):
        mesh = ParallelMesh(2, 1, 2)
        for rank, send_dtype, expected in ((0, "bfloat16", ("send", "recv")),
                                          (1, "float32", ("recv", "send"))):
            with self.subTest(rank=rank):
                plan = _plan(mesh, rank, 2, synchronize_step=False)
                task = plan.graph.tasks["pipeline.exchange.stage0.mb0"]
                sent = SimpleNamespace(shape=(2, 4), dtype=f"torch.{send_dtype}")
                received = object()
                context = SimpleNamespace(get=lambda _: sent)
                with patch.object(TensorSpec, "allocate", return_value=received), \
                     patch.object(Communicator, "batch_p2p", return_value=()) as batch:
                    output = task.action(context)
                self.assertIs(output, received)
                batch.assert_called_once()
                operations = batch.call_args.args[1]
                self.assertEqual(tuple(operation.direction for operation in operations), expected)
                self.assertTrue(all(operation.peer == 1 - rank for operation in operations))
                for operation in operations:
                    self.assertIs(operation.tensor, sent if operation.direction == "send" else received)

    def test_warmup_and_cooldown_remain_single_transfers(self):
        for stages, microbatches in ((2, 1), (2, 4), (4, 2), (4, 7)):
            with self.subTest(stages=stages, microbatches=microbatches):
                plan = _plan(ParallelMesh(stages, 1, stages), 0, microbatches,
                             synchronize_step=False)
                expected = sum(max(0, microbatches - (stages - stage - 1))
                               for stage in range(stages - 1))
                exchanges = [key for key in plan.global_communication
                             if key.startswith("pipeline.exchange.")]
                self.assertEqual(len(exchanges), expected)
                self.assertEqual(len(plan.global_communication),
                                 2 * (stages - 1) * microbatches - expected)
                self.assertIn("pipeline.transfer.stage0.mb0.forward", plan.global_communication)
                self.assertIn(f"pipeline.transfer.stage1.mb{microbatches - 1}.backward",
                              plan.global_communication)

    def test_middle_stage_sends_before_its_next_receive(self):
        plan = _plan(ParallelMesh(3, 1, 3), 1, 4, synchronize_step=False)
        self.assertEqual(plan.graph.communication_sequence(), (
            "pipeline.transfer.stage0.mb0.forward.recv",
            "pipeline.transfer.stage1.mb0.forward.send",
            "pipeline.transfer.stage0.mb1.forward.recv",
            "pipeline.exchange.stage1.mb0",
            "pipeline.exchange.stage0.mb0",
            "pipeline.exchange.stage1.mb1",
            "pipeline.exchange.stage0.mb1",
            "pipeline.exchange.stage1.mb2",
            "pipeline.transfer.stage1.mb2.backward.send",
            "pipeline.transfer.stage2.mb3.backward.recv",
            "pipeline.transfer.stage1.mb3.backward.send",
        ))
        # These constraints also survive the integrated joint planner's
        # topological reorder, rather than relying on a local ordinal tie-break.
        self.assertIn("pipeline.transfer.stage1.mb0.forward",
                      plan.global_dependencies["pipeline.transfer.stage0.mb1.forward"])
        self.assertIn("pipeline.transfer.stage1.mb2.backward",
                      plan.global_dependencies["pipeline.transfer.stage2.mb3.backward"])

    def test_fence_does_not_keep_all_activation_outputs_alive(self):
        plan = _plan(ParallelMesh(4, 1, 4), 2, 6)
        fence = plan.graph.tasks["pipeline.stage2.step_fence"]
        self.assertLessEqual(len(fence.dependencies), 2)
        self.assertIn(plan.backward_ids[5], fence.dependencies)
        self.assertNotIn(plan.forward_ids[0], fence.dependencies)

    def test_one_stage_callbacks_execute_without_torch(self):
        mesh = ParallelMesh(1, 1)
        communicator = Communicator(ProcessGroups(mesh, 0, {}, "gloo"))
        callbacks = StageCallbacks(lambda ctx, mb, value: value * 2,
                                   lambda ctx, mb, gradient: gradient * 2)
        plan = PipelineGraphBuilder(mesh, 0, (), communicator).build(
            3, callbacks, input_fn=lambda mb: mb + 1,
            loss_grad_fn=lambda ctx, mb, output: output,
            synchronize_step=False,
        )
        with ThreadBackend() as backend:
            result = Executor(backend).run(plan.graph, outputs=tuple(plan.backward_ids.values()))
        self.assertEqual([result.outputs[plan.backward_ids[mb]] for mb in range(3)], [4, 8, 12])

    def test_boundary_shapes_may_differ_between_stages(self):
        mesh = ParallelMesh(3, 1, 3)
        plan = _plan(mesh, 1, 2)
        calls = [message for call in plan.manifests[1]
                 for message in (call.transfers if call.operation == "batch_p2p" else (call,))]
        self.assertTrue(any(call.shape == (2, 4) for call in calls))
        self.assertTrue(any(call.shape == (2, 5) for call in calls))
        self.assertTrue(any(call.dtype == "float32" and
                            getattr(call, "direction", getattr(call, "operation", None)) == "recv"
                            for call in calls))

    def test_missing_endpoint_hooks_rejected(self):
        mesh = ParallelMesh(2, 1, 2)
        builder = PipelineGraphBuilder(mesh, 0, (TensorSpec((2, 4)),),
                                       Communicator(ProcessGroups(mesh, 0, {}, "nccl")))
        with self.assertRaisesRegex(ValueError, "input_fn"):
            builder.build(2, _callbacks())


class PipelineLoweringTests(unittest.TestCase):
    def test_stage_subgraphs_share_the_transport_graph(self):
        mesh = ParallelMesh(3, 1, 3)
        lowerer = DescriptorLowerer()
        plan = _lowered_plan(mesh, 1, 5, lowerer)
        self.assertEqual(lowerer.setup_calls, 1)
        self.assertEqual(set(plan.retirement_ids), set(range(5)))
        for microbatch in range(5):
            forward = plan.forward_ids[microbatch]
            backward = plan.backward_ids[microbatch]
            self.assertIn(forward + ".h2d", plan.graph.tasks)
            self.assertIn(backward + ".h2d", plan.graph.tasks)
            self.assertEqual(plan.graph.tasks[forward].dependencies, (forward + ".compute",))
            self.assertEqual(plan.graph.tasks[backward].dependencies, (backward + ".compute",))
        plan.graph.validate()
        validate_manifests(mesh.groups(), plan.manifests)

    def test_lowering_uses_the_actual_local_1f1b_order(self):
        from tierweave.training import make_1f1b_schedule

        mesh = ParallelMesh(4, 1, 4)
        lowerer = DescriptorLowerer()
        _lowered_plan(mesh, 1, 7, lowerer)
        expected = [(operation.microbatch, operation.phase.value)
                    for operation in make_1f1b_schedule(4, 7).per_stage[1]]
        self.assertEqual(lowerer.calls, expected)

    def test_buffer_windows_wait_for_cpu_retirement(self):
        plan = _lowered_plan(ParallelMesh(4, 1, 4), 2, 6)
        for gate_id in ("pipeline.stage2.mb2.activation_slot", "pipeline.stage2.mb2.gradient_slot"):
            gate = plan.graph.tasks[gate_id]
            self.assertIs(gate.lane, Lane.CPU)
            self.assertIn(plan.backward_ids[0], gate.dependencies)
            self.assertIn(plan.retirement_ids[0], gate.dependencies)
        final = plan.graph.tasks[plan.completion_id]
        self.assertTrue(set(plan.retirement_ids.values()) <= set(final.dependencies))

    def test_exchange_preserves_both_receive_window_retirement_gates(self):
        mesh = ParallelMesh(4, 1, 4)
        upstream = _lowered_plan(mesh, 1, 7)
        downstream = _lowered_plan(mesh, 2, 7)
        exchange = "pipeline.exchange.stage1.mb2"
        for plan, gate_id, retired_microbatch in (
            (upstream, "pipeline.stage1.mb2.gradient_slot", 0),
            (downstream, "pipeline.stage2.mb4.activation_slot", 2),
        ):
            self.assertIn(gate_id, plan.graph.tasks[exchange].dependencies)
            gate = plan.graph.tasks[gate_id]
            self.assertIs(gate.lane, Lane.CPU)
            self.assertIn(plan.retirement_ids[retired_microbatch], gate.dependencies)

    def test_lowered_rank_graphs_remain_acyclic_after_matching_transfers(self):
        for stages, microbatches in ((1, 1), (2, 1), (3, 2), (4, 7)):
            mesh = ParallelMesh(stages, 1, stages)
            plans = [_lowered_plan(mesh, rank, microbatches) for rank in range(stages)]
            merged = {}
            for rank, plan in enumerate(plans):
                def key(task_id):
                    task = plan.graph.tasks[task_id]
                    if task.communication_order is not None:
                        return f"communication.{task.communication_order}"
                    return f"rank{rank}.{task_id}"

                for task_id, dependencies in plan.graph.effective_dependencies().items():
                    merged.setdefault(key(task_id), set()).update(key(dep) for dep in dependencies)
            graph = TaskGraph()
            for task_id, dependencies in merged.items():
                graph.add(Task(task_id, Lane.CPU, lambda ctx: None, tuple(dependencies)))
            graph.validate()

    def test_adapter_paths_are_mutually_exclusive(self):
        mesh = ParallelMesh(1, 1)
        builder = PipelineGraphBuilder(mesh, 0, (), Communicator(ProcessGroups(mesh, 0, {}, "gloo")))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            builder.build(1)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            builder.build(1, _callbacks(), lowerer=DescriptorLowerer())
        with self.assertRaisesRegex(ValueError, "endpoint callbacks"):
            builder.build(1, lowerer=DescriptorLowerer(), input_fn=lambda mb: mb)

    def test_lowerer_must_preserve_public_dependencies(self):
        class BrokenLowerer(DescriptorLowerer):
            def forward(self, graph, task_id, microbatch, input_id, dependencies):
                # A superficially valid DAG still cannot discard the input and
                # local ordering constraints supplied by the PP compiler.
                self.forward_releases[microbatch] = task_id + ".release"
                graph.add(Task(task_id, Lane.COMPUTE, lambda ctx: None, ("offload.begin",)))
                graph.add(Task(task_id + ".release", Lane.CPU, lambda ctx: None, (task_id,)))

        with self.assertRaisesRegex(ValueError, "dropped required dependencies"):
            _lowered_plan(ParallelMesh(1, 1), 0, 1, BrokenLowerer())

    def test_lowerer_cannot_hide_communication(self):
        class BrokenLowerer(DescriptorLowerer):
            def setup(self, graph):
                super().setup(graph)
                graph.add(Task("hidden_reduce", Lane.COMM, lambda ctx: None, communication_order=999))

        with self.assertRaisesRegex(ValueError, "unplanned communication"):
            _lowered_plan(ParallelMesh(1, 1), 0, 1, BrokenLowerer())

    def test_retirement_is_a_cpu_completion_gate(self):
        class BrokenLowerer(DescriptorLowerer):
            def backward(self, graph, task_id, microbatch, gradient_id, dependencies):
                super().backward(graph, task_id, microbatch, gradient_id, dependencies)
                return task_id

        with self.assertRaisesRegex(ValueError, "CPU completion gate"):
            _lowered_plan(ParallelMesh(1, 1), 0, 1, BrokenLowerer())

    def test_shape_metadata_is_snapshotted(self):
        shape = [2, 4]
        spec = TensorSpec(shape, "float32")
        shape[0] = 9
        self.assertEqual(spec.shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
