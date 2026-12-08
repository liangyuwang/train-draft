"""Unified PP/offload specifications, authored for later target validation.

Metadata tests compile real task descriptors without emulating tensor kernels.
Optional numerical tests use an already installed PyTorch; nothing is installed.
This suite was not executed during the static-only implementation task.
"""
from dataclasses import replace
import importlib.util
import math
from types import SimpleNamespace
import unittest

from tierweave.runtime import Communicator, ProcessGroups
from tierweave.core import ParallelMesh
from tierweave.core import Lane
from tierweave.training import EngineConfig, Microbatch, PipelineConfig, TrainingEngine
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.core import TensorSpec
from tierweave.training import ParameterSpec
from tierweave.runtime import Residency


class TensorDescription:
    """Only metadata; graph actions cannot perform numerical work on this type."""

    def __init__(self, shape=(4, 4)):
        self.shape = tuple(shape)
        self.dtype = "float32"
        self.device = SimpleNamespace(type="cpu")

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 4


class UnusedExecutor:
    def run(self, *args, **kwargs):
        raise AssertionError("Compilation must not execute any graph or nested optimizer")


def parameter_registry(mesh):
    parameters = []
    for stage in range(mesh.pp_degree):
        group = f"dense_dp/{stage}"
        owner = mesh.rank(0, stage, 0)
        for suffix in ("shared", "other"):
            parameters.append(ParameterPlacement(f"stage{stage}.{suffix}", stage, group,
                                                  owner, (4, 4), "float32"))
    return tuple(parameters)


def descriptor_engine(mesh, rank, *, config=None, parameters=None, parameter_order=None):
    complete_registry = parameter_registry(mesh)
    local = tuple(parameter for parameter in complete_registry
                  if rank in next(group.ranks for group in mesh.groups() if group.name == parameter.group))
    entries = {}
    for parameter in local:
        entries[parameter.key] = SimpleNamespace(
            spec=ParameterSpec(parameter.key, owner_rank=parameter.owner_rank, dtype=parameter.dtype,
                residency=Residency.RESIDENT if parameter.key.endswith("shared") else Residency.STREAMED),
            backing=TensorDescription(parameter.shape), gradient=TensorDescription(parameter.shape),
            optimizer_state={"momentum": TensorDescription(parameter.shape)}
                if rank == parameter.owner_rank else {},
            version=0,
        )
    store = SimpleNamespace(entries=entries, rank=rank, device=SimpleNamespace(type="cpu"),
                            pool=SimpleNamespace(capacity_bytes=1 << 24))
    shared, other = (parameter.key for parameter in local)
    calls = tuple(Invocation(f"block{index}", SimpleNamespace(parameter_keys=(key,)))
                  for index, key in enumerate((shared, other, shared)))
    groups = ProcessGroups(mesh, rank, {group.name: None for group in mesh.groups()}, "gloo")
    pipeline = PipelineConfig(
        boundaries=tuple(TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree - 1)),
        parameters=complete_registry if parameters is None else parameters,
    )
    return TrainingEngine(store, calls, UnusedExecutor(), pipeline=pipeline,
                          communicator=Communicator(groups), config=config or EngineConfig(),
                          parameter_order=parameter_order)


def compile_rank(mesh, rank, microbatches, *, config=None):
    engine = descriptor_engine(mesh, rank, config=config)
    stage = mesh.coordinates(rank)[1]
    batches = tuple(Microbatch(TensorDescription((2, 4)) if stage == 0 else None,
                              TensorDescription((2, 4)) if stage == mesh.pp_degree - 1 else None)
                    for _ in range(microbatches))
    loss_fn = (lambda output, target: None) if stage == mesh.pp_degree - 1 else None
    return engine, engine.compile_step(batches, loss_fn, loss_scale=1 / microbatches)


def ancestors(graph, task_id):
    dependencies = graph.effective_dependencies()
    result = set()
    pending = list(dependencies[task_id])
    while pending:
        previous = pending.pop()
        if previous not in result:
            result.add(previous)
            pending.extend(dependencies[previous])
    return result


class PipelineOffloadGraphTests(unittest.TestCase):
    def test_mixed_residency_and_pp_have_one_globally_acyclic_graph(self):
        # Includes M < PP, odd M, resident/streamed weights, repeated keys,
        # owner and nonowner ranks, finite checks, clipping, and bounded slots.
        for stages, microbatches in ((1, 3), (2, 1), (2, 5), (4, 1), (4, 3)):
            mesh = ParallelMesh(stages * 2, 1, stages)
            for window in (1, 2):
                for finite, clip in ((False, None), (True, None), (False, 0.5), (True, 0.5)):
                    with self.subTest(stages=stages, microbatches=microbatches,
                                      window=window, finite=finite, clip=clip):
                        config = EngineConfig(prefetch_depth=window, optimizer_window=window,
                                              check_finite=finite, max_grad_norm=clip)
                        plans = {rank: compile_rank(mesh, rank, microbatches, config=config)[1]
                                 for rank in range(mesh.world_size)}
                        manifests = {rank: plan.manifest for rank, plan in plans.items()}
                        validate_joint_graphs(mesh,
                            {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                            manifests)
                        reference = plans[0].joint_plan
                        for rank, plan in plans.items():
                            self.assertTrue(plan.pipeline_plan.graph.tasks.keys() <= plan.graph.tasks.keys())
                            bindings = plan.graph.execution_bindings
                            self.assertEqual((bindings.step_context.step_index, bindings.step_context.phase),
                                             (0, "default"))
                            self.assertEqual(dict(bindings.step_context.values), {})
                            self.assertIsNone(plan.pipeline_plan.graph.execution_bindings)
                            for task_id, task in plan.pipeline_plan.graph.tasks.items():
                                # Integration preserves the pipeline action;
                                # independent compile binds run state only on
                                # the final graph's compatibility action view.
                                self.assertIs(plan.graph.execution_tasks[task_id].action, task.action)
                                bound_action = plan.graph.tasks[task_id].action
                                self.assertIs(bound_action.action, task.action)
                                self.assertIs(bound_action.bindings, bindings)
                            self.assertEqual(plan.joint_plan.manifests, reference.manifests)
                            self.assertEqual(plan.manifest, reference.manifests[rank])
                            self.assertTrue(plan.certificate)
                            self.assertIn(plan.result_id, plan.graph.tasks)
                            self.assertEqual("step0/global_statistics" in plan.graph.tasks,
                                             finite or clip is not None)
                            self.assertFalse(any(key.endswith("step_fence") for key in plan.graph.tasks))
                            for key, task in plan.graph.tasks.items():
                                if "/optimizer/" in key and key.endswith("/apply") and (finite or clip):
                                    self.assertIn("step0/accept_gradients", ancestors(plan.graph, task.id))
                                if "/optimizer/" in key and key.endswith("/compute") and clip:
                                    self.assertIn("step0/global_statistics", ancestors(plan.graph, task.id))

    def test_repeated_parameter_reduction_and_master_apply_wait_for_all_local_readers(self):
        mesh = ParallelMesh(2, 1, 2)
        for rank in range(mesh.world_size):
            engine, plan = compile_rank(mesh, rank, 3)
            for key in engine.store.entries:
                uses = (0, 2) if key.endswith("shared") else (1,)
                reduction = plan.graph.tasks[f"step0/reduce/{key}"]
                final = (plan.pipeline_plan.backward_ids[2] if min(uses) == 0
                         else f"step0/mb2/b{min(uses)}")
                self.assertIn(final, ancestors(plan.graph, reduction.id))
                apply_id = f"step0/optimizer/{key}/apply"
                dependencies = ancestors(plan.graph, apply_id)
                for microbatch in range(3):
                    for index in uses:
                        for phase in ("f", "b"):
                            release_id = f"step0/mb{microbatch}/{phase}{index}/release"
                            self.assertIn(release_id, dependencies)
                            self.assertIs(plan.graph.tasks[release_id].lane, Lane.CPU)

    def test_paired_pipeline_exchanges_and_singleton_updates_certify_together(self):
        for stages, microbatches in ((2, 1), (2, 5), (3, 5), (4, 2), (4, 5)):
            mesh = ParallelMesh(stages, 1, stages)
            for window in (1, 2):
                with self.subTest(stages=stages, microbatches=microbatches, window=window):
                    config = EngineConfig(prefetch_depth=window, optimizer_window=window,
                                          max_grad_norm=0.5)
                    compiled = {rank: compile_rank(mesh, rank, microbatches, config=config)
                                for rank in range(mesh.world_size)}
                    manifests = {rank: plan.manifest for rank, (_, plan) in compiled.items()}
                    validate_joint_graphs(mesh,
                        {rank: describe_rank_graph(plan.graph) for rank, (_, plan) in compiled.items()},
                        manifests)
                    pairs = set()
                    for rank, (engine, plan) in compiled.items():
                        for call in plan.manifest:
                            if call.operation == "batch_p2p":
                                pairs.add(call.order)
                                self.assertEqual(len(call.transfers), 2)
                                tasks = [task for task in plan.graph.tasks.values()
                                         if task.communication_order == call.order]
                                self.assertEqual(len(tasks), 1)
                        for key, entry in engine.store.entries.items():
                            prefix = f"step0/publish/{key}/"
                            publication = {task_id: task for task_id, task in plan.graph.tasks.items()
                                           if task_id.startswith(prefix)}
                            self.assertIn(prefix + "commit", publication)
                            self.assertNotIn(prefix + "broadcast", publication)
                            self.assertFalse(any(task.lane in {Lane.COMM, Lane.D2H}
                                                 for task in publication.values()))
                            expected_h2d = int(entry.spec.residency is Residency.RESIDENT)
                            self.assertEqual(sum(task.lane is Lane.H2D for task in publication.values()),
                                             expected_h2d)
                            self.assertIn(prefix + "commit", ancestors(plan.graph, "step0/commit_fence"))
                            if entry.spec.residency is Residency.STREAMED:
                                self.assertEqual(set(publication), {prefix + "commit"})
                    expected_pairs = sum(microbatches - min(stages - stage - 1, microbatches)
                                         for stage in range(stages - 1))
                    self.assertEqual(len(pairs), expected_pairs)

    def test_downstream_exchange_posts_forward_before_local_backward(self):
        # Stage 1's F1 and stage 2's B0 cross in one exchange. Stage 2 can then
        # start F1 without waiting for B0 to propagate onward through stage 1.
        mesh = ParallelMesh(3, 1, 3)
        _, plan = compile_rank(mesh, 1, 5)
        graph = plan.graph
        pipeline = plan.pipeline_plan
        gradient_ancestors = ancestors(graph, pipeline.grad_ids[0]) | {pipeline.grad_ids[0]}
        batches = {call.order: call for call in plan.manifest
                   if call.operation == "batch_p2p" and call.transfers[0].peer == 2}
        exchanges = [task for task in graph.tasks.values()
                     if task.communication_order in batches and task.id in gradient_ancestors]
        self.assertEqual(len(exchanges), 1)
        exchange_dependencies = ancestors(graph, exchanges[0].id)
        self.assertIn(pipeline.forward_ids[1], exchange_dependencies)
        self.assertNotIn(pipeline.backward_ids[0], exchange_dependencies)
        self.assertIn(exchanges[0].id, ancestors(graph, pipeline.backward_ids[0]))

    def test_commit_fence_waits_for_cpu_publication_and_microbatch_retirement(self):
        mesh = ParallelMesh(4, 1, 2)
        for rank in range(mesh.world_size):
            engine, plan = compile_rank(mesh, rank, 5)
            fences = [task for task in plan.graph.tasks.values()
                      if task.communication_order == plan.joint_plan.commit_order]
            self.assertEqual(len(fences), 1)
            fence = fences[0]
            self.assertIs(fence.lane, Lane.COMM)
            dependencies = ancestors(plan.graph, fence.id)
            self.assertTrue(set(plan.pipeline_plan.retirement_ids.values()) <= dependencies)
            for key in engine.store.entries:
                commit = f"step0/publish/{key}/commit"
                self.assertIn(commit, dependencies)
                self.assertIs(plan.graph.tasks[commit].lane, Lane.CPU)
            self.assertIn(fence.id, ancestors(plan.graph, plan.result_id))

    def test_optimizer_is_lowered_once_per_owner_without_a_second_executor(self):
        mesh = ParallelMesh(4, 1, 2)
        for rank in range(mesh.world_size):
            engine, plan = compile_rank(mesh, rank, 3)
            for key, entry in engine.store.entries.items():
                apply_id = f"step0/optimizer/{key}/apply"
                self.assertEqual(apply_id in plan.graph.tasks, entry.spec.owner_rank == rank)
                calls = [call for call in plan.manifest
                         if call.order == plan.joint_plan.update_orders[f"publish/{key}"]]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].operation, "broadcast")
            self.assertEqual(sum(task.id.endswith("/begin") for task in plan.graph.tasks.values()), 1)

    def test_windows_limit_weight_and_optimizer_staging_by_cpu_release(self):
        mesh = ParallelMesh(2, 1, 2)
        for window in (1, 2):
            config = EngineConfig(prefetch_depth=window, optimizer_window=window)
            engine, plan = compile_rank(mesh, 0, 3, config=config)
            staging_id = f"step0/mb0/f{window}/stage"
            self.assertIn("step0/mb0/f0/release", ancestors(plan.graph, staging_id))
            if window == 1:
                first_key, second_key = engine.keys
                self.assertIn(f"step0/publish/{first_key}/commit",
                              ancestors(plan.graph, f"step0/optimizer/{second_key}/stage"))
            for retirement in plan.pipeline_plan.retirement_ids.values():
                self.assertIs(plan.graph.tasks[retirement].lane, Lane.CPU)

    def test_global_registry_must_match_every_local_parameter(self):
        mesh = ParallelMesh(2, 1, 2)
        parameters = parameter_registry(mesh)
        mismatches = (
            parameters[1:],
            (replace(parameters[0], shape=(8, 4)), *parameters[1:]),
            (replace(parameters[0], dtype="bfloat16"), *parameters[1:]),
            (replace(parameters[0], owner_rank=1), *parameters[1:]),
            (replace(parameters[0], stage=1), *parameters[1:]),
            (parameters[0], *parameters),
            (*parameters, ParameterPlacement("unregistered", 0, "dense_dp/0", 0, (4, 4), "float32")),
        )
        for registry in mismatches:
            with self.subTest(registry=registry), self.assertRaises(ValueError):
                descriptor_engine(mesh, 0, parameters=registry)
        with self.assertRaises(ValueError):
            descriptor_engine(mesh, 0, parameter_order=(parameters[0].key,))

    def test_last_stage_does_not_require_first_stage_inputs(self):
        mesh = ParallelMesh(4, 1, 4)
        _, last = compile_rank(mesh, 3, 1)
        self.assertIn("step0/mb0/target", last.graph.tasks)
        _, middle = compile_rank(mesh, 1, 1)
        self.assertNotIn("step0/mb0/target", middle.graph.tasks)
        engine = descriptor_engine(mesh, 0)
        with self.assertRaises(ValueError):
            engine.compile_step([Microbatch(None)], None)

    def test_functional_boundaries_reject_implicit_gradient_wire_casts(self):
        mesh = ParallelMesh(2, 1, 2)
        with self.assertRaisesRegex(ValueError, "explicit casts"):
            PipelineConfig((TensorSpec((2, 4), "bfloat16"),), parameter_registry(mesh),
                           gradient_boundaries=(TensorSpec((2, 4), "float32"),))

    def test_certificate_graph_signature_ignores_only_advancing_step_prefix(self):
        mesh = ParallelMesh(2, 1, 2)
        engine, first = compile_rank(mesh, 0, 3)
        first_signature = engine._graph_signature(first)
        # Describe a later committed version without executing either graph.
        # This catches a false preflight mismatch on the second real step.
        engine.version = 1
        for entry in engine.store.entries.values():
            entry.version = 1
        second = engine.compile_step([Microbatch(TensorDescription((2, 4))) for _ in range(3)],
                                     None, loss_scale=1 / 3)
        self.assertEqual(first.certificate, second.certificate)
        self.assertEqual(first.manifest, second.manifest)
        self.assertEqual(first_signature, engine._graph_signature(second))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch installation")
class PipelineOffloadNumericsTests(unittest.TestCase):
    def test_single_stage_resident_streamed_and_mixed_match_serial_adamw(self):
        """Exercise the unified PP path with real tensors and singleton groups."""
        import copy
        import torch
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.runtime import Executor
        from tierweave.training import OptimizerConfig
        from tierweave.training import ParameterStore
        from tierweave.runtime import TorchBackend

        torch.manual_seed(603)
        template = torch.nn.Linear(4, 4)
        batches = [Microbatch(torch.randn(2, 4), torch.randn(2, 4)) for _ in range(3)]
        loss_scale = 1 / 24
        loss_fn = lambda output, target: (output - target).square().sum()
        reference = copy.deepcopy(template)
        optimizer_config = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.02)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=optimizer_config.lr,
                                     weight_decay=optimizer_config.weight_decay,
                                     betas=(optimizer_config.beta1, optimizer_config.beta2),
                                     eps=optimizer_config.eps)
        expected_loss = 0.0
        for batch in batches:
            loss = loss_fn(reference(reference(batch.input)), batch.target) * loss_scale
            expected_loss += loss.detach().item()
            loss.backward()
        squared_norm = sum(parameter.grad.double().square().sum()
                           for parameter in reference.parameters())
        coefficient = (0.5 / (squared_norm.sqrt() + 1e-12)).clamp(max=1).float()
        for parameter in reference.parameters():
            parameter.grad.mul_(coefficient)
        optimizer.step()
        mesh = ParallelMesh(1, 1)
        for policies in ((Residency.RESIDENT, Residency.RESIDENT),
                         (Residency.STREAMED, Residency.STREAMED),
                         (Residency.RESIDENT, Residency.STREAMED)):
            with self.subTest(policies=policies):
                module = copy.deepcopy(template)
                store = ParameterStore("cpu", rank=0, max_pinned_bytes=1 << 20)
                aliases = {}
                registry = []
                for (name, parameter), residency in zip(module.named_parameters(), policies):
                    store.register(ParameterSpec(name, residency=residency, dtype="float32",
                                                 optimizer=optimizer_config), parameter.detach().clone())
                    aliases[name] = name
                    registry.append(ParameterPlacement(name, 0, "dense_dp/0", 0,
                                                       tuple(parameter.shape), "float32"))
                block = FunctionalBlock(module, aliases)
                groups = ProcessGroups(mesh, 0, {group.name: None for group in mesh.groups()}, "gloo")
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    executor = Executor(backend)
                    engine = TrainingEngine(store, [Invocation("first", block), Invocation("again", block)],
                        executor, config=EngineConfig(max_grad_norm=0.5), communicator=Communicator(groups),
                        pipeline=PipelineConfig(boundaries=(), parameters=tuple(registry)))
                    plan = engine.compile_step(batches, loss_fn, loss_scale=loss_scale)
                    # This transport-free, single-rank CPU fixture has no
                    # control group. Resolve its known serial mode and certify
                    # the low-level graph explicitly, as train_step normally does.
                    from tierweave.compiler import certify_rank_graph
                    plan.graph.communication_concurrency = False
                    graph = certify_rank_graph(mesh, 0, plan.graph,
                        {0: describe_rank_graph(plan.graph)}, {0: plan.manifest})
                    execution = executor.run(graph, outputs=(plan.result_id,))
                    self.assertAlmostEqual(execution.outputs[plan.result_id], expected_loss, places=6)
                for name, parameter in reference.named_parameters():
                    entry = store.entries[name]
                    torch.testing.assert_close(entry.master, parameter)
                    torch.testing.assert_close(entry.gradient, parameter.grad)
                    self.assertEqual(entry.version, 1)
                    self.assertEqual(entry.active_leases, 0)
                self.assertEqual(store.pool.used_bytes, 0)


if __name__ == "__main__":
    unittest.main()
