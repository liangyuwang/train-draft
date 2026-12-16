"""CPU optimizer/update regressions for an external validation environment.

These definitions were not executed during the source-only implementation.
"""
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.state.layout import BucketLayout
from tierweave.training.state.optimizer_buckets import plan_cpu_optimizer_work
from tierweave.training.compilation.updates import describe_local_buckets
from tierweave.training.optimizers import get_optimizer
from tierweave.training.optimizers.registry import cpu_update_route
from tierweave.core import Lane, ParameterRegion, ParallelMesh, Task, TaskContext, TaskGraph
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.runtime import Residency
from tierweave.training import (
    EngineConfig, InvocationDescription, OptimizerConfig, ParameterDescription, ParameterSpec,
    RankDescription, TrainingDescription, UpdateGraphBuilder, compile_training_preview,
)


def update_graph(*, optimizer="adamw", mixed=False, window=1, interleaved=False):
    keys = ("cpu", "next") if interleaved else ("cpu", "gpu") if mixed else ("cpu",)
    graph = TaskGraph()
    graph.add(Task("begin", Lane.COMPUTE, lambda _: None))
    graph.add(Task("pp", Lane.COMM, lambda _: None, ("begin",), communication_order=0))
    entries, buckets, backward, readers = {}, {}, {}, {}
    for key in keys:
        where = "device" if key == "gpu" else "cpu"
        spec = ParameterSpec(key, residency=Residency.STREAMED,
                             optimizer=OptimizerConfig(kind=optimizer), gradient_residency=where)
        entries[key] = SimpleNamespace(spec=spec, backing=SimpleNamespace(shape=(2, 3)))
        buckets[key] = BucketLayout(key, (key,), "local", 0, 0, "bfloat16", "streamed", 6,
                                    (ParameterRegion(key, 0, 6, (2, 3)),), gradient_residency=where)
        backward[key], readers[key] = f"ready/{key}", (f"reader/{key}",)
        graph.add(Task(backward[key], Lane.CPU if where == "cpu" else Lane.COMPUTE,
                       lambda _: None, ("begin",)))
        graph.add(Task(readers[key][0], Lane.CPU, lambda _: None, (backward[key],)))
    store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cuda"), entries=entries,
                            buckets=buckets)
    orders = {"statistics": 10}
    for index, key in enumerate(keys):
        orders[f"reduce/{key}"] = 2 * index + 1 if interleaved else index + 1
        orders[f"publish/{key}"] = 2 * index + 2 if interleaved else index + 20
    result = UpdateGraphBuilder(store, keys, keys,
        EngineConfig(optimizer_window=window, check_finite=not interleaved,
                     max_grad_norm=None if interleaved else 1.0), None, {}, 0,
        communication_orders=orders).build(graph, begin_id="begin", last_backward=backward,
                                            reader_releases=readers)
    return graph, result


class CpuUpdateGraphTests(unittest.TestCase):
    def prepared_graph(self, kind, *, installed):
        keys = ("first", "second", "third")
        config = OptimizerConfig(kind=kind)
        entries = {key: SimpleNamespace(spec=ParameterSpec(key, optimizer=config, gradient_residency="cpu"),
                                        backing=SimpleNamespace(shape=(2, 3))) for key in keys}
        store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"), entries=entries)
        buckets = describe_local_buckets(store, keys, {})
        work = plan_cpu_optimizer_work(buckets, 0, lambda _: config, target_bytes=48)
        self.assertEqual([group.keys for group in work], [keys[:2], keys[2:]])
        if installed:
            store._cpu_optimizer_work = work
        builder = UpdateGraphBuilder(store, keys, keys, EngineConfig(), None, {}, 0,
                                     cpu_optimizer_work=None if installed else work)
        graph = TaskGraph()
        graph.add(Task("ready", Lane.CPU, lambda _: None))

        def build():
            return builder.build(graph, begin_id="ready", last_backward=dict.fromkeys(keys, "ready"),
                                 reader_releases=dict.fromkeys(keys, ()))

        return store, graph, build

    def test_reused_cpu_work_requires_the_live_commit_once_per_kind_at_build(self):
        for kind in ("adamw", "muon"):
            algorithm = get_optimizer(OptimizerConfig(kind=kind))
            for installed in (True, False):
                with self.subTest(kind=kind, installed=installed):
                    _, graph, build = self.prepared_graph(kind, installed=installed)
                    with patch.object(algorithm, "apply_master_", wraps=algorithm.apply_master_):
                        with self.assertRaisesRegex(ValueError, "CPU optimizer work route changed"):
                            build()
                    self.assertEqual(tuple(graph.tasks), ("ready",))
                    with patch("tierweave.training.compilation.updates.cpu_update_route",
                               wraps=cpu_update_route) as resolve:
                        build()
                        resolve.assert_called_once_with(kind)
                    self.assertTrue(any("/optimizer_work/" in task for task in graph.tasks))

    def test_reused_cpu_work_cannot_bypass_compilation_or_changed_parameter_kinds(self):
        store, _, build = self.prepared_graph("adamw", installed=False)
        store._optimizer_compile_options = {}
        with patch("tierweave.training.compilation.updates.cpu_update_route", side_effect=AssertionError), \
             self.assertRaisesRegex(ValueError, "CPU optimizer work route changed"):
            build()
        store._optimizer_compile_options = None
        store.entries["second"].spec = ParameterSpec("second", optimizer=OptimizerConfig(kind="muon"),
                                                     gradient_residency="cpu")
        with self.assertRaisesRegex(ValueError, "CPU optimizer work route changed"):
            build()

    def test_cpu_adamw_and_its_statistics_need_no_gpu_optimizer_or_empty_dma(self):
        graph, _ = update_graph()
        self.assertEqual(graph.tasks["step0/reduce/cpu"].lane, Lane.CPU_COMM)
        self.assertEqual(graph.tasks["step0/optimizer_work/adamw/0/adamw_apply"].lane, Lane.CPU)
        self.assertNotIn("step0/device_statistics_host", graph.tasks)
        self.assertFalse(any("/transform_" in task for task in graph.tasks))
        self.assertFalse(any(task.lane in {Lane.H2D, Lane.D2H, Lane.AUX_COMPUTE}
                             for task in graph.tasks.values()))

    def test_cpu_dp_has_no_implicit_pp_completion_or_launch_dependency(self):
        graph, _ = update_graph()
        self.assertNotIn("pp", graph.effective_dependencies()["step0/reduce/cpu"])
        self.assertNotIn("pp", graph.launch_dependencies()["step0/reduce/cpu"])
        self.assertEqual(graph.communication_sequences()["device"], ("pp",))

    def test_mixed_gradient_statistics_move_only_device_summary_to_host(self):
        graph, result = update_graph(mixed=True, window=2)
        self.assertEqual(graph.tasks["step0/device_statistics_host"].lane, Lane.D2H)
        self.assertEqual(graph.tasks["step0/cpu_gradient_statistics"].lane, Lane.CPU)
        self.assertEqual(graph.tasks["step0/global_statistics"].lane, Lane.CPU_COMM)
        self.assertEqual(graph.tasks["step0/merge_gradient_statistics"].lane, Lane.CPU)
        self.assertNotIn("step0/global_gradient_scale", graph.tasks)
        self.assertNotIn("step0/gradient_scale_device", graph.tasks)
        self.assertNotIn("step0/normalized_gradient_statistics_host", graph.tasks)
        cpu_partial, gpu_partial = (result.local_statistics_ids[key] for key in ("cpu", "gpu"))
        self.assertEqual(graph.tasks[cpu_partial].dependencies, ("step0/reduce/cpu",))
        self.assertEqual(graph.tasks[gpu_partial].dependencies, ("step0/reduce/gpu",))
        self.assertEqual(graph.tasks[cpu_partial].lane, Lane.CPU)
        self.assertEqual(graph.tasks[gpu_partial].lane, Lane.AUX_COMPUTE)
        self.assertEqual(graph.tasks["step0/cpu_gradient_statistics"].dependencies, (cpu_partial,))
        self.assertEqual(graph.tasks["step0/gradient_statistics"].dependencies, (gpu_partial,))
        self.assertEqual(graph.tasks["step0/device_statistics_host"].dependencies, ("step0/gradient_statistics",))
        self.assertEqual(graph.tasks["step0/merge_gradient_statistics"].dependencies,
                         ("step0/cpu_gradient_statistics", "step0/device_statistics_host"))
        self.assertNotIn("step0/accept_gradients", graph.tasks["step0/optimizer/gpu/gradient_to_cpu"].dependencies)
        self.assertIn("step0/accept_gradients", graph.tasks["step0/optimizer/gpu/adamw_apply"].dependencies)
        self.assertIn("step0/accept_gradients", graph.tasks["step0/optimizer_work/adamw/0/adamw_apply"].dependencies)

    def test_rank_without_local_cpu_gradients_still_uses_global_cpu_statistics_domain(self):
        from test_updates import graph_fixture, settings

        for owner in (0, 1):
            for clipping in (None, 1.0):
                with self.subTest(owner=owner, clipping=clipping):
                    graph, store, backward, readers = graph_fixture(keys=("gpu",), owner=owner)
                    store.layout_plan = SimpleNamespace(bucket_ids=("gpu",), buckets=(
                        SimpleNamespace(gradient_residency="cpu"), SimpleNamespace(gradient_residency="device")))
                    store.device = SimpleNamespace(type="cuda")
                    communicator = SimpleNamespace(groups=SimpleNamespace(
                        resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None)))
                    seen = []

                    def merge(statistics, *, device, clipping):
                        seen.append((tuple(statistics), device))
                        return "summary"

                    with patch('tierweave.training.compilation.updates.merge_statistics', merge):
                        result = UpdateGraphBuilder(store, ("gpu",), ("gpu",), settings(clipping=clipping),
                            communicator, {"gpu": "dense_dp/0"}, 0).build(graph, begin_id="begin",
                                last_backward=backward, reader_releases=readers)
                        cpu_stats = graph.tasks["step0/cpu_gradient_statistics"]
                        self.assertEqual(cpu_stats.action(TaskContext(cpu_stats.id, {}, None)), "summary")
                    self.assertEqual(seen, [((), "cpu")])
                    self.assertEqual(graph.tasks[result.statistics_id].lane, Lane.CPU_COMM)
                    self.assertEqual("step0/device_statistics_host" in graph.tasks, owner == 0)
                    self.assertEqual("step0/merge_gradient_statistics" in graph.tasks, owner == 0)
                    calls = [call for call in result.manifest if call.group == "world"]
                    self.assertEqual([(call.operation, call.shape, call.dtype, call.domain) for call in calls],
                        [("all_reduce_sum", (2,), "float32", "cpu")] if clipping is not None else
                        [("all_reduce_max", (1,), "float32", "cpu")])
                    graph.validate()

    def test_muon_transfer_slots_retire_before_commit_and_old_reader_gates_apply(self):
        graph, _ = update_graph(optimizer="muon")
        prefix = "step0/optimizer_work/muon/0"
        self.assertEqual(graph.tasks[f"{prefix}/transform_load"].lane, Lane.H2D)
        self.assertEqual(graph.tasks[f"{prefix}/transform_compute"].lane, Lane.AUX_COMPUTE)
        self.assertEqual(graph.tasks[f"{prefix}/transform_copy"].lane, Lane.D2H)
        apply = graph.tasks[f"{prefix}/cpu_apply"]
        self.assertIn(f"{prefix}/transform_retire", apply.dependencies)
        self.assertIn("reader/cpu", apply.dependencies)

    def test_cross_bucket_batch_respects_interleaved_reduction_and_publication(self):
        graph, plan = update_graph(interleaved=True)
        self.assertEqual(graph.communication_sequences()["cpu"], (
            plan.reduction_ids["cpu"], plan.publication_ids["cpu"],
            plan.reduction_ids["next"], plan.publication_ids["next"]))
        for phase, key in enumerate(("cpu", "next")):
            apply = f"step0/optimizer_work/adamw/0/part{phase}/adamw_apply"
            self.assertIn(plan.reduction_ids[key], graph.tasks[apply].dependencies)
            self.assertIn(apply, graph.tasks[plan.publication_ids[key]].dependencies)
        graph.validate()

    def test_singleton_preview_accepts_legacy_cpu_gradient_without_group_setup(self):
        description = TrainingDescription(
            ParallelMesh(1, 1),
            (ParameterDescription(ParameterPlacement("weight", 0, "dense_dp/0", 0, (2, 3)),
                                  Residency.STREAMED, OptimizerConfig(kind="adamw"), "cpu"),),
            (RankDescription(0, (InvocationDescription("block", ("weight",)),)),), (),
        )
        result = compile_training_preview(description).to_dict()
        self.assertEqual(result["metadata"]["communication_scope"], "local-no-collectives")
        self.assertEqual(result["metadata"]["resources"][0]["compute_gradient_bytes"], 0)

    def test_pinned_budget_shrinks_only_muon_work_in_the_compiled_step(self):
        keys = tuple(f"w{i}" for i in range(10))
        description = TrainingDescription(ParallelMesh(1, 1), tuple(ParameterDescription(
            ParameterPlacement(key, 0, "dense_dp/0", 0, (128, 128)), Residency.STREAMED,
            OptimizerConfig(kind="muon" if i < 8 else "adamw", orthogonal_dtype="float32"), "cpu")
            for i, key in enumerate(keys)), (RankDescription(0, tuple(
                InvocationDescription(f"block{i}", (key,)) for i, key in enumerate(keys))),), ())
        for budget, muon_groups in ((8 << 20, 1), (1 << 20, 3)):
            result = compile_training_preview(description, max_pinned_bytes=budget).to_dict()
            resources = result["metadata"]["resources"][0]
            self.assertLessEqual(resources["compiler_required_staging_bytes"], budget)
            tasks = [task["id"] for task in result["ranks"][0]["tasks"]]
            self.assertEqual(sum(task.endswith("/cpu_prepare") for task in tasks), muon_groups)
            self.assertEqual(sum(task.endswith("/adamw_apply") for task in tasks), 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed; dependencies are never downloaded")
class CpuOptimizerNumericalTests(unittest.TestCase):
    def test_small_budget_executes_manual_registrations_and_reuses_slots_in_later_phase(self):
        import torch
        from tierweave.runtime import Executor, TorchBackend
        from tierweave.training import Microbatch, ParameterStore, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock

        store = ParameterStore("cpu", max_pinned_bytes=4096)
        self.addCleanup(store.close)
        calls = []
        for i in range(8):
            name = f"layer{i}"
            layer = torch.nn.Linear(8, 8, bias=False)
            config = OptimizerConfig(kind="muon", ns_steps=1, orthogonal_dtype="float32")
            store.register(ParameterSpec(name, dtype="float32", optimizer=config, gradient_residency="cpu"),
                           layer.weight.detach().clone())
            calls.append(Invocation(name, FunctionalBlock(layer, {"weight": name})))
        batch = Microbatch(torch.ones(1, 8), torch.zeros(1, 8))
        settings = EngineConfig(prefetch_depth=1, grad_transfer_window=1, optimizer_window=2)
        with TorchBackend("cpu", cpu_workers=1) as backend:
            engine = TrainingEngine(store, tuple(calls), Executor(backend), config=settings)
            standalone = store._buffer_slot_plan(settings.prefetch_depth, settings.optimizer_window,
                tuple(call.block.parameter_keys for call in calls), retained_keys=engine.retained_keys,
                grad_transfer_window=settings.grad_transfer_window)
            self.assertEqual(standalone.layouts, engine.slot_layouts())
            self.assertEqual(tuple(key for work in standalone.optimizer_work for key in work.keys),
                             store.bucket_order)
            self.assertEqual(tuple(key for work in engine._prepared_buffer_plan().optimizer_work for key in work.keys),
                             engine.parameter_order)
            partial = TaskGraph()
            partial.add(Task("ready", Lane.CPU, lambda ctx: None))
            subset = ("layer0", "layer4")
            updates = UpdateGraphBuilder(store, subset, subset, settings, None, {}, 0).build(
                partial, begin_id="ready", last_backward=dict.fromkeys(subset, "ready"),
                reader_releases=dict.fromkeys(subset, ()))
            self.assertEqual(set(updates.publication_ids), set(subset))
            engine.register_phase("narrow", config=EngineConfig(
                prefetch_depth=1, grad_transfer_window=1, optimizer_window=1))
            def loss(out, target):
                return (out - target).square().sum()
            for phase in ("default", "narrow"):
                compiled = engine.compile_step([batch], loss, phase=phase)
                self.assertGreater(sum(key.endswith("/cpu_prepare") for key in compiled.graph.tasks), 1)
                engine.train_step([batch], loss, phase=phase)
                store.weights.require_drained()
        self.assertTrue(all(entry.optimizer_step == 2 for entry in store.entries.values()))

    def test_cpu_adamw_fallback_preserves_noncontiguous_masters_and_large_steps(self):
        import torch
        from tierweave.training.optimizers.adamw import apply_cpu_adamw_

        config = OptimizerConfig(kind="adamw", lr=.03, weight_decay=.1)
        algorithm = get_optimizer(config)
        for transpose, step in ((True, 2), (False, 2**24 + 1)):
            with self.subTest(transpose=transpose, step=step):
                storage = torch.arange(12, dtype=torch.float32).view(3, 4)
                master = storage.T if transpose else storage
                gradient = (master.sin() + .03).bfloat16()
                state = algorithm.initial_state(master, config)
                state["first_moment"].fill_(.1)
                state["second_moment"].fill_(.4)
                expected = master.clone()
                direction, expected_state = algorithm.update_direction(gradient.float() * .25, state, config, step)
                algorithm.apply_master_(expected, direction, config)
                with patch.object(torch, "_fused_adamw_", side_effect=AssertionError("unsafe geometry or step")):
                    apply_cpu_adamw_([(master, gradient, state, config, step)], .25,
                                     algorithm=algorithm, builtin=True, prepare=transpose)
                torch.testing.assert_close(master, expected)
                torch.testing.assert_close(state, expected_state)

    def test_split_muon_preserves_complete_shapes_nesterov_and_configured_precision(self):
        import torch

        for shape in ((5, 3), (3, 5), (2, 5, 3)):
            for dtype in ("float32", "bfloat16"):
                for nesterov in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, nesterov=nesterov):
                        config = OptimizerConfig(momentum=0.7, ns_steps=2, nesterov=nesterov,
                                                 orthogonal_dtype=dtype)
                        gradient = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 13 - 0.8
                        momentum = torch.full(shape, 0.125)
                        before_grad, before_momentum = gradient.clone(), momentum.clone()
                        state = momentum * config.momentum + gradient * (1 - config.momentum)
                        expected = gradient * (1 - config.momentum) + state * config.momentum if nesterov else state
                        transpose = shape[-2] > shape[-1]
                        expected = expected.transpose(-2, -1) if transpose else expected
                        scale = expected.abs().amax(dim=(-2, -1), keepdim=True)
                        expected = expected / torch.where(scale > 0, scale, torch.ones_like(scale))
                        expected = expected / expected.norm(dim=(-2, -1), keepdim=True).clamp_min(config.eps)
                        expected = expected.to(getattr(torch, dtype))
                        for _ in range(config.ns_steps):
                            gram = expected @ expected.transpose(-2, -1)
                            expected = 3.4445 * expected + (-4.775 * gram + 2.0315 * (gram @ gram)) @ expected
                        expected = expected.transpose(-2, -1) if transpose else expected
                        expected = expected.float() * math.sqrt(max(1.0, shape[-2] / shape[-1]))
                        algorithm = get_optimizer(config)
                        prepared, actual_state = algorithm.prepare(gradient, {"momentum": momentum}, config, 1)
                        self.assertEqual(tuple(prepared.shape), shape)
                        self.assertEqual(prepared.dtype, getattr(torch, dtype))
                        torch.testing.assert_close(actual_state["momentum"], state)
                        torch.testing.assert_close(algorithm.finish(prepared, config, 1), expected)
                        torch.testing.assert_close(gradient, before_grad)
                        torch.testing.assert_close(momentum, before_momentum)

    def test_cpu_accumulation_adamw_and_publication_match_reference(self):
        import torch
        from tierweave.training import ParameterStore

        config = OptimizerConfig(kind="adamw", lr=0.03, weight_decay=0.1, beta1=0.8, beta2=0.95)
        initial = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])
        contributions = (torch.full_like(initial, 0.03).to(torch.bfloat16),
                         torch.full_like(initial, -0.01), None)
        store = ParameterStore("cpu", max_pinned_bytes=4096)
        store.register(ParameterSpec("weight", residency=Residency.STREAMED,
                                     optimizer=config, gradient_residency="cpu"), initial)
        store.configure_slots(1, 1, invocation_keys=(("weight",),), grad_transfer_window=1)
        ctx = TaskContext("test", {}, None)
        store.begin_step(0)
        expected_gradient = torch.zeros_like(initial)
        for contribution in contributions:
            lease = store.reserve_gradient_transfer(("weight",), 0)
            transfer = store.copy_gradients_to_cpu({"weight": contribution}, lease, ctx)
            store.accumulate_cpu_gradients(transfer)
            self.assertTrue(lease.host.released)
            if contribution is not None:
                expected_gradient.add_(contribution.float())
        torch.testing.assert_close(store.gradient("weight"), expected_gradient)
        reference = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.AdamW([reference], lr=config.lr, weight_decay=config.weight_decay,
                                      betas=(config.beta1, config.beta2), eps=config.eps)
        reference.grad = expected_gradient
        optimizer.step()
        torch.testing.assert_close(store.entries["weight"].master, initial)
        store.apply_cpu_adamw("weight", 0, 1., ctx)
        store.prepare_cpu_publication("weight", 1)
        store.commit_cpu_publication("weight", 1)
        torch.testing.assert_close(store.entries["weight"].master, reference)
        torch.testing.assert_close(store.entries["weight"].backing, reference.detach().to(torch.bfloat16))
        self.assertEqual(store.pool.active_leases, 0)
        store.close()


if __name__ == "__main__":
    unittest.main()
