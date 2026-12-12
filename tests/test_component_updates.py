"""Commit fences and placement-specific lowering without a tensor runtime."""
from types import SimpleNamespace
import unittest

from tierweave.core import Lane, Task, TaskGraph
from tierweave.training import EngineConfig, OptimizerConfig, ParameterSpec, UpdateGraphBuilder


def ancestors(graph, task):
    dependencies = graph.effective_dependencies()
    found, pending = set(), list(dependencies[task])
    while pending:
        dependency = pending.pop()
        if dependency not in found:
            found.add(dependency)
            pending.extend(dependencies[dependency])
    return found


def component_graph(master, state, gradient, dtype="float32", *, owner=0, finite=True):
    graph = TaskGraph()
    graph.add(Task("begin", Lane.COMPUTE, lambda _: None))
    graph.add(Task("version_fence", Lane.CPU, lambda _: None, ("begin",)))
    entries, backwards, readers = {}, {}, {}
    for key in ("a", "b"):
        spec = ParameterSpec(key, owner_rank=owner, optimizer=OptimizerConfig(kind="adamw"),
            master_weight_residency=master, optimizer_state_residency=state,
            gradient_residency=gradient, grad_storage_dtype=dtype)
        entries[key] = SimpleNamespace(spec=spec, backing=SimpleNamespace(shape=(2, 3)))
        backwards[key], readers[key] = f"backward/{key}", (f"release/{key}",)
        graph.add(Task(backwards[key], Lane.COMPUTE, lambda _: None, ("begin",)))
        graph.add(Task(readers[key][0], Lane.CPU, lambda _: None, (backwards[key],)))
    store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cuda"), entries=entries)
    communicator = SimpleNamespace(groups=SimpleNamespace(
        resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None)))
    result = UpdateGraphBuilder(store, tuple(entries), tuple(entries),
        EngineConfig(optimizer_window=1, check_finite=finite), communicator,
        {key: "replicas" for key in entries}, 0).build(graph, begin_id="begin",
            last_backward=backwards, reader_releases=readers, commit_dependencies=("version_fence",))
    return graph, result, store


class ComponentUpdateGraphTests(unittest.TestCase):
    def test_cpu_master_and_moments_copy_only_owner_gradients_and_reuse_the_window(self):
        for gradient in ("cpu", "device"):
            for owner in (0, 1):
                with self.subTest(gradient=gradient, owner=owner):
                    graph, plan, _ = component_graph("cpu", "cpu", gradient, owner=owner)
                    for key in ("a", "b"):
                        copy = f"step0/optimizer/{key}/gradient_to_cpu"
                        apply = ("step0/optimizer_work/adamw/0/adamw_apply" if gradient == "cpu"
                                 else f"step0/optimizer/{key}/adamw_apply")
                        self.assertEqual(copy in graph.tasks, owner == 0 and gradient == "device")
                        self.assertEqual(apply in graph.tasks, owner == 0)
                        if owner == 0:
                            deps = ancestors(graph, apply)
                            self.assertTrue({f"release/{key}", "version_fence", plan.acceptance_id,
                                             plan.reduction_ids[key]} <= deps)
                            self.assertIn(apply, ancestors(graph, plan.publication_ids[key]))
                            self.assertEqual(graph.tasks[apply].lane, Lane.CPU)
                            if gradient == "device":
                                self.assertIn(copy, deps)
                                self.assertEqual(graph.tasks[copy].lane, Lane.D2H)
                                self.assertIn(plan.reduction_ids[key], ancestors(graph, copy))
                            if key == "b" and gradient == "device":
                                self.assertIn(plan.commits[0], ancestors(graph, copy))
                    graph.validate()

    def test_every_authoritative_device_commit_waits_for_global_acceptance_and_readers(self):
        for master, state in (("device", "cpu"), ("cpu", "device"), ("device", "device")):
            for gradient, dtype in (("cpu", "float32"), ("device", "float32"), ("device", "bfloat16")):
                with self.subTest(master=master, state=state, gradient=gradient, dtype=dtype):
                    graph, result, _ = component_graph(master, state, gradient, dtype)
                    for key in ("a", "b"):
                        prefix = f"step0/optimizer/{key}/component_"
                        dependencies = ancestors(graph, prefix + "device_commit")
                        self.assertIn(result.acceptance_id, dependencies)
                        self.assertIn(f"release/{key}", dependencies)
                        self.assertIn("version_fence", dependencies)
                        self.assertIn(result.reduction_ids[key], dependencies)
                        self.assertEqual(graph.tasks[prefix + "device_commit"].lane, Lane.AUX_COMPUTE)
                        if master == state == gradient == "device":
                            self.assertNotIn(prefix + "copy", graph.tasks)
                            self.assertIn(prefix + "device_commit", ancestors(graph, prefix + "apply"))
                        else:
                            self.assertIn(prefix + "copy", ancestors(graph, prefix + "apply"))
                        self.assertIn(prefix + "apply", ancestors(graph, result.publication_ids[key]))
                        self.assertNotIn(f"step0/optimizer/{key}/cpu_prepare", graph.tasks)
                    self.assertIn(result.commits[0],
                                  ancestors(graph, "step0/optimizer/b/component_stage"))
                    graph.validate()

    def test_replica_never_updates_owner_components_and_uses_matching_wire_dtype(self):
        for gradient, dtype in (("cpu", "float32"), ("device", "float32"), ("device", "bfloat16")):
            with self.subTest(gradient=gradient, dtype=dtype):
                graph, result, _ = component_graph("device", "device", gradient, dtype, owner=1)
                self.assertFalse(any("/optimizer/" in task for task in graph.tasks))
                for call in result.manifest:
                    if call.operation == "reduce":
                        self.assertEqual(call.dtype, dtype)
                        self.assertEqual(call.domain, "cpu" if gradient == "cpu" else "device")
                        self.assertEqual(call.root, 1)
                for publication in result.publication_ids.values():
                    self.assertIn(result.acceptance_id, ancestors(graph, publication))

    def test_disabled_finite_check_keeps_reader_and_version_fences(self):
        graph, result, _ = component_graph("device", "device", "device", finite=False)
        self.assertIsNone(result.acceptance_id)
        dependencies = ancestors(graph, "step0/optimizer/a/component_device_commit")
        self.assertIn("release/a", dependencies)
        self.assertIn("version_fence", dependencies)

    def test_stage_passes_accepted_clip_coefficient_to_the_correct_bucket(self):
        graph, result, store = component_graph("device", "device", "device", "bfloat16")
        calls = []
        store.stage_component_update = lambda key, coefficient: calls.append((key, coefficient))
        context = SimpleNamespace(get=lambda name: 0.25 if name == result.acceptance_id else None)
        for key in ("a", "b"):
            graph.tasks[f"step0/optimizer/{key}/component_stage"].action(context)
        self.assertEqual(calls, [("a", 0.25), ("b", 0.25)])


if __name__ == "__main__":
    unittest.main()
