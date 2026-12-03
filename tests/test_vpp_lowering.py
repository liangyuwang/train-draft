"""Virtual chunks share rank-wide offload windows and step ownership."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.training.adapters.contracts import BlockCommunication, Invocation
from tierweave.core import FusedOpContract, Lane, Task, TaskGraph
from tierweave.training import ParameterSpec
from tierweave.training.compilation.blocks import FunctionalStageLowerer
from tierweave.training.compilation.bindings import StepBindings


def ancestors(graph, key):
    dependencies = graph.effective_dependencies()
    result, pending = set(), list(dependencies[key])
    while pending:
        predecessor = pending.pop()
        if predecessor not in result:
            result.add(predecessor)
            pending.extend(dependencies[predecessor])
    return result


def lower_chunks(*, window=1, loss=False, dynamic=False, communicating=False, setup_coordinator=False):
    entries = {
        key: SimpleNamespace(spec=ParameterSpec(key, gradient_residency=residency))
        for key, residency in (("a", "cpu"), ("b", "device"), ("c", "cpu"), ("d", "device"))
    }
    store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"), entries=entries)
    communication = None if not communicating else BlockCommunication(
        FusedOpContract("module.forward", "module", "shape=2x2"),
        FusedOpContract("module.backward", "module", "shape=2x2"),
        forward_resources={"nic": 1}, backward_resources={"nic": 1},
    )
    calls = tuple(Invocation(key, SimpleNamespace(parameter_keys=(key,), activation_policy=policy),
                             communication=communication)
                  for key, policy in (("a", "retain"), ("b", "recompute"),
                                      ("c", "recompute"), ("d", "retain")))
    batches = (SimpleNamespace(input=object(), target=object()),) * 2
    lowerer = FunctionalStageLowerer(
        store, calls, batches, version=0, prefetch_depth=window,
        loss_fn=(lambda *_: None) if loss else None, retained_keys=("a", "d"),
        grad_transfer_window=window, capture_external_stream=False, dynamic_step=dynamic,
        chunks={0: calls[:2], 2: calls[2:]},
    )
    graph = TaskGraph()
    if setup_coordinator:
        lowerer.setup(graph)
    for child in lowerer.chunk_lowerers.values():
        child.setup(graph)
    previous = lowerer.begin_id
    # A single physical execution sequence interleaves the two chunk contexts.
    operations = ((0, 0, "f"), (2, 0, "f"), (2, 0, "b"), (0, 1, "f"),
                  (0, 0, "b"), (2, 1, "f"), (2, 1, "b"), (0, 1, "b"))
    for stage, microbatch, phase in operations:
        child = lowerer.chunk_lowerers[stage]
        task_id = f"pipeline.stage{stage}.mb{microbatch}.{phase}"
        source = task_id + ".input"
        graph.add(Task(source, Lane.COMPUTE, lambda _: None, (previous,)))
        if phase == "f":
            child.forward(graph, task_id, microbatch, source, (previous,))
        else:
            child.backward(graph, task_id, microbatch, source, (previous,))
        previous = task_id
    graph.validate()
    return lowerer, graph


class VirtualChunkLoweringTests(unittest.TestCase):
    def test_one_step_initialization_and_one_retained_cache_per_physical_rank(self):
        lowerer, graph = lower_chunks()
        self.assertEqual([key for key in graph.tasks if key.endswith("/begin")], ["step0/begin"])
        self.assertEqual([key for key in graph.tasks if key.endswith("retained_weights/load")],
                         ["step0/retained_weights/load"])
        self.assertEqual([key for key in graph.tasks if key.endswith("retained_weights/release")],
                         ["step0/retained_weights/release"])
        begins = []
        lowerer.store.begin_step = begins.append
        graph.tasks[lowerer.begin_id].action(None)
        self.assertEqual(begins, [0])
        self.assertEqual(set(lowerer.retirement_ids), {(0, 0), (0, 1), (2, 0), (2, 1)})

    def test_prefetch_window_is_shared_across_chunks(self):
        for window in (1, 2):
            with self.subTest(window=window):
                lowerer, graph = lower_chunks(window=window)
                # Chunk 0 forward creates two operations before chunk 2.
                expected = ("step0/chunk0/mb0/f1/release" if window == 1
                            else "step0/chunk0/mb0/f0/input_release")
                self.assertIn(expected, graph.tasks["step0/chunk2/mb0/f0/stage"].dependencies)
                self.assertIs(lowerer.rank_context,
                              lowerer.chunk_lowerers[2].rank_context)

    def test_cpu_gradient_admission_is_shared_and_updates_wait_for_final_add(self):
        for window in (1, 2):
            with self.subTest(window=window):
                lowerer, graph = lower_chunks(window=window)
                # CPU-gradient backwards occur in chunk order 2,0,2,0.
                releases = lowerer.rank_context.gradient_releases
                self.assertEqual(len(releases), 4)
                reserve = ("step0/chunk0/mb0/b0/gradient_reserve" if window == 1
                           else "step0/chunk2/mb1/b0/gradient_reserve")
                self.assertIn(releases[0], graph.tasks[reserve].dependencies)
                self.assertEqual(lowerer.last_backward["a"], "step0/chunk0/mb1/b0/gradient_accumulate")
                self.assertEqual(lowerer.last_backward["c"], "step0/chunk2/mb1/b0/gradient_accumulate")
                self.assertIn("step0/chunk0/mb0/b0/gradient_accumulate",
                              ancestors(graph, lowerer.last_backward["a"]))
                self.assertIn("step0/chunk2/mb0/b0/gradient_accumulate",
                              ancestors(graph, lowerer.last_backward["c"]))

    def test_retained_cache_waits_for_readers_from_every_chunk_and_microbatch(self):
        lowerer, graph = lower_chunks(window=2)
        dependencies = ancestors(graph, "step0/retained_weights/release")
        for stage, index in ((0, 0), (2, 1)):
            for microbatch in range(2):
                self.assertIn(f"step0/chunk{stage}/mb{microbatch}/b{index}/release", dependencies)
        for retired in lowerer.retirement_ids.values():
            self.assertIn(retired, lowerer.cleanup)
        self.assertIn("step0/retained_weights/release", lowerer.cleanup)

    def test_only_last_local_chunk_stages_loss_targets_in_static_and_cached_plans(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                lowerer, graph = lower_chunks(loss=True, dynamic=dynamic)
                self.assertFalse(lowerer.chunk_lowerers[0].has_loss)
                self.assertTrue(lowerer.chunk_lowerers[2].has_loss)
                self.assertFalse(any("chunk0/" in key and "/target" in key for key in graph.tasks))
                self.assertEqual(sum(key.endswith("/target_stage") for key in graph.tasks), 2)

    def test_context_owns_rank_state_and_chunk_records_remain_independent(self):
        lowerer, graph = lower_chunks(loss=True)
        left, right = lowerer.chunk_lowerers.values()
        self.assertIs(left.rank_context, lowerer.rank_context)
        self.assertIs(right.rank_context, lowerer.rank_context)
        self.assertIs(lowerer.rank_context.graph, graph)
        self.assertIs(lowerer.last_backward, lowerer.rank_context.last_backward)
        self.assertIs(lowerer.retirement_ids, lowerer.rank_context.retirement_ids)
        self.assertIsNot(left._records, right._records)
        self.assertIsNot(left._targets, right._targets)
        self.assertIsNot(left.retirement_ids, right.retirement_ids)
        self.assertFalse(left._targets)
        self.assertEqual(set(right._targets), {0, 1})
        # A view does not allocate and then alias any shared rank collections.
        for child in (left, right):
            for name in ("last_backward", "reader_releases", "cleanup", "operation_releases",
                         "gradient_releases", "phase_tasks", "retained_load", "graph"):
                self.assertNotIn(name, vars(child))
            self.assertNotIn("_coordinator", vars(child))

    def test_cached_views_read_fresh_versions_and_targets_from_the_same_binding(self):
        lowerer, graph = lower_chunks(loss=True, dynamic=True)
        began, staged = [], []
        lowerer.store.begin_step = began.append
        lowerer.store.stage_weights = lambda keys, version: staged.append((keys, version))
        initial_target = lowerer.rank_context.batches
        torch_stub = SimpleNamespace(Tensor=type("Tensor", (), {}))
        for version in (3, 9):
            targets = (object(), object())
            bindings = StepBindings(version, tuple(SimpleNamespace(input=object(), target=value)
                                                     for value in targets), lambda *_: None, 0.5)
            context = SimpleNamespace(bindings=bindings)
            graph.tasks[lowerer.begin_id].action(context)
            for stage in (0, 2):
                graph.tasks[f"step0/chunk{stage}/mb0/f0/stage"].action(context)
            with patch.dict("sys.modules", {"torch": torch_stub}):
                for microbatch, target in enumerate(targets):
                    self.assertIs(graph.tasks[f"step0/chunk2/mb{microbatch}/target_stage"].action(context), target)
        self.assertEqual(began, [3, 9])
        self.assertEqual(staged, [(("a",), 3), (("c",), 3), (("a",), 9), (("c",), 9)])
        self.assertEqual(initial_target, ())
        self.assertIsNone(lowerer.rank_context.loss_fn)

    def test_chunk_setup_rejects_another_graph_without_initializing_store_twice(self):
        lowerer, _ = lower_chunks()
        child = lowerer.chunk_lowerers[0]
        with self.assertRaisesRegex(RuntimeError, "compiled twice"):
            child.setup(TaskGraph())
        with self.assertRaisesRegex(ValueError, "chunk_lowerers"):
            lowerer.forward(lowerer.graph, "invalid", 0, "input", ())

    def test_rank_setup_and_chunk_setup_share_one_initialization(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                _, expected = lower_chunks(loss=True, dynamic=dynamic)
                lowerer, actual = lower_chunks(loss=True, dynamic=dynamic, setup_coordinator=True)
                self.assertEqual(actual.execution_signature(), expected.execution_signature())
                self.assertEqual([key for key in actual.tasks if key.endswith("/begin")], [lowerer.begin_id])
                with self.assertRaisesRegex(RuntimeError, "compiled twice"):
                    lowerer.setup(actual)

    def test_rank_facade_rejects_ambiguous_virtual_stage_operations(self):
        lowerer, graph = lower_chunks()
        for invoke in (
            lambda: lowerer.input(graph, "input", 0, ()),
            lambda: lowerer.forward(graph, "forward", 0, "input", ()),
            lambda: lowerer.loss_gradient(graph, "loss", 0, "forward"),
            lambda: lowerer.backward(graph, "backward", 0, "gradient", ()),
        ):
            with self.assertRaisesRegex(ValueError, "chunk_lowerers"):
                invoke()

    def test_module_protocols_bind_to_their_actual_chunk_tasks(self):
        lowerer, graph = lower_chunks(communicating=True)
        orders = {(0, microbatch, call.id, phase): index
                  for index, (microbatch, call, phase) in enumerate(
                      (microbatch, call, phase) for microbatch in range(2)
                      for call in lowerer.invocations for phase in ("forward", "backward"))}
        manifest = lowerer.bind_communication(graph, orders)
        self.assertEqual(len(manifest), 16)
        for key, order in orders.items():
            _, microbatch, invocation, phase = key
            chunk = 0 if invocation in ("a", "b") else 2
            index = 0 if invocation in ("a", "c") else 1
            task = graph.tasks[f"step0/chunk{chunk}/mb{microbatch}/{phase[0]}{index}"]
            self.assertEqual(task.communication_order, order)
            self.assertEqual(task.resources, {"nic": 1})
            self.assertIn(repr(invocation), task.fused.signature)

    def test_invalid_partitions_and_cross_chunk_parameter_sharing_fail_early(self):
        calls = tuple(Invocation(key, SimpleNamespace(parameter_keys=(key,))) for key in ("a", "b"))
        store = SimpleNamespace(rank=0, entries={"a": object(), "b": object()})
        for chunks in ({}, {0: calls[:1]}, {0: calls, 2: calls}, {False: calls},
                       {0: (), 2: calls}, {0: calls[::-1]}):
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                FunctionalStageLowerer(store, calls, (object(),), version=0, prefetch_depth=1,
                                       loss_fn=None, chunks=chunks)
        tied = (calls[0], Invocation("other", SimpleNamespace(parameter_keys=("a",))))
        with self.assertRaisesRegex(ValueError, "Shared parameters"):
            FunctionalStageLowerer(store, tied, (object(),), version=0, prefetch_depth=1,
                                   loss_fn=None, chunks={0: tied[:1], 2: tied[1:]})


if __name__ == "__main__":
    unittest.main()
