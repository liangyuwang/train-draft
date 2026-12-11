"""Reusable-template binding regressions; definitions only in source-only runs."""
from contextlib import nullcontext
import gc
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from tierweave.core import Lane, StepContext, Task, TaskContext, TaskGraph, TaskValue
from tierweave.runtime import Executor, Residency, ThreadBackend
from tierweave.training import ParameterSpec, UpdateGraphBuilder
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.compilation.blocks import FunctionalStageLowerer
from tierweave.training.compilation.bindings import StepBindings, bind_step_graph
from tierweave.training.pipeline.common import communication_retirement_tasks


class Payload:
    pass


def context(task, values=None, backend=None):
    return TaskContext(task, values or {}, backend)


class StepBindingsTests(unittest.TestCase):
    def test_custom_context_lookup_runs_for_communication_retirement(self):
        class Bindings:
            def __init__(self):
                self.reads = 0
                self.context = StepContext(0, "training")

            @property
            def step_context(self):
                self.reads += 1
                return self.context

        graph = TaskGraph()
        graph.add(Task("broadcast", Lane.CPU_COMM, lambda ctx: None, communication_order=0))
        joins = communication_retirement_tasks(graph, "phase")
        graph.add(Task("result", Lane.CPU, lambda ctx: ctx.bindings.reads, joins))
        bindings = Bindings()
        with ThreadBackend(workers=1) as backend:
            result = Executor(backend).run(graph.bind(bindings), outputs=("result",))
        self.assertEqual(result.outputs["result"], 3)

    def test_logical_join_validates_custom_step_context(self):
        graph = TaskGraph()
        graph.add(Task("join", Lane.CPU, TaskValue()))
        with ThreadBackend() as backend, self.assertRaisesRegex(TypeError, "StepContext"):
            Executor(backend).run(graph.bind(SimpleNamespace(step_context=7)))

    def test_static_step_context_validation_uses_the_actual_type(self):
        class PretendContext:
            step_index = 0

            @property
            def __class__(self):
                raise AssertionError("context validation invoked a custom attribute")

        with self.assertRaisesRegex(TypeError, "StepContext"):
            StepBindings(0, (), None, 1.0, step_context=PretendContext())

        class CustomContext(StepContext):
            pass

        context = CustomContext(0, "training")
        self.assertIs(StepBindings(0, (), None, 1.0, step_context=context).step_context, context)

    def test_only_standard_step_bindings_elide_the_join_submission(self):
        class CustomBindings(StepBindings):
            pass

        graph = TaskGraph()
        graph.add(Task("join", Lane.CPU, TaskValue()))
        with ThreadBackend() as backend:
            executor = Executor(backend)
            for kind, submissions in ((StepBindings, 0), (CustomBindings, 1), (StepBindings, 0)):
                bindings = kind(0, (), None, 1.0, step_context=StepContext(0, "training"))
                with self.subTest(kind=kind), patch.object(backend._pool, "submit", wraps=backend._pool.submit) as submit:
                    result = executor.run(bind_step_graph(graph, bindings), outputs=("join",))
                    self.assertIsNone(result.outputs["join"])
                    self.assertEqual(submit.call_count, submissions)

    def test_binding_changes_only_actions_and_preserves_context_completion_tracking(self):
        marker = object()

        def action(ctx):
            ctx.retain(marker)
            ctx.track_work(marker)
            return ctx.bindings.version, ctx.bindings.batches[0], ctx.bindings.loss_scale

        template = TaskGraph()
        template.add(Task("step/read", Lane.CPU, action))
        template.validate()
        signature = template.execution_signature()
        for version, batch, scale in ((3, object(), 0.5), (4, object(), 0.25)):
            bound = bind_step_graph(template, StepBindings(version, (batch,), None, scale))
            ctx = context("step/read")
            self.assertEqual(bound.tasks[ctx.task_id].action(ctx), (version, batch, scale))
            self.assertEqual(ctx.retained, [marker])
            self.assertEqual(ctx.works, [marker])
            self.assertEqual(bound.execution_signature(), signature)
            self.assertIs(template.tasks[ctx.task_id].action, action)
        with self.assertRaisesRegex(ValueError, "already bound"):
            bind_step_graph(bound, StepBindings(5, (), None, 1.0))

    def test_template_does_not_retain_a_completed_steps_data(self):
        template = TaskGraph()
        template.add(Task("step/read", Lane.CPU, lambda ctx: ctx.bindings.batches))
        payload = Payload()
        reference = weakref.ref(payload)
        bound = bind_step_graph(template, StepBindings(0, (payload,), None, 1.0))
        del payload
        self.assertIsNotNone(reference())
        del bound
        gc.collect()
        self.assertIsNone(reference())


class DynamicLoweringTests(unittest.TestCase):
    def lower(self, *, dynamic=True, loss_fn=None, batches=None):
        store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cuda"), entries={
            "weight": SimpleNamespace(spec=ParameterSpec("weight", gradient_residency="cpu"))},
            begin_step=Mock(), stage_weights=Mock(), stage_retained_weights=Mock(),
            reserve_gradient_transfer=Mock())
        block = SimpleNamespace(parameter_keys=("weight",), activation_policy="retain", forward=Mock())
        lowerer = FunctionalStageLowerer(store, (Invocation("block", block),),
            batches or (SimpleNamespace(input=Payload(), target=Payload()),), version=0,
            prefetch_depth=1, loss_fn=loss_fn, prefix="step", dynamic_step=dynamic,
            capture_external_stream=dynamic, retained_keys=("weight",))
        graph = TaskGraph()
        # A dynamic compiler must not import torch to record an old stream event.
        with patch.dict("sys.modules", {"torch": None}):
            lowerer.setup(graph)
        lowerer.input(graph, "input", 0, ())
        lowerer.forward(graph, "forward", 0, "input", ())
        if loss_fn is not None:
            lowerer.loss_gradient(graph, "loss_gradient", 0, "forward")
        graph.add(Task("gradient", Lane.COMPUTE, lambda ctx: None, ("forward",)))
        lowerer.backward(graph, "backward", 0, "gradient", ())
        graph.validate()
        return lowerer, graph, store, block

    def test_template_uses_current_version_event_and_transfer_payloads(self):
        initial_input, initial_target, initial_loss = Payload(), Payload(), lambda *_: None
        references = tuple(weakref.ref(value) for value in (initial_input, initial_target, initial_loss))
        lowerer, template, store, block = self.lower(loss_fn=initial_loss,
            batches=(SimpleNamespace(input=initial_input, target=initial_target),))
        del initial_input, initial_target, initial_loss
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(lowerer.batches, ())
        self.assertIsNone(lowerer.loss_fn)
        with self.assertRaisesRegex(RuntimeError, "per-step bindings"):
            template.tasks["step/begin"].action(context("step/begin"))

        stream = SimpleNamespace(wait_event=Mock())
        backend = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda _: stream)))
        fake_torch = SimpleNamespace(Tensor=type("Tensor", (), {}))
        for version in (7, 8):
            batch = SimpleNamespace(input=Payload(), target=Payload())
            event = object()
            graph = bind_step_graph(template, StepBindings(version, (batch,), lambda *_: None, 1.0, event))
            graph.tasks["step/begin"].action(context("step/begin", backend=backend))
            store.begin_step.assert_called_with(version)
            stream.wait_event.assert_called_with(event)
            for task, method, args in (
                ("step/retained_weights/stage", store.stage_retained_weights, (version,)),
                ("step/mb0/f0/stage", store.stage_weights, (("weight",), version)),
                ("step/mb0/b0/gradient_reserve", store.reserve_gradient_transfer, (("weight",), version)),
            ):
                graph.tasks[task].action(context(task))
                method.assert_called_with(*args)
            with patch.dict("sys.modules", {"torch": fake_torch}):
                for field in ("input", "target"):
                    task = f"step/mb0/{field}_stage"
                    self.assertIs(graph.tasks[task].action(context(task)), getattr(batch, field))
            graph.tasks["step/mb0/f0"].action(context("step/mb0/f0", {"input": batch.input,
                                                                              "step/mb0/f0/load": "lease"}))
            block.forward.assert_called_with(batch.input, "lease", version)

    def test_ordinary_compile_keeps_its_explicit_version_without_bindings(self):
        _, graph, store, _ = self.lower(dynamic=False)
        graph.tasks["step/begin"].action(context("step/begin"))
        store.begin_step.assert_called_once_with(0)

    def test_loss_action_uses_each_steps_callable_and_scale(self):
        class Scalar:
            def __init__(self, value):
                self.value = value

            def numel(self):
                return 1

            def __mul__(self, scale):
                return Scalar(self.value * scale)

            def detach(self):
                return self

        _, template, _, _ = self.lower(loss_fn=lambda *_: None)
        activation = Mock()
        activation.detach.return_value = activation
        activation.requires_grad_.return_value = activation
        fake_torch = SimpleNamespace(Tensor=Scalar, enable_grad=nullcontext,
            autograd=SimpleNamespace(grad=lambda scaled, _: (scaled.value,)))
        for version, value, scale in ((0, 2.0, 0.5), (1, 8.0, 0.25)):
            target, loss_fn = object(), Mock(return_value=Scalar(value))
            bound = bind_step_graph(template, StepBindings(version, (), loss_fn, scale))
            with patch.dict("sys.modules", {"torch": fake_torch}):
                gradient, loss = bound.tasks["step/mb0/loss"].action(context("step/mb0/loss",
                    {"forward": activation, "step/mb0/target": target}))
            loss_fn.assert_called_once_with(activation, target)
            self.assertEqual((gradient, loss.value), (value * scale, value * scale))


class DynamicPublicationTests(unittest.TestCase):
    def test_all_publication_routes_use_current_step_version(self):
        for cpu, residency, owner, distributed in (
            (False, Residency.STREAMED, 0, False),
            (False, Residency.RESIDENT, 0, False),
            (False, Residency.RESIDENT, 0, True),
            (False, Residency.RESIDENT, 1, True),
            (True, Residency.STREAMED, 0, False),
            (True, Residency.RESIDENT, 0, False),
        ):
            with self.subTest(cpu=cpu, residency=residency, owner=owner, distributed=distributed):
                methods = {name: Mock() for name in (
                    "prepare_cpu_publication", "stage_cpu_publication", "commit_cpu_publication",
                    "commit_local_bucket_publication", "publication_stage_bucket",
                    "commit_owner_bucket_publication", "copy_bucket_publication_to_cpu")}
                store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"), entries={
                    "w": SimpleNamespace(spec=ParameterSpec("w", owner_rank=owner, residency=residency,
                        gradient_residency="cpu" if cpu else "device"), backing=SimpleNamespace(shape=(2, 2)))},
                    bucket_backing=lambda _: "backing", **methods)
                communicator = (SimpleNamespace(groups=SimpleNamespace(
                    resolve=lambda _: (SimpleNamespace(ranks=(0, 1)), None))) if distributed else None)
                graph = TaskGraph()
                graph.add(Task("begin", Lane.CPU, lambda _: None))
                config = SimpleNamespace(optimizer_window=1, check_finite=False, max_grad_norm=None)
                UpdateGraphBuilder(store, ("w",), ("w",), config, communicator, {"w": "dp"}, 0,
                    prefix="step", dynamic_step=True).build(graph, begin_id="begin", last_backward={"w": "begin"},
                    reader_releases={"w": ("begin",)})
                bound = bind_step_graph(graph, StepBindings(12, (), None, 1.0))
                for suffix in ("cpu_broadcast", "cpu_stage", "stage", "commit", "copy"):
                    task = f"step/publish/w/{suffix}"
                    if task not in bound.tasks or (suffix == "commit" and owner == 1):
                        continue
                    bound.tasks[task].action(context(task, {"step/publish/w/load": "weight",
                                                          "step/publish/w/broadcast": "weight"}))
                calls = [method.call_args for method in methods.values() if method.called]
                self.assertTrue(calls)
                self.assertTrue(all(call.args[:2] == ("w", 13) for call in calls))


if __name__ == "__main__":
    unittest.main()
