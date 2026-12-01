"""CPU offload policy/lifetime regression definitions; not executed here."""
from types import SimpleNamespace
import unittest

from tierweave.core import Invocation, Lane, ParameterLayoutSpec, Task, TaskGraph
from tierweave.runtime import Residency
from tierweave.training import OffloadPolicy, ParameterSpec, apply_block_offload, resolve_block_offload
from tierweave.training.lowering import FunctionalStageLowerer


def ancestors(graph, key):
    dependencies = graph.effective_dependencies()
    found, pending = set(), list(dependencies[key])
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(dependencies[current])
    return found


def lower(*, window=1, microbatches=2):
    store = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"), entries={
        key: SimpleNamespace(spec=ParameterSpec(key, gradient_residency=where))
        for key, where in (("shared", "cpu"), ("resident", "device"))
    })
    calls = tuple(Invocation(f"block{index}", SimpleNamespace(parameter_keys=(key,),
                             activation_policy=policy))
                  for index, (key, policy) in enumerate((("shared", "retain"),
                                                        ("resident", "recompute"),
                                                        ("shared", "recompute"))))
    lowerer = FunctionalStageLowerer(store, calls, [object()] * microbatches,
        version=0, prefetch_depth=1, loss_fn=None, grad_transfer_window=window,
        capture_external_stream=False)
    graph = TaskGraph()
    lowerer.setup(graph)
    for microbatch in range(microbatches):
        incoming, forward, gradient, backward = (f"{name}{microbatch}" for name in ("in", "fwd", "grad", "bwd"))
        graph.add(Task(incoming, Lane.COMPUTE, lambda _: None, (lowerer.begin_id,)))
        lowerer.forward(graph, forward, microbatch, incoming, ())
        graph.add(Task(gradient, Lane.COMPUTE, lambda _: None, (forward,)))
        lowerer.backward(graph, backward, microbatch, gradient, ())
    graph.validate()
    return lowerer, graph


class CpuGradLoweringTests(unittest.TestCase):
    def test_window_admission_precedes_backward_and_retires_after_cpu_add(self):
        _, graph = lower(window=1)
        first = "step0/mb0/b2"
        second = "step0/mb0/b0"
        self.assertIn(f"{first}/gradient_reserve", graph.tasks[first].dependencies)
        self.assertIn(f"{first}/gradient_accumulate", graph.tasks[f"{second}/gradient_reserve"].dependencies)
        self.assertEqual(graph.tasks[f"{first}/gradient_copy"].lane, Lane.D2H)
        self.assertEqual(graph.tasks[f"{first}/gradient_accumulate"].lane, Lane.CPU)

    def test_shared_parameter_final_ready_includes_all_uses_and_microbatches(self):
        lowerer, graph = lower(window=2)
        ready = lowerer.last_backward["shared"]
        self.assertEqual(ready, "step0/mb1/b0/gradient_accumulate")
        for task in ("step0/mb0/b2/gradient_accumulate", "step0/mb0/b0/gradient_accumulate",
                     "step0/mb1/b2/gradient_accumulate"):
            self.assertIn(task, ancestors(graph, ready))

    def test_weight_reader_and_pp_input_gradient_do_not_wait_for_cpu_accumulation(self):
        lowerer, graph = lower(window=2, microbatches=1)
        source = "step0/mb0/b2"
        accumulated = f"{source}/gradient_accumulate"
        self.assertNotIn(accumulated, ancestors(graph, f"{source}/release"))
        self.assertNotIn(accumulated, ancestors(graph, f"{source}/input_gradient"))
        self.assertNotIn(accumulated, ancestors(graph, lowerer.retirement_ids[0]))
        self.assertNotIn("step0/mb0/b1/gradient_reserve", graph.tasks)
        self.assertEqual(lowerer.last_backward["resident"], "step0/mb0/b1")


class OffloadPolicyTests(unittest.TestCase):
    def test_weight_and_gradient_choices_update_both_metadata_registries(self):
        baseline = ["master_weight", "optim_state"]
        policies = {
            "baseline": baseline,
            "weight": [*baseline, "weight"],
            "gradients": [*baseline, "grad", "master_grad"],
            "all": [*baseline, "weight", "grad", "master_grad"],
        }
        keys = tuple(policies)
        parameters = tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas") for key in keys)
        specifications = {key: ParameterSpec(key) for key in keys}
        layouts, stores = apply_block_offload(parameters, specifications,
            {key: (key,) for key in keys}, policies)
        for spec in layouts:
            self.assertEqual(spec.residency, "streamed" if spec.key in {"weight", "all"} else "resident")
            self.assertEqual(spec.gradient_residency, "cpu" if spec.key in {"gradients", "all"} else "device")
            self.assertEqual(stores[spec.key].residency, Residency(spec.residency))
            self.assertEqual(stores[spec.key].gradient_residency, spec.gradient_residency)
        self.assertTrue(all(spec.gradient_residency == "device" for spec in parameters))
        self.assertTrue(all(spec.residency == "resident" for spec in parameters))
        self.assertTrue(all(spec.gradient_residency == "device" for spec in specifications.values()))
        self.assertEqual(baseline, ["master_weight", "optim_state"])

    def test_shared_parameter_conflicts_include_default_policy(self):
        blocks = {"first": ("tied",), "second": ("tied",)}
        components = ["master_weight", "master_grad", "weight", "grad", "optim_state"]
        with self.assertRaisesRegex(ValueError, "Shared parameter"):
            resolve_block_offload(blocks, {"first": components})
        policy = OffloadPolicy(weight=True, grad=True, master_grad=True)
        result = resolve_block_offload(blocks, {"first": components, "second": policy})
        self.assertEqual(result, {"tied": policy})
        # Order is not a placement difference, and list mutation cannot change
        # a resolved shared-parameter policy.
        result = resolve_block_offload(blocks, {"first": components, "second": components[::-1]})
        components.clear()
        self.assertEqual(result, {"tied": policy})

    def test_default_list_is_complete_and_applies_to_every_unspecified_use(self):
        blocks = {"first": ("tied",), "second": ("tied",)}
        baseline = ["master_weight", "optim_state"]
        self.assertEqual(resolve_block_offload(blocks, {}), {"tied": OffloadPolicy()})
        self.assertEqual(resolve_block_offload(blocks, {"first": baseline}, default=baseline),
                         {"tied": OffloadPolicy()})
        with self.assertRaises(ValueError):
            resolve_block_offload(blocks, {"first": ["weight"]}, default=baseline)

    def test_unsupported_device_master_or_optimizer_state_is_rejected(self):
        for components in ([], ["master_weight"], ["optim_state"], ["master_weight", "weight"]):
            with self.subTest(components=components), self.assertRaises(NotImplementedError):
                OffloadPolicy.from_components(components)
        for field in ("master_weight", "optim_state"):
            with self.subTest(field=field), self.assertRaises(NotImplementedError):
                OffloadPolicy(**{field: False})

    def test_weight_and_grad_offload_require_their_master_components(self):
        for components in (["optim_state", "weight"], ["master_weight", "optim_state", "grad"]):
            with self.subTest(components=components), self.assertRaises(ValueError):
                OffloadPolicy.from_components(components)
        for values in ({"weight": True, "master_weight": False},
                       {"grad": True, "master_grad": False}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                OffloadPolicy(**values)

    def test_master_offload_does_not_imply_compute_component_offload(self):
        baseline = OffloadPolicy.from_components(["master_weight", "optim_state"])
        self.assertTrue(baseline.master_weight)
        self.assertFalse(baseline.weight)
        # This direction satisfies the dependency rule, but its separate
        # device-gradient/CPU-master-gradient path has not been implemented.
        with self.assertRaises(NotImplementedError):
            OffloadPolicy.from_components(["master_weight", "optim_state", "master_grad"])
        with self.assertRaises(NotImplementedError):
            OffloadPolicy(master_grad=True, grad=False)

    def test_modes_invalid_components_and_nonboolean_fields_are_rejected(self):
        for components in ("none", "weight", "grad", "both", b"weight", None,
                           {"master_weight", "optim_state"}, ["master_weight", "optim_state", 1]):
            with self.subTest(components=components), self.assertRaises(TypeError):
                resolve_block_offload({"block": ("a",)}, {"block": components})
        for components in (["master_weight", "optim_state", "weight", "weight"],
                           ["master_weight", "optim_state", "activation"]):
            with self.subTest(components=components), self.assertRaises(ValueError):
                OffloadPolicy.from_components(components)
        for field in ("master_weight", "master_grad", "weight", "grad", "optim_state"):
            with self.subTest(field=field), self.assertRaises(TypeError):
                OffloadPolicy(**{field: 1})

    def test_incomplete_or_unknown_registry_cannot_hide_shared_uses(self):
        with self.assertRaisesRegex(ValueError, "unknown blocks"):
            resolve_block_offload({"block": ("a",)}, {"typo": ["master_weight", "optim_state"]})
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            apply_block_offload((ParameterLayoutSpec("a", (2, 2), 0, "replicas"),),
                                {"a": ParameterSpec("a")}, {}, {})


if __name__ == "__main__":
    unittest.main()
