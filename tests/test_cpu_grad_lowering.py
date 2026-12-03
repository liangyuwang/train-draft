"""CPU offload policy/lifetime regression definitions; not executed here."""
from types import SimpleNamespace
import unittest
import warnings

from tierweave.training.adapters.contracts import Invocation
from tierweave.core import Lane, Task, TaskGraph
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.runtime import Residency
from tierweave.training import BlockConfig, OffloadPolicy, ParameterSpec, PrecisionPolicy, apply_block_config
from tierweave.training.compilation.blocks import FunctionalStageLowerer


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
    def apply(self, configs, *, uses=None, default=None):
        uses = {"block": ("tied",)} if uses is None else uses
        keys = tuple(dict.fromkeys(key for values in uses.values() for key in values))
        if default is None:
            default = BlockConfig(offload=OffloadPolicy(),
                                  precision=PrecisionPolicy(grad_storage_dtype="float32"))
        return apply_block_config(
            tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas") for key in keys),
            {key: ParameterSpec(key) for key in keys}, uses, configs, default=default,
        )

    def test_weight_and_gradient_choices_update_both_metadata_registries(self):
        baseline = ["master_weight", "optim_state"]
        policies = {
            "gpu": [],
            "baseline": baseline,
            "weight": [*baseline, "weight"],
            "gradients": [*baseline, "grad"],
            "all": [*baseline, "weight", "grad"],
        }
        keys = tuple(policies)
        parameters = tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas") for key in keys)
        specifications = {key: ParameterSpec(key) for key in keys}
        result = apply_block_config(parameters, specifications,
            {key: (key,) for key in keys}, {key: BlockConfig(offload=policy) for key, policy in policies.items()},
            default=BlockConfig(offload=OffloadPolicy(), precision=PrecisionPolicy(grad_storage_dtype="float32")))
        stores = result.parameter_specs
        for spec in result.parameters:
            self.assertEqual(spec.residency, "streamed" if spec.key in {"weight", "all"} else "resident")
            self.assertEqual(spec.gradient_residency, "cpu" if spec.key in {"gradients", "all"} else "device")
            self.assertEqual(stores[spec.key].residency, Residency(spec.residency))
            self.assertEqual(stores[spec.key].gradient_residency, spec.gradient_residency)
            expected_owner = "device" if spec.key == "gpu" else "cpu"
            for field in ("master_weight_residency", "optimizer_state_residency"):
                self.assertEqual(getattr(spec, field), expected_owner)
                self.assertEqual(getattr(stores[spec.key], field), expected_owner)
            self.assertEqual(spec.grad_storage_dtype, "float32")
            self.assertEqual(stores[spec.key].grad_storage_dtype, spec.grad_storage_dtype)
        self.assertTrue(all(spec.gradient_residency == "device" for spec in parameters))
        self.assertTrue(all(spec.residency == "resident" for spec in parameters))
        self.assertTrue(all(spec.gradient_residency == "device" for spec in specifications.values()))
        self.assertEqual(baseline, ["master_weight", "optim_state"])

    def test_shared_parameter_conflicts_include_default_policy(self):
        blocks = {"first": ("tied",), "second": ("tied",)}
        components = ["master_weight", "weight", "grad", "optim_state"]
        with self.assertRaisesRegex(ValueError, "Shared parameter"):
            self.apply({"first": BlockConfig(offload=components)}, uses=blocks)
        policy = OffloadPolicy(weight=True, grad=True)
        result = self.apply({"first": BlockConfig(offload=components), "second": BlockConfig(offload=policy)}, uses=blocks)
        expected = ParameterSpec("tied", residency=Residency.STREAMED, gradient_residency="cpu")
        self.assertEqual(result.parameter_specs["tied"], expected)
        # Order is not a placement difference, and list mutation cannot change
        # a resolved shared-parameter policy.
        result = self.apply({"first": BlockConfig(offload=components),
                             "second": BlockConfig(offload=components[::-1])}, uses=blocks)
        components.clear()
        self.assertEqual(result.parameter_specs["tied"], expected)

    def test_default_list_is_complete_and_applies_to_every_unspecified_use(self):
        blocks = {"first": ("tied",), "second": ("tied",)}
        baseline = ["master_weight", "optim_state"]
        self.assertEqual(self.apply({}, uses=blocks).parameter_specs["tied"], ParameterSpec("tied"))
        default = BlockConfig(offload=baseline, precision=PrecisionPolicy(grad_storage_dtype="float32"))
        result = self.apply({"first": BlockConfig(offload=baseline)}, uses=blocks, default=default)
        self.assertEqual(result.parameter_specs["tied"], ParameterSpec("tied"))
        with self.assertRaises(ValueError):
            BlockConfig(offload=["weight"])

    def test_device_master_and_optimizer_state_are_independent_choices(self):
        for components in ([], ["master_weight"], ["optim_state"], ["master_weight", "weight"]):
            with self.subTest(components=components):
                policy = OffloadPolicy.from_components(components)
                self.assertEqual(policy.master_weight, "master_weight" in components)
                self.assertEqual(policy.optim_state, "optim_state" in components)
        for field in ("master_weight", "optim_state"):
            with self.subTest(field=field):
                self.assertFalse(getattr(OffloadPolicy(**{field: False}), field))

    def test_weight_requires_cpu_master(self):
        with self.assertRaises(ValueError):
            OffloadPolicy.from_components(["optim_state", "weight"])
        with self.assertRaises(ValueError):
            OffloadPolicy(weight=True, master_weight=False)

    def test_master_offload_does_not_imply_compute_component_offload(self):
        baseline = OffloadPolicy.from_components(["master_weight", "optim_state"])
        self.assertTrue(baseline.master_weight)
        self.assertFalse(baseline.weight)
        self.assertFalse(baseline.grad)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.assertEqual(OffloadPolicy.from_components(["grad"]),
                             OffloadPolicy(master_weight=False, optim_state=False, grad=True))

    def test_gpu_gradient_dtype_and_owner_placements_reach_both_specifications(self):
        config = BlockConfig(offload=OffloadPolicy(master_weight=False, optim_state=True),
                             precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))
        with self.assertWarnsRegex(RuntimeWarning, "BF16"):
            result = self.apply({"block": config})
        for spec in (result.parameters[0], result.parameter_specs["tied"]):
            self.assertEqual(spec.master_weight_residency, "device")
            self.assertEqual(spec.optimizer_state_residency, "cpu")
            self.assertEqual(spec.gradient_residency, "device")
            self.assertEqual(spec.grad_storage_dtype, "bfloat16")

    def test_shared_aliases_must_agree_on_gradient_storage_dtype(self):
        bf16 = BlockConfig(precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))
        with self.assertRaisesRegex(ValueError, "Shared parameter"):
            self.apply({"a": bf16}, uses={"a": ("tied",), "b": ("tied",)})

    def test_modes_invalid_components_and_nonboolean_fields_are_rejected(self):
        for components in ("none", "weight", "grad", "both", b"weight", None,
                           {"master_weight", "optim_state"}, ["master_weight", "optim_state", 1]):
            with self.subTest(components=components), self.assertRaises(TypeError):
                OffloadPolicy.from_components(components)
        for components in (["master_weight", "optim_state", "weight", "weight"],
                           ["master_weight", "optim_state", "activation"]):
            with self.subTest(components=components), self.assertRaises(ValueError):
                OffloadPolicy.from_components(components)
        for field in ("master_weight", "weight", "grad", "optim_state"):
            with self.subTest(field=field), self.assertRaises(TypeError):
                OffloadPolicy(**{field: 1})

    def test_incomplete_or_unknown_registry_cannot_hide_shared_uses(self):
        with self.assertRaisesRegex(ValueError, "unknown blocks"):
            self.apply({"typo": BlockConfig(offload=["master_weight", "optim_state"])})
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            apply_block_config((ParameterLayoutSpec("a", (2, 2), 0, "replicas"),),
                               {"a": ParameterSpec("a")}, {}, {})


if __name__ == "__main__":
    unittest.main()
