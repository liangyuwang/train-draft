"""Step controls are inert immutable data with an explicit structural boundary."""
import pickle
import unittest

from tierweave.core.step_context import StepContext, bind_step_context, current_step_context
from tierweave.training.compilation.bindings import StepBindings
from tierweave.training.policy.step_behavior import StepBehavior, StepField


class StepBehaviorContractTests(unittest.TestCase):
    def test_schema_and_resolved_context_own_immutable_snapshots(self):
        fields = {"scale": StepField("float", 1.0)}
        fixed = {"algorithm": "normal"}
        schema = StepBehavior(fields, fixed)
        controls = {"scale": 2.0}
        context = schema.resolve(controls, step_index=3, phase="default")
        fields.clear()
        fixed["algorithm"] = "changed"
        controls["scale"] = 9.0
        self.assertEqual(dict(context.values), {"scale": 2.0, "algorithm": "normal"})
        self.assertEqual(schema.resolve(step_index=4, phase="default").values["scale"], 1.0)
        with self.assertRaises(TypeError):
            context.values["scale"] = 8.0
        with self.assertRaises(TypeError):
            schema.runtime["scale"] = StepField("float", 3.0)
        self.assertEqual(pickle.loads(pickle.dumps(context)).signature, context.signature)
        self.assertEqual(pickle.loads(pickle.dumps(schema)).signature, schema.signature)

    def test_exact_types_unknown_fields_and_nonfinite_values_fail(self):
        schema = StepBehavior({"enabled": StepField("bool", False), "count": StepField("int", 0)})
        for controls, error in (({"enabled": 1}, TypeError), ({"count": True}, TypeError),
                                ({"missing": 1}, ValueError), ({"count": object()}, TypeError),
                                ({"count": float("nan")}, ValueError)):
            with self.subTest(controls=controls), self.assertRaises(error):
                schema.resolve(controls, step_index=0, phase="default")
        for value in ([], {}, lambda: 1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                StepContext(0, "default", {"value": value})

    def test_structural_choices_require_a_different_registered_phase(self):
        first = StepBehavior(structural={"method": "normal"})
        second = StepBehavior(structural={"method": "refresh"})
        self.assertNotEqual(first.signature, second.signature)
        self.assertEqual(first.resolve({"method": "normal"}, step_index=0, phase="normal").values["method"], "normal")
        with self.assertRaisesRegex(ValueError, "registered phase"):
            first.resolve({"method": "refresh"}, step_index=1, phase="normal")
        self.assertEqual(second.resolve(step_index=1, phase="refresh").values["method"], "refresh")
        with self.assertRaisesRegex(ValueError, "both runtime and structural"):
            StepBehavior({"x": StepField("int", 1)}, {"x": 1})
        with self.assertRaisesRegex(ValueError, "shadow"):
            StepBehavior({"update_parameters": StepField("bool", True)})

    def test_runtime_values_change_context_without_changing_schema(self):
        schema = StepBehavior({"refresh": StepField("bool", False)})
        signature = schema.signature
        contexts = [schema.resolve({"refresh": value}, step_index=i, phase="default")
                    for i, value in enumerate((False, True, False))]
        self.assertIs(schema.signature, signature)
        self.assertEqual([item.values["refresh"] for item in contexts], [False, True, False])
        self.assertEqual(len(set(item.signature for item in contexts)), 3)

    def test_wire_signatures_keep_numeric_types_and_signed_zero(self):
        signatures = {StepContext(0, "default", {"x": value}).signature for value in (False, 0, 0.0, -0.0)}
        self.assertEqual(len(signatures), 4)
        self.assertEqual(StepContext(0, "default", {"a": 1, "b": 2}).signature,
                         StepContext(0, "default", {"b": 2, "a": 1}).signature)
        self.assertNotEqual(StepBehavior(structural={"x": False}), StepBehavior(structural={"x": 0}))
        self.assertNotEqual(StepField("float", 0.0), StepField("float", -0.0))
        self.assertNotEqual(StepContext(0, "default", {"x": 0.0}), StepContext(0, "default", {"x": -0.0}))
        StepField("float", 0.0, choices=(0.0, -0.0)).validate(-0.0)
        with self.assertRaisesRegex(ValueError, "choices"):
            StepField("float", 0.0, choices=(0.0,)).validate(-0.0)

    def test_choices_defaults_and_update_policy_are_validated(self):
        field = StepField("str", "a", choices=("a", "b"))
        field.validate("b")
        with self.assertRaises(ValueError):
            field.validate("c")
        with self.assertRaises(ValueError):
            StepField("str", "c", choices=("a", "b"))
        with self.assertRaises(TypeError):
            StepBehavior(update_parameters=0)
        self.assertNotEqual(StepBehavior().signature, StepBehavior(update_parameters=False).signature)

    def test_nested_context_and_failure_restore_the_caller(self):
        first, second = StepContext(0, "normal"), StepContext(1, "special")
        self.assertIsNone(current_step_context())
        with bind_step_context(first):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                with bind_step_context(second):
                    self.assertIs(current_step_context(), second)
                    raise RuntimeError("failure")
            self.assertIs(current_step_context(), first)
            with bind_step_context(None):
                self.assertIsNone(current_step_context())
            self.assertIs(current_step_context(), first)
        self.assertIsNone(current_step_context())

    def test_bindings_reject_conflicting_epoch_and_keep_legacy_calls(self):
        self.assertIsNone(StepBindings(0, (), None, 1.0).step_context)
        context = StepContext(2, "special")
        self.assertIs(StepBindings(2, (), None, 1.0, None, context).step_context, context)
        with self.assertRaisesRegex(ValueError, "version"):
            StepBindings(1, (), None, 1.0, step_context=context)


if __name__ == "__main__":
    unittest.main()
