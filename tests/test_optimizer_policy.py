"""Optimizer selection on global metadata, independent of tensor runtimes."""
import json
import unittest
from unittest.mock import patch

from tierweave.training import (
    LogicalParameter, OptimizerChoice, OptimizerConfig, OptimizerUnitLayout,
    RuntimeOptimizerConfig, get_optimizer, resolve_optimizer_policy,
)


class OptimizerPolicyTests(unittest.TestCase):
    def setUp(self):
        self.adam = OptimizerChoice(OptimizerConfig(kind="adamw", weight_decay=.1))
        self.muon = OptimizerChoice(OptimizerConfig(kind="muon"))

    def test_exact_then_first_pattern_then_default_on_same_shapes(self):
        names = ("blocks.0.up.weight", "blocks.1.up.weight", "blocks.1.experts.2.up.weight")
        parameters = [LogicalParameter(name, (8, 8)) for name in names]
        rules = {"blocks.*.*.weight": self.muon, "blocks.*.up.weight": self.adam,
                 names[0]: self.adam, "blocks.2.up.weight": self.muon}
        result = resolve_optimizer_policy(parameters, rules, default=self.adam)
        first, second, third = (result.assignments[name] for name in names)
        self.assertIs(first.optimizer, self.adam.optimizer)
        self.assertEqual(first.winner, names[0])
        self.assertEqual(first.shadowed, ("blocks.*.*.weight", "blocks.*.up.weight"))
        self.assertIs(second.optimizer, self.muon.optimizer)
        self.assertEqual(second.winner, "blocks.*.*.weight")
        self.assertEqual(second.shadowed, ("blocks.*.up.weight",))
        self.assertIs(third.optimizer, self.adam.optimizer)
        self.assertIsNone(third.winner)
        self.assertEqual(result.unmatched, ("blocks.2.up.weight",))
        with self.assertRaisesRegex(ValueError, names[2]):
            resolve_optimizer_policy(parameters, rules)

    def test_tied_paths_share_one_recipe_and_evaluate_each_winner_once(self):
        record = LogicalParameter("embed.weight", (8, 4), ("head.weight",), role="table")
        seen = []

        def table(parameter):
            seen.append(parameter)
            return self.adam if parameter.role == "table" else self.muon

        result = resolve_optimizer_policy([record], {"*.weight": table})
        self.assertEqual(seen, [record])
        self.assertEqual(tuple(result.assignments), ("embed.weight",))
        self.assertIs(result.assignments["embed.weight"].optimizer, self.adam.optimizer)
        result = resolve_optimizer_policy([record], {"head.weight": self.adam}, default=self.muon)
        self.assertEqual(result.assignments["embed.weight"].winner, "head.weight")
        # Equal, separately constructed recipes agree. The winning instance survives.
        same = OptimizerChoice(OptimizerConfig(kind="adamw", weight_decay=.1))
        result = resolve_optimizer_policy([record], {"embed.weight": self.adam, "head.weight": same})
        self.assertIs(result.assignments["embed.weight"].optimizer, self.adam.optimizer)
        self.assertEqual(result.assignments["embed.weight"].shadowed, ("head.weight",))

    def test_conflicting_alias_algorithms_controls_and_matrix_units(self):
        record = LogicalParameter("in.weight", (4, 4), ("out.weight",))

        def bound(control):
            return OptimizerChoice(RuntimeOptimizerConfig(kind="adamw", bindings={"lr": control}))

        for left, right in (
            (self.adam, self.muon), (bound("body.lr"), bound("head.lr")),
            (self.muon, OptimizerChoice(self.muon.optimizer, OptimizerUnitLayout(0, 2))),
        ):
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, "tied aliases"):
                resolve_optimizer_policy([record], {"in.weight": left, "out.*": right})

    def test_unmatched_is_relative_to_inventory_and_shadowed_callbacks_are_inert(self):
        def unused(_):
            self.fail("A shadowed or unmatched choice was evaluated")

        rules = {"later.*": unused, "local.*": unused, "local.bias": self.adam}
        empty = resolve_optimizer_policy([], rules)
        self.assertEqual(empty.unmatched, tuple(rules))
        local = resolve_optimizer_policy([LogicalParameter("local.bias", ())], rules, default=unused)
        self.assertEqual(local.unmatched, ("later.*",))
        self.assertEqual(local.assignments["local.bias"].shadowed, ("local.*",))

    def test_inspection_is_deterministic_detached_and_json_safe(self):
        config = RuntimeOptimizerConfig(kind="muon", lr=.03, bindings={"lr": "body.lr"})
        layout = OptimizerUnitLayout(1, 4)
        records = [LogicalParameter("z.weight", (4, 12), ("other.weight",), "projection"),
                   LogicalParameter("a.bias", (4,))]
        rules = {"z.*": OptimizerChoice(config, layout), "absent": self.muon}
        result = resolve_optimizer_policy(records, rules, default=lambda _: self.adam)
        item = result.assignments["z.weight"]
        self.assertIs(item.optimizer, config)
        self.assertIs(item.unit_layout, layout)
        document = result.to_dict()
        self.assertEqual(json.loads(json.dumps(document, allow_nan=False)), document)
        reverse = resolve_optimizer_policy(reversed(records), rules, default=self.adam)
        self.assertEqual(json.dumps(document), json.dumps(reverse.to_dict()))
        row = document["assignments"]["z.weight"]
        self.assertEqual((row["shape"], row["aliases"], row["role"]), ([4, 12], ["other.weight"], "projection"))
        self.assertEqual(row["unit_layout"], {"axis": 1, "block_size": 4})
        self.assertEqual(row["optimizer"]["bindings"], {"lr": "body.lr"})
        self.assertEqual(row["optimizer"]["lr"], .03)
        row["aliases"].clear()
        self.assertEqual(result.to_dict(), reverse.to_dict())

    def test_invalid_paths_duplicates_and_dimensions_reject(self):
        for name in ("", ".first", "layer..weight", "layer.*.weight", "weight "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                LogicalParameter(name, (4,))
        for aliases in (("first",), ("alias", "alias")):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                LogicalParameter("first", (4,), aliases)
        for shape in ((0,), (-1,), (True,), (1.5,)):
            with self.assertRaisesRegex(ValueError, "shape"):
                LogicalParameter("first", shape)
        first = LogicalParameter("first", (4,), ("alias",))
        for duplicate in (first, LogicalParameter("alias", (4,)), LogicalParameter("last", (4,), ("alias",))):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                resolve_optimizer_policy([first, duplicate], {}, default=self.adam)

    def test_invalid_rules_and_algorithm_geometry_reject_before_placement(self):
        for pattern in ("layer.**", "layer.w*", "layer..weight"):
            with self.assertRaises(ValueError):
                resolve_optimizer_policy([], {pattern: self.adam})
        with self.assertRaises(TypeError):
            resolve_optimizer_policy([], {"bad": self.adam.optimizer})
        with self.assertRaisesRegex(TypeError, "OptimizerChoice"):
            resolve_optimizer_policy([LogicalParameter("x", ())], {}, default=lambda _: None)
        units = OptimizerUnitLayout(0, 3)
        for shape, choice, reason in (
            ((4,), self.muon, "Muon requires"),
            ((4, 4), OptimizerChoice(self.muon.optimizer, units), "must divide"),
            ((3, 4, 4), OptimizerChoice(self.muon.optimizer, units), "two-dimensional"),
        ):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, reason) as raised:
                resolve_optimizer_policy([LogicalParameter("x.weight", shape)], {"*.weight": choice})
            self.assertIn("*.weight", str(raised.exception))
            self.assertIn("x.weight", str(raised.exception))

    def test_unit_compatibility_uses_the_registered_optimizer_capability(self):
        record = LogicalParameter("x", (3, 4))
        choice = OptimizerChoice(self.adam.optimizer, OptimizerUnitLayout(0, 3))
        resolve_optimizer_policy([record], {}, default=choice)
        with patch.object(get_optimizer(choice.optimizer), "supports_independent_matrix_batches", False):
            with self.assertRaisesRegex(ValueError, "default.*'x'.*independent matrix batches"):
                resolve_optimizer_policy([record], {}, default=choice)
