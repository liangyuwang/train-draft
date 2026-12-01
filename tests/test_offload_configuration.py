"""Offload registry contracts and policy parity; definitions for later execution."""
from dataclasses import asdict
import inspect
from itertools import product
import json
import unittest
from unittest.mock import patch
import warnings

from tierweave.configuration import EFFECT_DOMAINS
from tierweave.training import (
    OffloadPolicy, get_offload_registry, get_training_registry, validate_training_candidate,
)


COMPONENTS = ("master_weight", "master_grad", "weight", "grad", "optim_state")


class OffloadConfigurationTests(unittest.TestCase):
    def test_registry_defaults_are_the_policy_constructor_defaults(self):
        registry = get_offload_registry()
        result = registry.validate({})
        self.assertTrue(result.valid)
        expected = dict(zip(COMPONENTS, (True, False, False, False, True)))
        self.assertEqual(asdict(OffloadPolicy()), expected)
        self.assertEqual(dict(result.resolved), {f"offload.{name}": value for name, value in expected.items()})
        signature = inspect.signature(OffloadPolicy)
        for name, value in expected.items():
            self.assertIs(signature.parameters[name].default, value)
            self.assertEqual(result.origins[f"offload.{name}"], "default")
        self.assertTrue(registry.frozen)
        self.assertIs(registry, get_offload_registry())
        with self.assertRaises(RuntimeError):
            registry.register(registry.get("offload.weight"))

    def test_every_boolean_combination_has_identical_registry_and_policy_support(self):
        registry = get_offload_registry()
        # Four supported placements: fixed CPU master/state, independent weight
        # streaming, and either device gradients or paired CPU grad/master_grad.
        supported = {
            (True, False, False, False, True),
            (True, False, True, False, True),
            (True, True, False, True, True),
            (True, True, True, True, True),
        }
        for flags in product((False, True), repeat=len(COMPONENTS)):
            values = dict(zip(COMPONENTS, flags))
            result = registry.validate({f"offload.{name}": value for name, value in values.items()})
            selected = [name for name, value in values.items() if value]
            with self.subTest(values=values):
                self.assertEqual(result.valid, flags in supported)
                if flags in supported:
                    with warnings.catch_warnings(record=True) as emitted:
                        warnings.simplefilter("always")
                        self.assertEqual(asdict(OffloadPolicy(**values)), values)
                        self.assertEqual(asdict(OffloadPolicy.from_components(selected)), values)
                    self.assertEqual(len(emitted), 2 if values["master_grad"] else 0)
                    self.assertTrue(all(item.category is RuntimeWarning for item in emitted))
                else:
                    dependency_invalid = (values["weight"] and not values["master_weight"]
                                          or values["grad"] and not values["master_grad"])
                    exception = ValueError if dependency_invalid else NotImplementedError
                    code = "offload_dependency" if dependency_invalid else "unsupported_placement"
                    self.assertEqual({issue.code for issue in result.errors}, {code})
                    self.assertEqual({issue.constraint for issue in result.errors}, {"offload_placement"})
                    self.assertEqual(result.warnings, ())
                    with self.assertRaises(exception):
                        OffloadPolicy(**values)
                    with self.assertRaises(exception):
                        OffloadPolicy.from_components(selected)

    def test_cpu_accumulation_reports_rounding_warning_without_rejecting_equivalent_update(self):
        registry = get_offload_registry()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            result = registry.validate({"offload.master_grad": True, "offload.grad": True})
        # Inspecting a candidate reports structured warnings without logging.
        # Typed/list initialization emits the corresponding RuntimeWarning.
        self.assertEqual(emitted, [])
        self.assertTrue(result.valid)
        self.assertEqual(result.errors, ())
        self.assertEqual(len(result.warnings), 1)
        issue = result.warnings[0]
        self.assertEqual((issue.option, issue.code, issue.severity, issue.constraint), (
            "offload.master_grad", "offload_rounding_difference", "warning", "offload_placement",
        ))
        exported = json.loads(result.to_json())
        self.assertTrue(exported["valid"])
        self.assertEqual(exported["issues"][0]["severity"], "warning")
        for candidate in ({}, {"offload.weight": True}):
            with self.subTest(candidate=candidate):
                baseline = registry.validate(candidate)
                self.assertTrue(baseline.valid)
                self.assertEqual(baseline.warnings, ())

    def test_strict_boolean_types_and_unknown_fields_cannot_bypass_policy_checks(self):
        registry = get_offload_registry()
        for name in COMPONENTS:
            for invalid in (0, 1, "true", None, []):
                option = f"offload.{name}"
                with self.subTest(option=option, invalid=invalid):
                    result = registry.validate({option: invalid})
                    self.assertFalse(result.valid)
                    self.assertEqual({issue.option for issue in result.errors}, {option})
                    self.assertTrue({issue.code for issue in result.errors} <= {"type", "null"})
                    with self.assertRaises(TypeError):
                        OffloadPolicy(**{name: invalid})
        unknown = registry.validate({"offload.activation": True})
        self.assertFalse(unknown.valid)
        self.assertEqual([(issue.option, issue.code) for issue in unknown.errors],
                         [("offload.activation", "unknown_option")])

    def test_effect_export_distinguishes_dtype_preservation_from_rounding_and_unknown_paths(self):
        registry = get_offload_registry()
        document = json.loads(registry.to_json())
        options = {option["name"]: option for option in document["options"]}
        self.assertEqual(set(options), {f"offload.{name}" for name in COMPONENTS})
        numerics = {
            "master_weight": "unknown", "master_grad": "changes", "weight": "conditional",
            "grad": "changes", "optim_state": "unknown",
        }
        for name in COMPONENTS:
            with self.subTest(component=name):
                option = options[f"offload.{name}"]
                self.assertEqual(option["type"], "boolean")
                self.assertEqual(option["scope"], "block")
                self.assertEqual(option["change_timing"], "recreate_store_and_rebuild_engine_collectively")
                effects = {effect["domain"]: effect for effect in option["effects"]}
                self.assertEqual(set(effects), set(EFFECT_DOMAINS))
                self.assertEqual(effects["update_semantics"]["impact"], "unchanged")
                self.assertTrue(effects["update_semantics"]["conditions"])
                self.assertEqual(effects["numerics"]["impact"], numerics[name])
                self.assertEqual(effects["reproducibility"]["impact"], "unknown")
                if name == "weight":
                    self.assertTrue(effects["numerics"]["conditions"])
        self.assertTrue(document["constraints"])
        self.assertTrue(document["frozen"])

    def test_scalar_launch_candidates_reject_placement_fields_instead_of_ignoring_them(self):
        candidate = {"offload.weight": True}
        result = get_training_registry().validate(candidate)
        self.assertFalse(result.valid)
        self.assertEqual([(issue.option, issue.code) for issue in result.errors],
                         [("offload.weight", "unknown_option")])
        with patch("tierweave.training.configuration.compile_training_preview",
                   side_effect=AssertionError("An unapplied placement option must not compile a preview")):
            validation = validate_training_candidate(candidate)
        self.assertEqual(validation.status, "invalid")
        self.assertIsNone(validation.preview)
        self.assertFalse(validation.configuration.valid)


if __name__ == "__main__":
    unittest.main()
