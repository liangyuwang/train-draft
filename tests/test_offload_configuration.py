"""Offload placement, compatibility alias and gradient precision contracts."""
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
OPTIONS = (*COMPONENTS, "grad_storage_dtype")


class OffloadConfigurationTests(unittest.TestCase):
    def test_registry_defaults_are_the_policy_constructor_defaults(self):
        registry = get_offload_registry()
        result = registry.validate({})
        self.assertTrue(result.valid)
        expected = dict(zip(COMPONENTS, (True, False, False, False, True)), grad_storage_dtype="float32")
        self.assertEqual(asdict(OffloadPolicy()), expected)
        self.assertEqual(dict(result.resolved), {f"offload.{name}": value for name, value in expected.items()})
        signature = inspect.signature(OffloadPolicy)
        for name, value in expected.items():
            self.assertEqual(signature.parameters[name].default,
                             None if name in {"master_grad", "grad_storage_dtype"} else value)
            self.assertEqual(result.origins[f"offload.{name}"], "default")
        self.assertTrue(registry.frozen)
        self.assertIs(registry, get_offload_registry())
        with self.assertRaises(RuntimeError):
            registry.register(registry.get("offload.weight"))

    def test_every_boolean_combination_has_identical_registry_and_policy_support(self):
        registry = get_offload_registry()
        for flags in product((False, True), repeat=len(COMPONENTS)):
            values = dict(zip(COMPONENTS, flags))
            result = registry.validate({f"offload.{name}": value for name, value in values.items()})
            selected = [name for name, value in values.items() if value]
            with self.subTest(values=values):
                supported = ((not values["weight"] or values["master_weight"])
                             and values["master_grad"] == values["grad"])
                self.assertEqual(result.valid, supported)
                if supported:
                    with warnings.catch_warnings(record=True) as emitted:
                        warnings.simplefilter("always")
                        expected = dict(values, grad_storage_dtype="float32")
                        self.assertEqual(asdict(OffloadPolicy(**values)), expected)
                        self.assertEqual(asdict(OffloadPolicy.from_components(selected)), expected)
                    self.assertEqual(len(emitted), 2 if values["master_grad"] else 0)
                    self.assertTrue(all(item.category is RuntimeWarning for item in emitted))
                else:
                    codes = set()
                    if values["weight"] and not values["master_weight"]:
                        codes.add("offload_dependency")
                    if values["master_grad"] != values["grad"]:
                        codes.add("obsolete_master_grad")
                    self.assertEqual({issue.code for issue in result.errors}, codes)
                    self.assertEqual({issue.constraint for issue in result.errors}, {"offload_placement"})
                    self.assertEqual(result.warnings, ())
                    with self.assertRaises(ValueError):
                        OffloadPolicy(**values)

    def test_complete_lists_accept_grad_without_alias_and_empty_gpu_selection(self):
        fields = ("master_weight", "weight", "grad", "optim_state")
        for flags in product((False, True), repeat=len(fields)):
            values = dict(zip(fields, flags))
            components = [name for name, selected in values.items() if selected]
            with self.subTest(components=components), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if values["weight"] and not values["master_weight"]:
                    with self.assertRaises(ValueError):
                        OffloadPolicy.from_components(components)
                else:
                    policy = OffloadPolicy.from_components(components)
                    self.assertEqual(asdict(policy), dict(values, master_grad=values["grad"],
                                                          grad_storage_dtype="float32"))
        self.assertEqual(OffloadPolicy.from_components([]),
                         OffloadPolicy(master_weight=False, optim_state=False))

    def test_optional_alias_is_canonicalized_in_registry_cli_and_json(self):
        registry = get_offload_registry()
        for result in (registry.validate({"offload.grad": True}),
                       registry.parse_args(["--offload.grad=true"]),
                       registry.parse_json('{"offload.grad": true, "offload.master_grad": null}')):
            self.assertTrue(result.valid)
            self.assertTrue(result.resolved["offload.master_grad"])
            self.assertTrue(result.resolved["offload.grad"])
        for candidate in ({"offload.master_grad": True},
                          {"offload.grad": True, "offload.master_grad": False}):
            result = registry.validate(candidate)
            self.assertEqual({issue.code for issue in result.errors}, {"obsolete_master_grad"})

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
            "offload.grad", "offload_rounding_difference", "warning", "offload_placement",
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
                if name == "master_grad" and invalid is None:
                    continue  # The omitted compatibility alias is nullable.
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

    def test_bf16_storage_warns_at_configuration_time_and_rejects_cpu_storage(self):
        registry = get_offload_registry()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            result = registry.validate({"offload.grad_storage_dtype": "bfloat16"})
        self.assertEqual(emitted, [])
        self.assertTrue(result.valid)
        self.assertEqual([issue.code for issue in result.warnings], ["bf16_gradient_accumulation"])
        with self.assertWarnsRegex(RuntimeWarning, "every FP32 addition"):
            policy = OffloadPolicy(grad_storage_dtype="bfloat16")
        self.assertFalse(policy.grad)
        self.assertFalse(policy.master_grad)
        self.assertEqual(policy.grad_storage_dtype, "bfloat16")
        result = registry.validate({"offload.grad": True, "offload.grad_storage_dtype": "bfloat16"})
        self.assertEqual([issue.code for issue in result.errors], ["cpu_gradient_dtype"])
        self.assertEqual(result.warnings, ())
        with self.assertRaisesRegex(ValueError, "CPU gradient offload requires"):
            OffloadPolicy(grad=True, grad_storage_dtype="bfloat16")
        self.assertFalse(OffloadPolicy(grad_storage_dtype=None).has_explicit_gradient_dtype)
        self.assertTrue(OffloadPolicy(grad_storage_dtype="float32").has_explicit_gradient_dtype)
        for dtype in (True, 32):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                OffloadPolicy(grad_storage_dtype=dtype)
        for dtype in ("float16", "float64", "bf16"):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                OffloadPolicy(grad_storage_dtype=dtype)

    def test_effect_export_distinguishes_placement_from_gradient_precision(self):
        registry = get_offload_registry()
        document = json.loads(registry.to_json())
        options = {option["name"]: option for option in document["options"]}
        self.assertEqual(set(options), {f"offload.{name}" for name in OPTIONS})
        numerics = {
            "master_weight": "changes", "master_grad": "unchanged", "weight": "conditional",
            "grad": "changes", "optim_state": "changes",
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
        dtype = options["offload.grad_storage_dtype"]
        self.assertEqual(dtype["type"], "string")
        self.assertEqual(dtype["choices"], ["float32", "bfloat16"])
        effects = {effect["domain"]: effect for effect in dtype["effects"]}
        self.assertEqual(effects["update_semantics"]["impact"], "changes")
        self.assertEqual(effects["numerics"]["impact"], "changes")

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
