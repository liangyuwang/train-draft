"""Public metadata and validation contracts; no runtime or hardware required."""
from dataclasses import FrozenInstanceError
import json
import unittest

from tierweave.configuration import (
    EFFECT_DOMAINS, MISSING, CapabilityCatalog, CapabilitySpec, ConfigRegistry,
    ConstraintSpec, EffectSpec, OptionSpec, ValidationEvidence, ValidationIssue,
)


class OptionMetadataTests(unittest.TestCase):
    def test_metadata_is_immutable_complete_and_serializable(self):
        conditions = ["Only when the device can execute copies concurrently"]
        effects = [EffectSpec("performance", "conditional", "May hide copy time", conditions)]
        option = OptionSpec("engine.depth", int, 2, description="Weight prefetch depth", minimum=1,
                            maximum=8, unit="operations", scope="engine", change_timing="rebuild", effects=effects)
        conditions.append("later mutation")
        effects.clear()
        self.assertEqual(tuple(effect.domain for effect in option.effects), EFFECT_DOMAINS)
        self.assertEqual(option.effects[-1].conditions, ("Only when the device can execute copies concurrently",))
        self.assertEqual(option.effects[0].impact, "unknown")
        with self.assertRaises(FrozenInstanceError):
            option.default = 3
        description = option.to_dict()
        self.assertEqual(description["type"], "integer")
        self.assertEqual(description["default"], 2)
        self.assertEqual(description["scope"], "engine")
        self.assertEqual(description["unit"], "operations")
        self.assertEqual(description["change_timing"], "rebuild")
        self.assertEqual(json.loads(json.dumps(description)), description)

    def test_required_and_nullable_defaults_are_distinct(self):
        required = OptionSpec("required", str, description="Required text")
        nullable = OptionSpec("optional", float, None, description="Optional bound", nullable=True)
        self.assertIs(required.default, MISSING)
        self.assertTrue(required.required)
        self.assertNotIn("default", required.to_dict())
        self.assertFalse(nullable.required)
        result = ConfigRegistry((required, nullable)).validate({})
        self.assertFalse(result.valid)
        self.assertEqual(result.resolved, {"optional": None})
        self.assertEqual(result.origins, {"optional": "default"})
        self.assertEqual(result.errors[0].code, "required")

    def test_invalid_schema_and_defaults_fail_at_declaration(self):
        declarations = (
            {"value_type": list}, {"value_type": int, "default": True},
            {"value_type": float, "default": float("nan")},
            {"value_type": int, "minimum": 3, "maximum": 2},
            {"value_type": str, "minimum": 0},
            {"value_type": int, "choices": (1, 1)},
            {"value_type": int, "choices": (1, True)},
            {"value_type": int, "default": 2, "choices": (1, 3)},
            {"value_type": float, "maximum": float("inf")},
        )
        for declaration in declarations:
            with self.subTest(declaration=declaration), self.assertRaises((TypeError, ValueError)):
                OptionSpec("option", description="Description", **declaration)

    def test_choices_are_snapshotted_and_null_must_be_a_declared_choice(self):
        choices = [None, "resident", "streamed"]
        option = OptionSpec("mode", str, None, description="Mode", nullable=True, choices=choices)
        choices.append("mutated")
        self.assertEqual(option.choices, (None, "resident", "streamed"))
        registry = ConfigRegistry((option,))
        self.assertFalse(registry.validate({"mode": "mutated"}).valid)
        self.assertTrue(registry.validate({"mode": None}).valid)
        with self.assertRaises(ValueError):
            OptionSpec("mode", str, None, description="Mode", nullable=True, choices=("resident",))


class RegistryValidationTests(unittest.TestCase):
    def registry(self):
        return ConfigRegistry((
            OptionSpec("engine.depth", int, 2, description="Depth", minimum=1, maximum=8),
            OptionSpec("engine.check", bool, True, description="Finite check"),
            OptionSpec("engine.clip", float, None, description="Clip bound", minimum=0,
                       minimum_inclusive=False, nullable=True),
            OptionSpec("mode", str, "resident", description="Residency", choices=("resident", "streamed")),
        ), name="test.options", schema_version=2)

    def test_changes_use_validated_values_and_preserve_origins_and_unknowns(self):
        registry = self.registry()
        report = registry.describe_changes({"engine.clip": 1}, '{"engine.depth":3,"engine.clip":1.0}')
        change, = report["changes"]
        self.assertEqual((change["name"], change["reference"], change["candidate"]), ("engine.depth", 2, 3))
        self.assertEqual(report["reference"]["origins"]["engine.depth"], "default")
        self.assertEqual(report["candidate"]["origins"]["engine.depth"], "explicit")
        self.assertTrue(all(effect["impact"] == "unknown" for effect in change["effects"]))
        self.assertEqual(registry.describe_changes({}, {"engine.depth": 2})["changes"], [])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_invalid_configuration_never_looks_like_an_empty_difference(self):
        report = self.registry().describe_changes('{"mode":"x","mode":"y"}', {"engine.depth": 0})
        self.assertIsNone(report["changes"])
        self.assertEqual(report["reference"]["issues"][0]["code"], "invalid_json")
        self.assertEqual(report["candidate"]["issues"][0]["code"], "range")

    def test_defaults_explicit_origins_and_immutable_result(self):
        result = self.registry().validate({"engine.depth": 3, "engine.clip": 2})
        self.assertTrue(result.valid)
        self.assertEqual(result.resolved["engine.clip"], 2.0)
        self.assertIs(type(result.resolved["engine.clip"]), float)
        self.assertEqual(result.origins["engine.depth"], "explicit")
        self.assertEqual(result.origins["engine.check"], "default")
        with self.assertRaises(TypeError):
            result.resolved["engine.depth"] = 7
        serialized = json.loads(result.to_json())
        self.assertEqual(serialized["schema_version"], 2)
        self.assertEqual(serialized["registry"], "test.options")
        self.assertEqual(serialized["resolved"], dict(result.resolved))

    def test_invalid_candidates_return_issues_without_coercion_or_default_substitution(self):
        candidates = (
            ({"engine.depth": True}, "type"), ({"engine.depth": "3"}, "type"),
            ({"engine.depth": 1.5}, "type"), ({"engine.check": 1}, "type"),
            ({"engine.clip": True}, "type"), ({"engine.clip": float("nan")}, "non_finite"),
            ({"engine.clip": float("inf")}, "non_finite"), ({"engine.clip": 10**1000}, "non_finite"),
            ({"engine.depth": 0}, "range"), ({"engine.clip": 0}, "range"),
            ({"mode": "unknown"}, "choice"), ({"mode": None}, "null"),
        )
        for candidate, code in candidates:
            with self.subTest(candidate=candidate):
                result = self.registry().validate(candidate)
                self.assertFalse(result.valid)
                self.assertEqual(result.errors[0].code, code)
                self.assertNotIn(next(iter(candidate)), result.resolved)
                json.loads(result.to_json())

    def test_unknown_invalid_keys_and_non_mapping_candidates_are_structured(self):
        for candidate in ({"missing": 1}, {" ": 1}, {"": 1}, {1: 2}, [1, 2], None):
            with self.subTest(candidate=candidate):
                result = self.registry().validate(candidate)
                self.assertFalse(result.valid)
                self.assertTrue(result.issues)
                json.loads(result.to_json())

    def test_duplicate_registration_and_freeze(self):
        registry = self.registry()
        with self.assertRaises(ValueError):
            registry.register(registry.get("mode"))
        snapshot = registry.options
        registry.register(OptionSpec("later", int, 1, description="Later field"))
        self.assertNotIn("later", snapshot)
        with self.assertRaises(TypeError):
            snapshot["mode"] = registry.get("mode")
        self.assertIs(registry.freeze(), registry)
        with self.assertRaises(RuntimeError):
            registry.register(OptionSpec("blocked", int, 1, description="Blocked"))
        with self.assertRaises(RuntimeError):
            registry.register_constraint(ConstraintSpec("blocked", (), "Blocked", lambda values: ()))
        description = json.loads(registry.to_json())
        self.assertEqual([option["name"] for option in description["options"]], sorted(registry.options))
        self.assertTrue(description["frozen"])

    def test_cross_field_constraints_are_explicit_and_skip_invalid_dependencies(self):
        called = []

        def bounded(values):
            called.append(tuple(values))
            self.assertEqual(set(values), {"depth", "budget"})
            with self.assertRaises(TypeError):
                values["depth"] = 99
            if values["depth"] > values["budget"]:
                return (ValidationIssue("depth", "budget", "Depth exceeds budget"),)
            return ()

        registry = ConfigRegistry((OptionSpec("depth", int, 1, description="Depth"),
                                   OptionSpec("budget", int, 2, description="Budget"),
                                   OptionSpec("unrelated", bool, False, description="Other field")))
        constraint = ConstraintSpec("capacity", ("depth", "budget"), "Depth must fit the budget", bounded)
        registry.register_constraint(constraint)
        result = registry.validate({"depth": 3})
        self.assertFalse(result.valid)
        self.assertEqual(result.errors[0].constraint, "capacity")
        self.assertEqual(len(called), 1)
        registry.validate({"depth": "wrong"})
        self.assertEqual(len(called), 1)
        with self.assertRaises(ValueError):
            registry.register_constraint(constraint)
        with self.assertRaises(ValueError):
            registry.register_constraint(ConstraintSpec("unknown", ("absent",), "Unknown", lambda values: ()))

    def test_constraint_warning_and_candidate_evaluation_failure(self):
        registry = ConfigRegistry((OptionSpec("size", int, 0, description="Size"),))
        registry.register_constraint(ConstraintSpec("hint", ("size",), "A warning", lambda values: (
            ValidationIssue("size", "hint", "Consider another value", severity="warning"),
        )))
        result = registry.validate({})
        self.assertTrue(result.valid)
        self.assertEqual(len(result.warnings), 1)

        def divides(values):
            1 / values["size"]
            return ()

        registry.register_constraint(ConstraintSpec("division", ("size",), "Nonzero divisor", divides))
        invalid = registry.validate({})
        self.assertFalse(invalid.valid)
        self.assertEqual(invalid.errors[0].code, "constraint_error")


class RegistryParsingTests(unittest.TestCase):
    def registry(self):
        return ConfigRegistry((
            OptionSpec("engine.depth", int, 2, description="Depth", minimum=1),
            OptionSpec("check", bool, False, description="Check"),
            OptionSpec("clip", float, None, description="Clip", nullable=True),
            OptionSpec("text", str, "default", description="Text"),
        ))

    def test_registry_generated_arguments_and_null(self):
        result = self.registry().parse_args(("--engine.depth=3", "--check", "--clip", "null", "--text=--literal"))
        self.assertTrue(result.valid)
        self.assertEqual(dict(result.resolved), {"engine.depth": 3, "check": True, "clip": None, "text": "--literal"})
        self.assertEqual(set(result.origins.values()), {"explicit"})
        self.assertFalse(self.registry().parse_args(("--check=false",)).resolved["check"])

    def test_argument_errors_do_not_exit_or_silently_apply_invalid_defaults(self):
        arguments = (("--engine.depth=1", "--engine.depth=2"), ("--clip=nan",),
                     ("--check=yes",), ("--engine.depth",), ("--unknown", "1"),
                     ("-- ", "1"), ("position",), ("--",), "--check", (1,))
        for argv in arguments:
            with self.subTest(argv=argv):
                result = self.registry().parse_args(argv)
                self.assertFalse(result.valid)
                json.loads(result.to_json())
        missing = self.registry().parse_args(("--engine.depth",))
        self.assertNotIn("engine.depth", missing.resolved)

    def test_json_candidate_parsing_rejects_duplicates_and_invalid_shapes(self):
        registry = self.registry()
        result = registry.parse_json('{"engine.depth": 3, "check": true}')
        self.assertTrue(result.valid)
        self.assertEqual(result.origins["check"], "explicit")
        for source in ('{"check": true, "check": false}', '{"clip": NaN}', '{bad', '[1]', 'null', 1):
            with self.subTest(source=source):
                self.assertFalse(registry.parse_json(source).valid)

    def test_nonstandard_json_constants_fail_before_constraints_but_numeric_overflow_is_a_value_error(self):
        registry = self.registry()
        evaluated = []

        def record_check(values):
            evaluated.append(values["engine.depth"])
            return ()

        registry.register_constraint(ConstraintSpec("record", ("engine.depth",), "Track validation", record_check))
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token):
                result = registry.parse_json('{"clip": ' + token + '}')
                self.assertFalse(result.valid)
                self.assertEqual(result.errors[0].code, "invalid_json")
                self.assertEqual(evaluated, [])
        # The JSON number grammar allows exponents this large. Its parsed value
        # still cannot satisfy a finite numeric option, independently of syntax.
        result = registry.parse_json('{"clip": 1e309}')
        self.assertFalse(result.valid)
        self.assertEqual(result.errors[0].code, "non_finite")
        self.assertEqual(evaluated, [2])


class CapabilityMetadataTests(unittest.TestCase):
    def test_catalog_distinguishes_code_support_from_validation_and_availability(self):
        evidence = [ValidationEvidence("numerical", "not_run", "Needs an existing execution environment")]
        conditions = ["Requires explicit stage boundaries"]
        capability = CapabilitySpec("pipeline", "implemented", "Pipeline graph lowering", conditions,
                                    ("Dynamic boundary shapes are unsupported",), evidence)
        catalog = CapabilityCatalog((capability, CapabilitySpec("dynamic", "unsupported", "Dynamic shapes"))).freeze()
        evidence.clear()
        conditions.clear()
        description = json.loads(catalog.to_json())
        self.assertEqual(description["availability"], "not_probed")
        self.assertEqual(description["capabilities"][1]["status"], "implemented")
        self.assertEqual(description["capabilities"][1]["evidence"][0]["status"], "not_run")
        self.assertEqual(catalog.get("pipeline").conditions, ("Requires explicit stage boundaries",))
        with self.assertRaises(RuntimeError):
            catalog.register(CapabilitySpec("later", "unsupported", "Later"))
        with self.assertRaises(TypeError):
            catalog.capabilities["later"] = capability

    def test_catalog_rejects_duplicate_names_and_unrecognized_claims(self):
        capability = CapabilitySpec("code", "implemented", "Source exists")
        with self.assertRaises(ValueError):
            CapabilityCatalog((capability, capability))
        with self.assertRaises(ValueError):
            CapabilitySpec("code", "hardware_available", "Not a supported implementation status")
        with self.assertRaises(ValueError):
            ValidationEvidence("runtime", "assumed", "Evidence must have a declared validation status")


if __name__ == "__main__":
    unittest.main()
