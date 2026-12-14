"""The one block resolver keeps storage, layout and adapter contracts coherent."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
import warnings

from tierweave.configuration import EFFECT_DOMAINS
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.core.precision import AdapterComputePrecision, AdapterPhasePrecision
from tierweave.training.policy.contracts import AdapterPrecisionProfile
from tierweave.runtime import Residency
from tierweave.training import (
    BlockConfig, OffloadPolicy, OptimizerConfig, ParameterSpec, PrecisionPolicy,
    apply_block_config, get_precision_registry,
)


def inputs():
    return ((ParameterLayoutSpec("weight", (2, 2), 0, "dense_dp/0"),),
            {"weight": ParameterSpec("weight")})


class BlockPrecisionConfigTests(unittest.TestCase):
    def apply(self, configs, *, uses=None, default=BlockConfig(), metadata=None):
        layout, specs = metadata or inputs()
        return apply_block_config(layout, specs, uses or {"block": ("weight",)}, configs, default=default)

    def test_cpu_reduction_preserves_device_accumulator_precision_and_disagrees_across_aliases(self):
        config = BlockConfig(offload=OffloadPolicy(gradient_reduction_device="cpu"),
                             precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))
        result = self.apply({"block": config})
        for record in (*result.parameters, result.parameter_specs["weight"], *result.precisions["block"].parameters):
            self.assertEqual((record.gradient_residency, record.effective_gradient_reduction_device,
                              record.grad_storage_dtype), ("device", "cpu", "bfloat16"))
        with self.assertRaisesRegex(ValueError, "Shared parameter"):
            self.apply({"block": config, "alias": replace(config, offload=OffloadPolicy())},
                       uses={"block": ("weight",), "alias": ("weight",)})

    def test_defaults_inherit_and_results_are_immutable(self):
        layout, specs = inputs()
        result = self.apply({})
        self.assertEqual(result.parameters, layout)
        self.assertEqual(result.parameter_specs, specs)
        record = result.precisions["block"].to_dict()["parameters"][0]
        self.assertEqual((record["weight_dtype"], record["master_weight_dtype"], record["gradient_add_dtype"]),
                         ("bfloat16", "float32", "float32"))
        with self.assertRaises(TypeError):
            result.parameter_specs["weight"] = specs["weight"]
        json.dumps(result.precisions["block"].to_dict())

    def test_new_policy_updates_layout_store_and_optimizer_in_one_pass(self):
        source_layout, source_specs = inputs()
        config = BlockConfig(offload=[], precision=PrecisionPolicy(
            weight_dtype="float16", grad_storage_dtype="bfloat16", muon_orthogonal_dtype="bfloat16"))
        with self.assertWarnsRegex(RuntimeWarning, "Block 'block'.*every FP32 addition"):
            result = self.apply({"block": config})
        layout, spec = result.parameters[0], result.parameter_specs["weight"]
        self.assertEqual((layout.dtype, spec.dtype), ("float16", "float16"))
        self.assertEqual((layout.grad_storage_dtype, spec.grad_storage_dtype), ("bfloat16", "bfloat16"))
        self.assertEqual((spec.master_weight_residency, spec.optimizer_state_residency), ("device", "device"))
        self.assertEqual(spec.optimizer.orthogonal_dtype, "bfloat16")
        self.assertEqual(result.precisions["block"].parameters[0].muon_orthogonal_dtype, "bfloat16")
        self.assertEqual((source_layout[0].dtype, source_specs["weight"].dtype), ("bfloat16", "bfloat16"))

    def test_block_precision_fields_inherit_default_individually(self):
        default = BlockConfig(offload=[], precision=PrecisionPolicy(weight_dtype="float32", muon_orthogonal_dtype="bfloat16"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = self.apply({"block": BlockConfig(precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))}, default=default)
        spec = result.parameter_specs["weight"]
        self.assertEqual((spec.dtype, spec.grad_storage_dtype, spec.optimizer.orthogonal_dtype),
                         ("float32", "bfloat16", "bfloat16"))
        self.assertEqual(spec.master_weight_residency, "device")

    def test_placement_does_not_override_explicit_gradient_precision(self):
        for policy in (OffloadPolicy(), OffloadPolicy.from_components([])):
            with self.subTest(policy=policy), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = self.apply({"block": BlockConfig(offload=policy, precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))})
                self.assertEqual(result.parameter_specs["weight"].grad_storage_dtype, "bfloat16")

    def test_placement_inherits_existing_gradient_dtype_without_a_precision_override(self):
        layout, specs = inputs()
        metadata = ((replace(layout[0], grad_storage_dtype="bfloat16"),),
                    {"weight": replace(specs["weight"], grad_storage_dtype="bfloat16")})
        with self.assertWarnsRegex(RuntimeWarning, "every FP32 addition"):
            result = self.apply({"block": BlockConfig(offload=[])}, metadata=metadata)
        self.assertEqual(result.parameters[0].grad_storage_dtype, "bfloat16")
        self.assertEqual(result.parameter_specs["weight"].grad_storage_dtype, "bfloat16")
        self.assertEqual(result.parameter_specs["weight"].master_weight_residency, "device")

    def test_gradient_precision_rejects_invalid_dtype_values(self):
        for dtype in (True, 32, "float16", "float64", "bf16"):
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                PrecisionPolicy(grad_storage_dtype=dtype)

    def test_cpu_gradient_rejects_bf16_in_new_entry_point(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            config = BlockConfig(offload=["grad"], precision=PrecisionPolicy(grad_storage_dtype="bfloat16"))
        with self.assertRaisesRegex(ValueError, "CPU gradients require float32"):
            self.apply({"block": config})

    def test_equivalent_shared_uses_have_one_effective_precision(self):
        result = self.apply({"b": BlockConfig(precision=PrecisionPolicy(weight_dtype="bfloat16"))},
                            uses={"a": ("weight",), "b": ("weight",)})
        self.assertEqual(result.precisions["a"], result.precisions["b"])
        for config in (BlockConfig(precision=PrecisionPolicy(weight_dtype="float32")),
                       BlockConfig(offload=[]),
                       BlockConfig(precision=PrecisionPolicy(muon_orthogonal_dtype="bfloat16"))):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "Shared parameter.*conflicting"):
                self.apply({"b": config}, uses={"a": ("weight",), "b": ("weight",)})

    def test_partial_registries_and_unknown_keys_cannot_hide_shared_conflicts(self):
        layout, specs = inputs()
        for uses, configs in (({"block": ()}, {}), ({"block": ("missing",)}, {}),
                              ({"block": ("weight",)}, {"unknown": BlockConfig()})):
            with self.subTest(uses=uses), self.assertRaises(ValueError):
                apply_block_config(layout, specs, uses, configs)

    def test_mismatched_layout_is_rejected_unless_overridden_consistently(self):
        layout, specs = inputs()
        metadata = (layout, {"weight": replace(specs["weight"], dtype="float32")})
        with self.assertRaisesRegex(ValueError, "layout/store dtype"):
            self.apply({}, metadata=metadata)
        result = self.apply({"block": BlockConfig(precision=PrecisionPolicy(weight_dtype="float16"))}, metadata=metadata)
        self.assertEqual(result.parameters[0].dtype, result.parameter_specs["weight"].dtype)

    def test_adamw_record_has_no_muon_precision(self):
        layout, specs = inputs()
        metadata = ((replace(layout[0], state_names=("first_moment", "second_moment")),),
                    {"weight": replace(specs["weight"], optimizer=OptimizerConfig(kind="adamw"))})
        result = self.apply({"block": BlockConfig(precision=PrecisionPolicy(muon_orthogonal_dtype="bfloat16"))}, metadata=metadata)
        self.assertIsNone(result.precisions["block"].parameters[0].muon_orthogonal_dtype)
        self.assertEqual(result.parameter_specs["weight"].optimizer.orthogonal_dtype, "float32")

    def test_bind_requires_real_adapter_acknowledgement(self):
        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "local": AdapterComputePrecision("test.recipe.v1", inputs={"weight": "bfloat16"})})})
        result = self.apply({"block": BlockConfig(adapter=profile)})
        block = SimpleNamespace(parameter_keys=("weight",))
        call = Invocation("block", block)
        with self.assertRaisesRegex(ValueError, "precision_profile"):
            result.bind_invocations((call,))
        block.precision_profile = profile
        resolved = result.bind_invocations((call,))
        self.assertEqual(resolved[0].precision, result.precisions["block"])
        self.assertIsNone(call.precision)

    def test_declared_weight_port_must_match_storage_without_implicit_cast(self):
        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "local": AdapterComputePrecision("test.recipe.v1", inputs={"weight": "float32"})})})
        result = self.apply({"block": BlockConfig(adapter=profile)})
        call = Invocation("block", SimpleNamespace(parameter_keys=("weight",), precision_profile=profile))
        with self.assertRaisesRegex(ValueError, "input weight.*disagrees"):
            result.bind_invocations((call,))

    def test_binding_default_policy_inherits_adapter_own_profile(self):
        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "local": AdapterComputePrecision("test.recipe.v1", inputs={"weight": "bfloat16"})})})
        call = Invocation("block", SimpleNamespace(parameter_keys=("weight",), precision_profile=profile))
        bound = self.apply({}).bind_invocations((call,))
        self.assertEqual(bound[0].precision.adapter, profile)

    def test_functional_adapter_exposes_declared_recipe_without_reconfiguring_module(self):
        from tierweave.training.adapters.functional import FunctionalBlock

        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "local": AdapterComputePrecision("test.recipe.v1", inputs={"weight": "bfloat16"})})})
        module = SimpleNamespace(named_parameters=lambda **_: (("w", object()),), named_buffers=lambda: ())
        block = FunctionalBlock(module, {"w": "weight"}, precision_profile=profile)
        self.assertIs(block.module, module)
        self.assertEqual(self.apply({}).bind_invocations((Invocation("block", block),))[0].precision.adapter, profile)
        with self.assertRaises(AttributeError):
            block.precision_profile = None
        with self.assertRaises(TypeError):
            FunctionalBlock(module, {"w": "weight"}, precision_profile={})

    def test_misspelled_parameter_port_does_not_bypass_dtype_validation(self):
        profile = AdapterPrecisionProfile({"forward": AdapterPhasePrecision({
            "local": AdapterComputePrecision("test.recipe.v1", inputs={"weight:typo": "float32"})})})
        call = Invocation("block", SimpleNamespace(parameter_keys=("weight",), precision_profile=profile))
        with self.assertRaisesRegex(ValueError, "unknown parameter port"):
            self.apply({}).bind_invocations((call,))

    def test_precision_registry_is_exportable_without_tensor_imports(self):
        registry = get_precision_registry()
        self.assertTrue(registry.validate({}).valid)
        self.assertTrue(all(value is None for value in registry.validate({}).resolved.values()))
        self.assertFalse(registry.validate({"precision.weight_dtype": "float8_e4m3fn"}).valid)
        self.assertFalse(registry.validate({"precision.norm_dtype": "float64"}).valid)
        result = registry.parse_json('{"precision.grad_storage_dtype": "bfloat16"}')
        self.assertTrue(result.valid)
        self.assertEqual([issue.code for issue in result.warnings], ["bf16_gradient_accumulation"])
        self.assertEqual(json.loads(registry.to_json())["name"], "tierweave.training.precision")

    def test_precision_effects_distinguish_weight_accumulator_and_matrix_precision(self):
        document = json.loads(get_precision_registry().to_json())
        options = {option["name"]: option for option in document["options"]}
        expected_memory = {"weight_dtype": "conditional", "grad_storage_dtype": "changes",
                           "muon_orthogonal_dtype": "conditional"}
        self.assertEqual(set(options), {f"precision.{name}" for name in expected_memory})
        for name, memory in expected_memory.items():
            with self.subTest(option=name):
                option = options[f"precision.{name}"]
                effects = {effect["domain"]: effect for effect in option["effects"]}
                self.assertEqual(set(effects), set(EFFECT_DOMAINS))
                self.assertEqual({domain: effect["impact"] for domain, effect in effects.items()}, {
                    "update_semantics": "changes", "numerics": "changes", "reproducibility": "unknown",
                    "memory": memory, "performance": "conditional",
                })
                self.assertIsNone(option["default"])
                self.assertEqual(option["scope"], "block")
                for domain in ("update_semantics", "numerics", "memory", "performance"):
                    self.assertTrue(effects[domain]["conditions"], (name, domain))
                for choice in option["choices"]:
                    self.assertTrue(get_precision_registry().validate({option["name"]: choice}).valid)
                    self.assertEqual(PrecisionPolicy(**{name: choice}).to_dict()[name], choice)

    def test_inherited_or_identical_precision_has_identical_effective_records(self):
        baseline = self.apply({})
        explicit = self.apply({"block": BlockConfig(precision=PrecisionPolicy(
            weight_dtype="bfloat16", grad_storage_dtype="float32", muon_orthogonal_dtype="float32"))})
        self.assertEqual(explicit.parameters, baseline.parameters)
        self.assertEqual(explicit.parameter_specs, baseline.parameter_specs)
        self.assertEqual(explicit.precisions, baseline.precisions)


if __name__ == "__main__":
    unittest.main()
