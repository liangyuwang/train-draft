"""Model adaptation, warm execution and shared Torch injection boundaries."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceAdapterTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt
        self.torch = torch
        torch.manual_seed(42)
        self.model = build_gpt(GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                       num_layers=2, max_seq_len=16)).eval()

    def engine(self, adapter=None):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.inference.engine.execution import InferenceEngine
        value = InferenceEngine(gpt_adapter(self.model) if adapter is None else adapter,
                                num_pages=16, page_size=2)
        self.addCleanup(value.close)
        return value

    def test_pure_scorer_needs_no_cache_schema_or_backend(self):
        from tierweave.inference import InferenceEngine, ModelLimits, ScoreSelection, TorchModelAdapter

        torch = self.torch
        model = torch.nn.Embedding(7, 7).eval()
        def kwargs(positions, cache):
            self.assertIsNone(positions)
            self.assertIsNone(cache)
            return {}

        adapter = TorchModelAdapter(model, limits=ModelLimits(7, 10), cache_specs=(), call_kwargs=kwargs,
                                    supports_score_full=True, prepare_backends=self.fail)
        tokens = torch.tensor([[3, 2, 3]])
        with InferenceEngine(adapter, num_pages=0) as engine:
            result = engine.score_full(tokens, selection=ScoreSelection(((0, 1),)))
            torch.testing.assert_close(result.values, model(tokens)[:, 1])
            self.assertNotIn("adapter.cache_backends", dict(engine.plan.persistent_bytes))

    def test_scorer_rejects_forward_bound_to_another_instance(self):
        from tierweave.inference import InferenceEngine, ModelLimits, ScoreSelection, TorchModelAdapter

        torch = self.torch
        model = torch.nn.Embedding.from_pretrained(torch.ones(4, 4)).eval()
        other = torch.nn.Embedding.from_pretrained(torch.full((4, 4), 2.)).eval()
        adapter = TorchModelAdapter(model, limits=ModelLimits(4, 8), cache_specs=(),
                                    call_kwargs=lambda positions, cache: {}, supports_score_full=True)
        tokens, selection = torch.tensor([[1, 2]]), ScoreSelection(((0, 1),))
        with InferenceEngine(adapter, num_pages=0) as engine:
            expected = engine.score_full(tokens, selection=selection).values
            torch.testing.assert_close(expected, model(tokens)[:, 1])
            with patch.object(model, "forward", other.forward):
                with self.assertRaisesRegex(RuntimeError, "implementation"):
                    engine.score_full(tokens, selection=selection)
            torch.testing.assert_close(engine.score_full(tokens, selection=selection).values, expected)

    def test_paged_only_attention_rejects_zero_pages_before_native_preparation(self):
        from tierweave.inference import InferenceEngine, gpt_adapter, plan_inference
        from tierweave.modeling.gpt import build_gpt, GPTComponents

        model = build_gpt(self.model.config, GPTComponents(attention="flashinfer")).eval()
        adapter = gpt_adapter(model, dtype=self.torch.float16)
        with patch.object(adapter, "prepare", side_effect=AssertionError("native preparation")):
            with self.assertRaisesRegex(ValueError, "score_full"):
                plan_inference(adapter, num_pages=0)
            with self.assertRaisesRegex(ValueError, "score_full"):
                InferenceEngine(adapter, num_pages=0)

    def test_explicit_recipe_must_match_runtime_weights_and_activation(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt.components.registry import bind_component_contract
        bind_component_contract(self.model.head.norm, "float16", mode="prefill")
        with self.assertRaisesRegex(ValueError, "selected contract"):
            gpt_adapter(self.model)
        adapter = gpt_adapter(self.model, dtype=self.torch.float16)
        self.assertEqual(adapter.output_dtype, self.torch.float16)
        self.assertEqual(adapter.cache_dtype, self.torch.float16)
        self.assertEqual(set(adapter.parameter_dtypes.values()), {self.torch.float16})

    def test_cached_execution_rejects_changed_child_order_before_append(self):
        engine = self.engine()
        engine.create("sequence")
        engine.prefill(("sequence",), self.torch.tensor([[1, 2]]))
        self.model.blocks._modules = dict(reversed(tuple(self.model.blocks._modules.items())))
        with self.assertRaisesRegex(RuntimeError, "structure"):
            engine.decode(("sequence",), self.torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("sequence"), 2)

    def test_warm_forward_reuses_discovery_and_prepared_parameter_injection(self):
        engine = self.engine()
        engine.create("warm")
        engine.prefill(("warm",), self.torch.tensor([[1, 2]]))
        with patch.object(self.model, "named_parameters", side_effect=AssertionError("parameter discovery")), \
                patch.object(self.model, "named_modules", side_effect=AssertionError("module discovery")), \
                patch.object(self.torch.func, "functional_call", side_effect=AssertionError("generic injection")):
            engine.decode(("warm",), self.torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("warm"), 3)

    def test_static_cache_requirements_are_not_rebuilt_during_forward(self):
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        from tierweave.modeling.gpt.components.attention.softmax import sdpa_attention
        calls = []

        def attention(config):
            module = sdpa_attention(config)
            declaration = module.cache_spec
            def counted(key):
                calls.append(key)
                return declaration(key)
            module.cache_spec = counted
            return module

        self.model = build_gpt(self.model.config, GPTComponents(attention=attention)).eval()
        engine = self.engine()
        prepared = tuple(calls)
        engine.create("warm")
        engine.prefill(("warm",), self.torch.tensor([[1, 2]]))
        engine.decode(("warm",), self.torch.tensor([[3]]))
        self.assertEqual(tuple(calls), prepared)

    def test_kernel_backend_is_prepared_shared_counted_and_closed_by_adapter(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        from tierweave.runtime.backends.device import prepare_device_operations
        prepared = []

        class Backend:
            def __init__(self, spec, dtype, operations, *, workspace_bytes, decode_graph_batch_sizes):
                self.nbytes = workspace_bytes * 2
                self.closed = False
                prepared.append(self)
            def close(self):
                self.closed = True

        model = build_gpt(self.model.config, GPTComponents(attention="flashinfer")).eval()
        options = {"flashinfer": {"workspace_bytes": 256}}
        adapter = gpt_adapter(model, dtype=self.torch.float16, backend_options=options)
        # Delayed preparation uses the inference configuration snapshot.
        options["flashinfer"]["workspace_bytes"] = 1024
        options.clear()
        self.assertEqual(adapter.nbytes, 0)
        with patch("tierweave.inference.backends.flashinfer.FlashInferBackend", Backend):
            adapter.resolve_execution(prepare_device_operations("cpu"), num_pages=8, page_size=2, max_batch_size=2)
            adapter.prepare(prepare_device_operations("cpu"))
        self.assertEqual(len(prepared), 1)
        self.assertEqual(len(adapter.cache_backends), 2)
        self.assertEqual(adapter.nbytes, 512)
        adapter.close()
        self.assertTrue(prepared[0].closed)
        self.assertEqual(adapter.nbytes, 0)

    def test_backend_options_reject_unselected_backends_and_invalid_options(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        from tierweave.runtime.backends.device import prepare_device_operations

        with self.assertRaisesRegex(ValueError, "selected"):
            gpt_adapter(build_gpt(self.model.config, GPTComponents(attention="sdpa")).eval(),
                        backend_options={"flashinfer": {"workspace_bytes": 256}})
        model = build_gpt(self.model.config, GPTComponents(attention="flashinfer")).eval()
        with self.assertRaisesRegex(ValueError, "selected"):
            gpt_adapter(model, backend_options={"flashinfr": {"workspace_bytes": 256}})
        with self.assertRaisesRegex(TypeError, "mappings"):
            gpt_adapter(model, backend_options={"flashinfer": 256})
        for options, error, message in (({"workspace_bytes": 0}, ValueError, "workspace_bytes"),
                                         ({"workspace_bytes": True}, ValueError, "workspace_bytes"),
                                         ({"workspace_byte": 256}, TypeError, "workspace_byte")):
            with self.subTest(options=options):
                adapter = gpt_adapter(model, dtype=self.torch.float16,
                                      backend_options={"flashinfer": options})
                with patch("tierweave.inference.backends.flashinfer._check_device") as device_check:
                    with self.assertRaisesRegex(error, message):
                        adapter.resolve_execution(prepare_device_operations("cpu"),
                                                  num_pages=8, page_size=2, max_batch_size=2)
                device_check.assert_not_called()
                self.assertEqual(adapter.nbytes, 0)

    def test_binding_layout_hook_and_scalar_changes_invalidate_prepared_adapter(self):
        from dataclasses import replace
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt.components.registry import bind_component_contract
        adapter = gpt_adapter(self.model)
        bind_component_contract(self.model.head.norm, "float32", mode="prefill")
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()
        del self.model.head.norm._tierweave_component_binding
        adapter.check()
        original = self.model.head.norm._tierweave_parameter_layout_contract
        self.model.head.norm._tierweave_parameter_layout_contract = replace(original, recipe="other.layout.v1")
        with self.assertRaisesRegex(RuntimeError, "layout"):
            adapter.check()
        self.model.head.norm._tierweave_parameter_layout_contract = original
        hook = self.model.register_forward_hook(lambda module, args, output: output)
        with self.assertRaisesRegex(RuntimeError, "hooks"):
            adapter.check()
        hook.remove()
        self.model.blocks[0].residual_dropout.p = 0.1
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            adapter.check()

    def test_diagnostic_counters_and_records_can_change_between_cached_calls(self):
        from dataclasses import dataclass
        from tierweave.inference.adapters import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits
        torch, reference = self.torch, self.model

        @dataclass(frozen=True)
        class Diagnostics:
            calls: int

        class ObservedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference
                self.calls = 0
                self.log_level = "info"
                self.diagnostics = Diagnostics(0)

            def forward(self, tokens, *, positions, cache):
                self.calls += 1
                self.diagnostics = Diagnostics(self.calls)
                return self.network(tokens, positions=positions, cache=cache)

        model = ObservedModel().eval()
        adapter = TorchModelAdapter(model, limits=ModelLimits(19, 16), cache_specs=reference.cache_specs())
        engine = self.engine(adapter)
        engine.create("observed")
        tokens = torch.tensor([[1, 2, 3, 4]])
        first = engine.prefill(("observed",), tokens[:, :2])
        model.log_level = "debug"
        second = engine.prefill(("observed",), tokens[:, 2:3])
        third = engine.decode(("observed",), tokens[:, 3:])
        with torch.no_grad():
            expected = reference(tokens)
        torch.testing.assert_close(torch.cat((first, second, third), dim=1), expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(model.calls, 3)
        self.assertEqual(model.diagnostics, Diagnostics(3))
        self.assertEqual(engine.cached_length("observed"), 4)

    def test_explicit_custom_computation_guard_rejects_change_before_append(self):
        from tierweave.inference.adapters import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits
        torch, reference = self.torch, self.model

        class ScaledModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference
                self.scale = 1.0

            def forward(self, tokens, *, positions, cache):
                return self.network(tokens, positions=positions, cache=cache) * self.scale

        model = ScaledModel().eval()
        adapter = TorchModelAdapter(model, limits=ModelLimits(19, 16), cache_specs=reference.cache_specs(),
                                    guard_attributes=(("", "scale"), ("network", "config")))
        engine = self.engine(adapter)
        engine.create("scaled")
        engine.prefill(("scaled",), torch.tensor([[1, 2]]))
        model.scale = 2.0
        with self.assertRaisesRegex(RuntimeError, "configuration attribute 'scale'"):
            engine.decode(("scaled",), torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("scaled"), 2)

    def test_nested_type_change_rejected_before_decode_appends_cache(self):
        from tierweave.inference.adapters import gpt_adapter

        self.model.options = (False,)
        engine = self.engine(gpt_adapter(self.model, guard_attributes=(("", "options"),)))
        engine.create("session")
        engine.prefill(("session",), self.torch.tensor([[1, 2]]))
        self.model.options = (0,)
        with self.assertRaisesRegex(RuntimeError, "configuration attribute 'options'"):
            engine.decode(("session",), self.torch.tensor([[3]]))
        self.assertEqual(engine.cached_length("session"), 2)

    def test_known_torch_computation_settings_remain_guarded(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        self.model = build_gpt(self.model.config, GPTComponents(norm="torch_rms_norm")).eval()
        adapter = gpt_adapter(self.model)
        for owner, name, changed in (
            (self.model.head.norm, "eps", 0.1),
            (self.model.head.norm, "normalized_shape", (4,)),
            (self.model.embedding.token, "max_norm", 1.0),
            (self.model.embedding.token, "norm_type", 1.0),
            (self.model.embedding.token, "padding_idx", 0),
            (self.model.blocks[0].mlp.activation, "approximate", "tanh"),
        ):
            with self.subTest(attribute=name):
                original = getattr(owner, name)
                setattr(owner, name, changed)
                with self.assertRaisesRegex(RuntimeError, f"configuration attribute '{name}'"):
                    adapter.check()
                setattr(owner, name, original)
                adapter.check()

    def test_gpt_configuration_cache_preparation_and_declared_guards_remain_fixed(self):
        from dataclasses import replace
        from tierweave.inference.adapters import gpt_adapter
        adapter = gpt_adapter(self.model)
        for owner, name, changed in (
            (self.model, "config", replace(self.model.config, norm_eps=0.1)),
            (self.model.blocks[0], "cache_key", "other"),
            (self.model, "cache_specs_static", False),
            (self.model.blocks[0].attention, "cache_spec_static", False),
            (self.model.embedding, "position_offset", 1),
        ):
            with self.subTest(attribute=name):
                original = getattr(owner, name)
                setattr(owner, name, changed)
                with self.assertRaisesRegex(RuntimeError, f"configuration attribute '{name}'"):
                    adapter.check()
                setattr(owner, name, original)
                adapter.check()

    def test_liger_guards_use_native_forward_fields_and_allow_backward_only_settings(self):
        from test_dense_backends import liger_substitutes
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        with liger_substitutes(self.torch):
            self.model = build_gpt(self.model.config, GPTComponents(norm="liger_rms_norm")).eval()
            adapter = gpt_adapter(self.model)
            norm = self.model.head.norm
            for name, changed in (("variance_epsilon", 0.1), ("offset", 1.0),
                                  ("casting_mode", "gemma"), ("row_mode", True)):
                with self.subTest(attribute=name):
                    original = getattr(norm, name)
                    setattr(norm, name, changed)
                    with self.assertRaisesRegex(RuntimeError, f"configuration attribute '{name}'"):
                        adapter.check()
                    setattr(norm, name, original)
            norm.in_place = True
            adapter.check()
            engine = self.engine(adapter)
            engine.create("liger")
            engine.prefill(("liger",), self.torch.tensor([[1, 2]]))
            engine.decode(("liger",), self.torch.tensor([[3]]))
            self.assertEqual(engine.cached_length("liger"), 3)

    def test_explicit_guards_require_existing_immutable_configuration(self):
        from tierweave.inference.adapters import gpt_adapter
        self.model.options = {"scale": 1.0}
        with self.assertRaisesRegex(TypeError, "immutable"):
            gpt_adapter(self.model, guard_attributes=(("", "options"),))
        with self.assertRaises(AttributeError):
            gpt_adapter(self.model, guard_attributes=(("", "missing"),))

    def test_declared_attribute_changed_before_adaptation_is_still_guarded(self):
        from tierweave.inference.adapters import gpt_adapter
        self.model.embedding.position_offset = 1
        adapter = gpt_adapter(self.model)
        adapter.check()
        self.model.embedding.position_offset = 2
        with self.assertRaisesRegex(RuntimeError, "configuration attribute 'position_offset'"):
            adapter.check()

    def test_adapter_is_explicit_and_external_model_needs_no_gpt_engine_api(self):
        from tierweave.inference.adapters import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits
        torch = self.torch
        reference = self.model

        class ExternalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference

            def forward(self, tokens, *, absolute_positions, history):
                return self.network(tokens, positions=absolute_positions, cache=history)

        model = ExternalModel().eval()
        self.assertFalse(hasattr(model, "config"))
        self.assertFalse(hasattr(model, "cache_specs"))
        adapter = TorchModelAdapter(model, limits=ModelLimits(19, 16), cache_specs=reference.cache_specs(),
                                    call_kwargs=lambda positions, cache: {"absolute_positions": positions, "history": cache})
        engine = self.engine(adapter)
        engine.create("external")
        tokens = torch.tensor([[1, 2, 3]])
        actual = engine.prefill(("external",), tokens)
        with torch.no_grad():
            expected = reference(tokens)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_adapter_ownership_rejects_two_engines_without_closing_the_first(self):
        from tierweave.inference.adapters import gpt_adapter
        from tierweave.inference.engine.execution import InferenceEngine
        adapter = gpt_adapter(self.model)
        engine = self.engine(adapter)
        with self.assertRaisesRegex(RuntimeError, "only one engine"):
            InferenceEngine(adapter, num_pages=16, page_size=2)
        engine.create("still-live")
        engine.prefill(("still-live",), self.torch.tensor([[1]]))

    def test_frozen_buffers_are_private_and_mutation_rejected(self):
        from tierweave.inference.adapters import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits
        torch = self.torch
        reference = self.model

        class BufferedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference
                self.register_buffer("offset", torch.ones(()))
                self.mutate = False

            def forward(self, tokens, *, positions, cache):
                result = self.network(tokens, positions=positions, cache=cache)
                if self.mutate:
                    self.offset.add_(1)
                return result + self.offset

        model = BufferedModel().eval()
        original = model.offset
        adapter = TorchModelAdapter(model, limits=ModelLimits(19, 16), cache_specs=reference.cache_specs())
        engine = self.engine(adapter)
        engine.create("one")
        engine.prefill(("one",), torch.tensor([[1]]))
        self.assertEqual(adapter.nbytes, original.element_size())
        self.assertIs(model.offset, original)
        # Exercise mutation inside forward, independently of configuration guards.
        engine.close()
        model.mutate = True
        adapter = TorchModelAdapter(model, limits=ModelLimits(19, 16), cache_specs=reference.cache_specs())
        engine = self.engine(adapter)
        engine.create("bad")
        with self.assertRaisesRegex(RuntimeError, "frozen computation buffer"):
            engine.prefill(("bad",), torch.tensor([[1]]))
        self.assertIs(model.offset, original)
        self.assertEqual(original.item(), 1)

    def test_frozen_buffers_keep_version_guards_under_outer_inference_mode(self):
        from tierweave.inference.adapters import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits
        from tierweave.runtime.backends.device import prepare_device_operations
        self.model.register_buffer("constant", self.torch.ones(()))
        adapter = TorchModelAdapter(self.model, limits=ModelLimits(19, 16), cache_specs=self.model.cache_specs())
        with self.torch.inference_mode():
            adapter.prepare(prepare_device_operations("cpu"))
        self.assertFalse(adapter._buffers["constant"].is_inference())
        self.assertEqual(adapter.nbytes, 4)
        adapter.close()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class SharedInjectionTests(unittest.TestCase):
    def test_kwargs_buffer_aliases_hooks_and_exception_restoration(self):
        import torch
        from tierweave.runtime.backends.module import ParameterInjection

        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2.0))
                self.tied = self.weight
                self.register_buffer("offset", torch.tensor(3.0))
            def forward(self, input, *, fail=False):
                if fail:
                    raise RuntimeError("injected failure")
                return input * self.weight + self.tied + self.offset

        module = Module()
        calls = []
        module.register_forward_hook(lambda module, args, output: calls.append(output))
        parameters = dict(module.named_parameters(remove_duplicate=False))
        buffer = module.offset
        injection = ParameterInjection(module, {name: name for name in parameters},
                                       modules=(module,), buffer_names=("offset",))
        weight = torch.tensor(5.0)
        result = injection({"weight": weight, "tied": weight}, torch.tensor(2.0), buffers={"offset": torch.tensor(7.0)})
        self.assertEqual(result.item(), 22)
        self.assertEqual(len(calls), 1)
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            injection({"weight": weight, "tied": weight}, torch.tensor(2.0),
                      buffers={"offset": torch.tensor(7.0)}, kwargs={"fail": True})
        self.assertIs(module.weight, parameters["weight"])
        self.assertIs(module.tied, parameters["tied"])
        self.assertIs(module.offset, buffer)

    def test_dynamic_attribute_module_retains_functional_call_fallback(self):
        import torch
        from tierweave.runtime.backends.module import ParameterInjection

        class Dynamic(torch.nn.Linear):
            def __getattr__(self, name):
                return super().__getattr__(name)

        module = Dynamic(2, 2)
        values = dict(module.named_parameters())
        injection = ParameterInjection(module, {name: name for name in values}, modules=(module,))
        self.assertIsNone(injection.slots)
        input = torch.ones(1, 2)
        with patch.object(torch.func, "functional_call", wraps=torch.func.functional_call) as fallback:
            torch.testing.assert_close(injection(values, input), module(input))
        fallback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
