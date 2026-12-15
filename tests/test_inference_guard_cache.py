"""Prepared inference guards avoid rediscovery while observing live mutations."""
from collections import OrderedDict
from dataclasses import dataclass, field, replace
import importlib.util
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceGuardCacheTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        self.torch = torch
        self.model = build_gpt(GPTConfig(vocab_size=19, hidden_size=8, num_heads=2,
                                       num_layers=1, max_seq_len=16)).eval()

    def adapter(self, module=None, **kwargs):
        from tierweave.inference.adapters.functional import TorchModelAdapter
        from tierweave.inference.contracts import ModelLimits

        adapter = TorchModelAdapter(self.model if module is None else module,
            limits=ModelLimits(19, 16), cache_specs=self.model.cache_specs(), **kwargs)
        self.addCleanup(adapter.close)
        return adapter

    def test_warm_checks_reuse_attribute_and_static_layout_plans(self):
        from tierweave.inference.adapters import guards

        adapter = self.adapter(guard_attributes=(("", "config"),))
        adapter.check()
        metadata = set(guards._METADATA) | {
            "parameter_layout_contract", "_tierweave_parameter_layout_contract"}
        negative_lookups = []
        code = self.torch.nn.Module.__getattr__.__code__

        def observe(frame, event, arg):
            if event == "call" and frame.f_code is code and frame.f_locals["name"] in metadata:
                negative_lookups.append(frame.f_locals["name"])

        # Diagnostic writes do not invalidate computation guards.
        self.model.calls = 7
        self.model.log_level = "debug"
        previous = sys.getprofile()
        try:
            with patch.object(self.model, "named_modules", side_effect=AssertionError("module discovery")), \
                    patch.object(self.model, "named_parameters", side_effect=AssertionError("parameter discovery")), \
                    patch.object(guards, "is_dataclass", side_effect=AssertionError("configuration discovery")), \
                    patch.object(guards, "get_parameter_layout_contract", side_effect=AssertionError("layout discovery")):
                sys.setprofile(observe)
                adapter.check()
                adapter.check()
        finally:
            sys.setprofile(previous)
        self.assertEqual(negative_lookups, [])

    def test_missing_metadata_added_on_instance_or_class_is_observed(self):
        adapter = self.adapter()
        adapter.check()
        with patch.object(self.model, "parallel_group", object(), create=True):
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        adapter.check()
        with patch.object(type(self.model), "parallel_group", object(), create=True):
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        adapter.check()

    def test_class_forward_change_is_observed(self):
        adapter = self.adapter()
        adapter.check()
        original = type(self.model).forward

        def changed(module, *args, **kwargs):
            return original(module, *args, **kwargs)

        with patch.object(type(self.model), "forward", changed):
            with self.assertRaisesRegex(RuntimeError, "implementation"):
                adapter.check()
        adapter.check()

    def test_method_checks_preserve_the_effective_receiver(self):
        from copy import deepcopy

        adapter = self.adapter()
        token, block = self.model.embedding.token, self.model.blocks[0]
        for owner, name, message in ((token, "forward", "implementation"), (block, "cache_specs", "metadata")):
            original = getattr(owner, name)
            other = getattr(deepcopy(owner), name)
            self.assertIs(original.__func__, other.__func__)
            with self.subTest(name=name), patch.object(owner, name, original):
                adapter.check()
                for changed in (other, original.__func__):
                    setattr(owner, name, changed)
                    with self.assertRaisesRegex(RuntimeError, message):
                        adapter.check()
            adapter.check()

    def test_dynamic_method_lookup_rechecks_receiver(self):
        token = self.model.embedding.token
        original = token.forward
        current = original
        with patch.object(type(token), "forward", property(lambda module: current)):
            adapter = self.adapter()
            adapter.check()
            current = original.__func__.__get__(self.torch.nn.Embedding(19, 8))
            with self.assertRaisesRegex(RuntimeError, "implementation"):
                adapter.check()

    def test_callable_identity_and_declared_function_are_both_guarded(self):
        class Wrapper:
            def __init__(self, method):
                self.__func__ = method.__func__
                self.__self__ = method.__self__

            def __call__(self, *args, **kwargs):
                return self.__func__(self.__self__, *args, **kwargs)

        token = self.model.embedding.token
        original = token.forward
        token.forward = Wrapper(original)
        adapter = self.adapter()
        adapter.check()
        for changed in (Wrapper(original), staticmethod(original.__func__), original.__func__):
            with patch.object(token, "forward", changed), self.assertRaisesRegex(RuntimeError, "implementation"):
                adapter.check()
        for name in ("__func__", "__self__"):
            with patch.object(token.forward, name, object()), self.assertRaisesRegex(RuntimeError, "implementation"):
                adapter.check()
        adapter.check()

    def test_removed_class_metadata_is_observed(self):
        cls = type(self.model)
        group = object()
        with patch.object(cls, "parallel_group", group, create=True):
            adapter = self.adapter()
            del cls.parallel_group
            try:
                with self.assertRaisesRegex(RuntimeError, "metadata"):
                    adapter.check()
            finally:
                cls.parallel_group = group
            adapter.check()

    def test_custom_metadata_identity_is_evaluated_once_per_check(self):
        original, changed = object(), object()

        class Metadata:
            changed = False

            @property
            def __func__(self):
                value = changed if self.changed else original
                self.changed = False
                return value

        metadata = Metadata()
        self.model.parallel_group = metadata
        adapter = self.adapter()
        adapter.check()
        metadata.changed = True
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()
        adapter.check()

    def test_custom_instance_dictionary_cannot_hide_changed_metadata_or_layout(self):
        owner = self.model.head.norm
        original = owner._tierweave_parameter_layout_contract
        adapter = self.adapter()

        class MisleadingDict(dict):
            def get(self, key, default=None):
                if key == "_tierweave_parameter_layout_contract":
                    return original
                if key == "parallel_group":
                    return default
                return super().get(key, default)

        self.model.__dict__ = MisleadingDict(self.model.__dict__)
        owner.__dict__ = MisleadingDict(owner.__dict__)
        adapter.check()
        self.model.parallel_group = "new-group"
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()
        del self.model.parallel_group
        owner._tierweave_parameter_layout_contract = replace(original, recipe="changed.layout.v1")
        with self.assertRaisesRegex(RuntimeError, "layout"):
            adapter.check()

    def test_descriptor_configuration_remains_live(self):
        torch, reference = self.torch, self.model

        class Scaled(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference
                self._scale = 1.0

            @property
            def scale(self):
                return self._scale

            def forward(self, tokens, *, positions, cache):
                return self.network(tokens, positions=positions, cache=cache) * self.scale

        model = Scaled().eval()
        adapter = self.adapter(model, guard_attributes=(("", "scale"),))
        adapter.check()
        model._scale = 2.0
        with self.assertRaisesRegex(RuntimeError, "configuration.*scale"):
            adapter.check()
        model._scale = 1.0
        adapter.check()
        with patch.object(Scaled, "scale", property(lambda self: 3.0)):
            with self.assertRaisesRegex(RuntimeError, "configuration.*scale"):
                adapter.check()

    def test_new_class_descriptor_cannot_hide_behind_absent_metadata(self):
        adapter = self.adapter()
        adapter.check()
        with patch.object(type(self.model), "parallel_group", property(lambda module: "new-group"), create=True):
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        adapter.check()

    def test_class_metadata_gaining_descriptor_behavior_is_observed(self):
        class Metadata:
            pass

        value = Metadata()
        with patch.object(type(self.model), "parallel_group", value, create=True):
            adapter = self.adapter()
            adapter.check()
            with patch.object(Metadata, "__get__", lambda descriptor, owner, cls: "resolved-group", create=True):
                with self.assertRaisesRegex(RuntimeError, "metadata"):
                    adapter.check()
            adapter.check()

    def test_instance_metadata_normalization_remains_live(self):
        class Metadata:
            pass

        value = Metadata()
        self.model.parallel_group = value
        adapter = self.adapter()
        adapter.check()
        with patch.object(value, "__func__", object(), create=True):
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        adapter.check()

    def test_bound_forward_identity_ignores_function_object_func_attribute(self):
        adapter = self.adapter()
        adapter.check()
        function = type(self.model).forward
        with patch.object(function, "__func__", object(), create=True):
            # The bound method still identifies this original function, rather
            # than the unrelated attribute added to the raw class function.
            self.assertIs(self.model.forward.__func__, function)
            adapter.check()

    def test_class_metadata_shadowed_by_unchanged_instance_value_is_allowed(self):
        value = object()
        self.model.parallel_group = value
        adapter = self.adapter()
        with patch.object(type(self.model), "parallel_group", object(), create=True):
            adapter.check()
            self.model.parallel_group = object()
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
            self.model.parallel_group = value
            adapter.check()

    def test_replaced_instance_dictionary_is_read_without_freezing_its_identity(self):
        self.model.parallel_group = None
        adapter = self.adapter()
        self.model.__dict__ = dict(self.model.__dict__)
        adapter.check()
        self.model.__dict__ = {**self.model.__dict__, "parallel_group": "changed"}
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()

    def test_class_change_preserves_effective_lookup_checks(self):
        original = type(self.model)

        class Compatible(original):
            pass

        class Changed(original):
            parallel_group = object()

        adapter = self.adapter()
        try:
            self.model.__class__ = Compatible
            adapter.check()
            self.model.__class__ = Changed
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        finally:
            self.model.__class__ = original
        adapter.check()

    def test_changed_class_mro_cannot_reuse_absent_metadata(self):
        original = type(self.model)

        class InitialMixin:
            pass

        class ChangedMixin:
            parallel_group = object()

        class Model(InitialMixin, original):
            pass

        self.model.__class__ = Model
        adapter = self.adapter()
        adapter.check()
        try:
            Model.__bases__ = (ChangedMixin, original)
            with self.assertRaisesRegex(RuntimeError, "metadata"):
                adapter.check()
        finally:
            Model.__bases__ = (InitialMixin, original)
        adapter.check()

    def test_custom_attribute_lookup_retains_dynamic_validation(self):
        torch, reference = self.torch, self.model

        class Dynamic(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = reference
                self._parallel = None

            def __getattr__(self, name):
                if name == "parallel_group":
                    return self.__dict__["_parallel"]
                return super().__getattr__(name)

            def forward(self, tokens, *, positions, cache):
                return self.network(tokens, positions=positions, cache=cache)

        model = Dynamic().eval()
        adapter = self.adapter(model)
        adapter.check()
        model._parallel = object()
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()
        model._parallel = None
        adapter.check()

    def test_late_custom_attribute_lookup_invalidates_cached_absence(self):
        adapter = self.adapter()
        adapter.check()
        ordinary = self.torch.nn.Module.__getattr__

        def changed(module, name):
            if name == "parallel_group":
                return "new-group"
            return ordinary(module, name)

        with patch.object(type(self.model), "__getattr__", changed):
            with self.assertRaises(RuntimeError):
                adapter.check()
        adapter.check()

    def test_same_parameter_identity_does_not_hide_shape_changes(self):
        adapter = self.adapter()
        adapter.check()
        parameter = self.model.embedding.token.weight
        original = parameter.data
        try:
            parameter.data = original.reshape(-1)
            with self.assertRaisesRegex(RuntimeError, "schema|layout"):
                adapter.check()
        finally:
            parameter.data = original
        adapter.check()

    def test_static_layout_change_or_new_provider_invalidates_cached_layout(self):
        owner = self.model.head.norm
        original = owner._tierweave_parameter_layout_contract
        changed = replace(original, recipe="changed.layout.v1")
        adapter = self.adapter()
        adapter.check()
        with patch.object(owner, "_tierweave_parameter_layout_contract", changed):
            with self.assertRaisesRegex(RuntimeError, "layout"):
                adapter.check()
        adapter.check()
        with patch.object(owner, "parameter_layout_contract", lambda: changed, create=True):
            with self.assertRaisesRegex(RuntimeError, "layout"):
                adapter.check()
        adapter.check()

    def test_dynamic_layout_provider_is_checked_on_every_call(self):
        owner = self.model.head.norm
        original = owner._tierweave_parameter_layout_contract
        state = {"calls": 0, "contract": original}

        def declaration():
            state["calls"] += 1
            return state["contract"]

        owner.parameter_layout_contract = declaration
        adapter = self.adapter()
        for _ in range(2):
            before = state["calls"]
            adapter.check()
            self.assertGreater(state["calls"], before)
        state["contract"] = replace(original, recipe="changed.layout.v1")
        with self.assertRaisesRegex(RuntimeError, "layout"):
            adapter.check()

    def test_registry_replacement_and_hook_order_preserve_existing_semantics(self):
        self.model.register_forward_hook(lambda module, args, output: output)
        self.model.register_forward_hook(lambda module, args, output: output)
        adapter = self.adapter()
        self.model._modules = dict(self.model._modules)
        self.model._forward_hooks = OrderedDict(self.model._forward_hooks)
        adapter.check()
        self.model._forward_hooks = OrderedDict(reversed(tuple(self.model._forward_hooks.items())))
        with self.assertRaisesRegex(RuntimeError, "hooks"):
            adapter.check()


class PreparedDecodeGuardTests(InferenceGuardCacheTests):
    """Exercise the same mutation contracts with local replay admission enabled."""

    def adapter(self, module=None, **kwargs):
        adapter = super().adapter(module, **kwargs)
        adapter._guards.enable_decode_guard()
        adapter.check()
        return adapter

    def test_warm_hit_and_same_length_child_registry_replacement(self):
        adapter = self.adapter()
        native = getattr(getattr(self.torch._C, "_dynamo", None), "guards", None)
        if sys.implementation.name == "cpython" and hasattr(native, "dict_version"):
            self.assertIsNotNone(adapter._guards._decode_guard)
            with patch.object(adapter._guards, "_attribute_classes_current", side_effect=AssertionError("full check")):
                adapter.check()
        children = self.model._modules
        with patch.dict(children, head=self.torch.nn.Identity().eval()):
            with self.assertRaisesRegex(RuntimeError, "structure"):
                adapter.check()
        adapter.check()
        self.model._modules = dict(children)
        adapter.check()
        self.model._modules["head"] = self.torch.nn.Identity().eval()
        with self.assertRaisesRegex(RuntimeError, "structure"):
            adapter.check()

    def test_external_configuration_owner_keeps_live_checks(self):
        from types import SimpleNamespace

        owner = SimpleNamespace(scale=1.0)
        adapter = self.adapter()
        adapter._guards.add_attributes(owner, ("scale",))
        adapter.check()
        self.assertIsNone(adapter._guards._decode_guard)
        owner.scale = 2.0
        with self.assertRaisesRegex(RuntimeError, "configuration attribute 'scale'"):
            adapter.check()

    def test_copy_into_empty_registry_is_observed(self):
        adapter = self.adapter()
        adapter.check()
        buffers = self.model._buffers
        self.assertFalse(buffers)
        buffers.update({"unexpected": self.torch.tensor(1)})
        with self.assertRaisesRegex(RuntimeError, "structure"):
            adapter.check()
        buffers.clear()
        adapter.check()

    def test_unavailable_dictionary_revision_uses_ordinary_checks(self):
        adapter = self.adapter()
        adapter._guards._decode_guard = None
        with patch.object(adapter._guards, "_decode_revision", side_effect=RuntimeError("unavailable")):
            adapter.check()
        self.assertIsNone(adapter._guards._decode_guard)
        with self.model.register_forward_hook(lambda *args: None):
            with self.assertRaisesRegex(RuntimeError, "hooks"):
                adapter.check()

    def test_tuple_replacement_preserves_nested_types_and_record_identity(self):
        @dataclass(frozen=True)
        class Option:
            enabled: bool = field(compare=False)

        option = Option(False)
        self.model.setting = (option, (False, 4))
        adapter = self.adapter(guard_attributes=(("", "setting"),))
        self.model.setting = (option, (False, 4))
        adapter.check()
        for setting in ((Option(True), (False, 4)), (option, (0, 4)), (option, (False, 4.0)),
                        (option, (False, self.torch.tensor(4))), (option, (False,))):
            with self.subTest(setting=setting):
                self.model.setting = setting
                with self.assertRaisesRegex(RuntimeError, "configuration attribute 'setting'"):
                    adapter.check()

    def test_global_hook_is_observed_after_warm_hit(self):
        adapter = self.adapter()
        adapter.check()
        with self.torch.nn.modules.module.register_module_forward_hook(lambda *args: None):
            with self.assertRaisesRegex(RuntimeError, "hooks"):
                adapter.check()
        adapter.check()


if __name__ == "__main__":
    unittest.main()
