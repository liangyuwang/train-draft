"""Training guards retain normal Python lookup on mutable module metadata."""
import importlib.util
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class TrainingModuleGuards(unittest.TestCase):
    def setUp(self):
        from torch import nn
        from tierweave.training.adapters.schema import ModuleSchema

        self.nn = nn
        self.schema = ModuleSchema

    def test_ordinary_block_skips_negative_lookups_but_observes_new_registrations(self):
        from tierweave.training.adapters.schema import _FIELDS

        module = self.nn.Sequential(self.nn.Linear(2, 2), self.nn.Identity())
        schema = self.schema(module)
        code = self.nn.Module.__getattr__.__code__
        lookups = []

        def observe(frame, event, arg):
            if event == "call" and frame.f_code is code and frame.f_locals["name"] in _FIELDS:
                lookups.append(frame.f_locals["name"])

        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            schema.check_metadata()
        finally:
            sys.setprofile(previous)
        if getattr(sys.modules.get("torch.fx._symbolic_trace"), "_orig_module_getattr", None) is self.nn.Module.__getattr__:
            self.assertEqual(lookups, [])
        module[1].parallel_group = self.nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
            schema.check_metadata()

    def test_class_shadowing_after_admission_falls_back_to_normal_lookup(self):
        class Base(self.nn.Identity):
            pass

        class Child(Base):
            pass

        module = Child()
        schema = self.schema(module)
        with patch.object(Base, "parallel_group", property(lambda self: "new group"), create=True):
            with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
                schema.check_metadata()
        schema.check_metadata()
        module.parallel_group = "new group"
        with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
            schema.check_metadata()

    def test_preexisting_torch_getattr_patch_stays_dynamic(self):
        original = self.nn.Module.__getattr__

        def dynamic(module, field):
            if field == "parallel_group" and module.__dict__.get("show_group"):
                return "new group"
            return original(module, field)

        with patch.object(self.nn.Module, "__getattr__", dynamic):
            module = self.nn.Identity()
            schema = self.schema(module)
            module.show_group = True
            with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
                schema.check_metadata()

    def test_dynamic_check_can_install_descriptor_on_later_child(self):
        class Later(self.nn.Identity):
            pass

        class Provider(self.nn.Identity):
            def __getattr__(self, name):
                if name == "parallel_group" and self.__dict__.get("armed"):
                    Later.parallel_group = property(lambda self: "new group")
                return super().__getattr__(name)

        first = Provider()
        schema = self.schema(self.nn.Sequential(first, Later()))
        first.armed = True
        with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
            schema.check_metadata()

    def test_custom_meta_and_registry_use_live_lookup(self):
        class Meta(type):
            __hash__ = None

        class Unknown(self.nn.Identity, metaclass=Meta):
            pass

        class DynamicRegistry(dict):
            def __contains__(self, key):
                return key == "parallel_group" or super().__contains__(key)

            def __getitem__(self, key):
                if key == "parallel_group":
                    return "new group"
                return super().__getitem__(key)

        for module in (Unknown(), self.nn.Identity()):
            with self.subTest(module=type(module).__name__):
                schema = self.schema(module)
                module._modules = DynamicRegistry()
                with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
                    schema.check_metadata()
