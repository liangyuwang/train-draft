"""Training guards retain normal Python lookup on mutable module metadata."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class TrainingModuleGuards(unittest.TestCase):
    def setUp(self):
        from torch import nn
        from tierweave.training.adapters.schema import ModuleSchema

        self.nn = nn
        self.schema = ModuleSchema

    def test_new_registration_changes_parallel_metadata(self):
        module = self.nn.Sequential(self.nn.Linear(2, 2), self.nn.Identity())
        schema = self.schema(module)
        module[1].parallel_group = self.nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
            schema.check_metadata()

    def test_in_place_getter_change_exposes_new_parallel_signature(self):
        schema = self.schema(self.nn.Identity())

        def changed_getattr(module, name):
            if name == "parallel_signature":
                return "new signature"
            raise AttributeError(name)

        getter = self.nn.Module.__getattr__
        self.addCleanup(setattr, getter, "__code__", getter.__code__)
        getter.__code__ = changed_getattr.__code__
        with self.assertRaisesRegex(RuntimeError, "parallel module declarations changed"):
            schema.check_metadata()

    def test_metadata_lookup_leaves_unrelated_child_name_alone(self):
        hashed = []

        class Name(str):
            def __hash__(self):
                hashed.append(self)
                return super().__hash__()

        module = self.nn.Sequential()
        module.add_module(Name("child"), self.nn.Identity())
        schema = self.schema(module)
        hashed.clear()
        schema.check_metadata()
        self.assertEqual(hashed, [])

    def test_class_shadowing_after_admission_changes_parallel_metadata(self):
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
