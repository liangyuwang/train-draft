"""Regression tests for source-only dependency and compatibility validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_structure import check_repository


class StructureCheckerTests(unittest.TestCase):
    def check(self, files):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            complete = {"tierweave/__init__.py": "", "tierweave/core/__init__.py": "", **files}
            for name, contents in complete.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(contents, encoding="utf-8")
            return check_repository(root)

    def test_explicit_reexports_and_private_named_imports_are_valid(self):
        report = self.check({
            "tierweave/core/types.py": "class Task: pass\nclass Internal: pass\n__all__ = ('Task',)\n",
            "tierweave/core/__init__.py": "from .types import Task as Task\n__all__ = ('Task',)\n",
            "tierweave/__init__.py": "from .core import Task\n__all__ = ('Task',)\n",
            "tierweave/core/consumer.py": "from .types import Internal\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_missing_modules_names_and_reexports_report_source_locations(self):
        report = self.check({
            "tierweave/core/types.py": "class Task: pass\n",
            "tierweave/core/__init__.py": "from .types import Missing as Alias\n__all__ = ('Alias', 'Absent')\n",
            "tests/test_consumer.py": "from tierweave.missing import Task\nfrom tierweave.core import Undefined\n",
        })
        codes = {diagnostic.code for diagnostic in report.diagnostics}
        self.assertTrue({"import", "import-name", "export"} <= codes)
        self.assertTrue(any(diagnostic.path == "tests/test_consumer.py" and diagnostic.line == 2
                            for diagnostic in report.diagnostics))

    def test_initializer_reexports_obey_layer_rules(self):
        report = self.check({
            "tierweave/training/__init__.py": "from .engine import Engine\n__all__ = ('Engine',)\n",
            "tierweave/training/engine.py": "class Engine: pass\n",
            "tierweave/core/__init__.py": "from ..training import Engine\n__all__ = ('Engine',)\n",
            "tierweave/__init__.py": "from .training import Engine\n__all__ = ('Engine',)\n",
        })
        forbidden = {diagnostic.path for diagnostic in report.diagnostics if diagnostic.code == "layer"}
        self.assertEqual(forbidden, {"tierweave/core/__init__.py", "tierweave/__init__.py"})

    def test_implicit_package_initializers_participate_in_cycle_detection(self):
        report = self.check({
            "tierweave/core/left/__init__.py": "from ..right.b import B\n",
            "tierweave/core/left/a.py": "class A: pass\n",
            "tierweave/core/right/__init__.py": "from ..left.a import A\n",
            "tierweave/core/right/b.py": "class B: pass\n",
        })
        self.assertTrue(any(diagnostic.code == "import-cycle" for diagnostic in report.diagnostics))

    def test_top_level_torch_imports_include_control_blocks_and_dynamic_loader_aliases(self):
        report = self.check({
            "tierweave/core/imports.py": (
                "from importlib import import_module as load\n"
                "if True:\n    import torch.nn\n"
                "value = load('torch')\n"
                "def runtime():\n    import torch\n"
                "class Adapter:\n    import torch\n"
            ),
        })
        eager = [diagnostic for diagnostic in report.diagnostics if diagnostic.code == "eager-torch"]
        self.assertEqual([diagnostic.line for diagnostic in eager], [3, 4])

    def test_relative_adapter_named_torch_is_not_an_eager_external_import(self):
        report = self.check({
            "tierweave/runtime/__init__.py": "from .torch import Adapter\n",
            "tierweave/runtime/torch.py": "class Adapter: pass\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_missing_global_helper_is_detected_inside_functions(self):
        report = self.check({
            "tierweave/planning/__init__.py": "",
            "tierweave/planning/placement.py": (
                "def place():\n"
                "    return PipelineSchedule(Phase.FORWARD)\n"
            ),
        })
        undefined = [diagnostic for diagnostic in report.diagnostics if diagnostic.code == "undefined-global"]
        self.assertEqual(len(undefined), 2)
        self.assertTrue(all(diagnostic.line == 2 for diagnostic in undefined))

    def test_closures_class_locals_builtins_and_global_assignments_are_not_undefined(self):
        report = self.check({
            "tierweave/core/scopes.py": (
                "def outer(value):\n"
                "    captured = len(value)\n"
                "    def inner():\n"
                "        return captured\n"
                "    return inner\n"
                "class Holder:\n"
                "    first = 1\n"
                "    second = first + 1\n"
                "def initialize():\n"
                "    global initialized\n"
                "    initialized = __name__\n"
                "def use():\n"
                "    return initialized\n"
            ),
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_method_cannot_resolve_an_unqualified_class_attribute(self):
        report = self.check({
            "tierweave/core/scopes.py": "class Holder:\n    value = 1\n    def method(self):\n        return value\n",
        })
        self.assertTrue(any(diagnostic.code == "undefined-global" and "'value'" in diagnostic.message
                            for diagnostic in report.diagnostics))

    def test_checker_never_executes_inspected_sources(self):
        report = self.check({
            "tierweave/core/never_run.py": "raise AssertionError('must not execute inspected code')\n",
            "examples/never_run.py": "raise AssertionError('must not execute examples')\n",
            "tests/never_run.py": "raise AssertionError('must not execute tests')\n",
        })
        self.assertTrue(report.ok, report.diagnostics)
        self.assertEqual(report.python_files, 5)

    def test_syntax_whitespace_and_unimplemented_layers_are_reported(self):
        report = self.check({
            "tierweave/core/broken.py": "return 1\n",
            "tierweave/core/formatting.py": "answer = 42  \nlast = 1",
            "tierweave/inference/__init__.py": "",
        })
        codes = {diagnostic.code for diagnostic in report.diagnostics}
        self.assertTrue({"syntax", "whitespace", "layout"} <= codes)

    def test_relative_import_cannot_escape_package(self):
        report = self.check({"tierweave/core/broken.py": "from ...outside import value\n"})
        self.assertTrue(any(diagnostic.code == "import" and "escapes" in diagnostic.message
                            for diagnostic in report.diagnostics))

    @staticmethod
    def compatibility_files():
        return {
            "tierweave/core/_compat.py": "def resolve(name, exports): return None\n",
            "tierweave/core/blocks.py": (
                "from ._compat import resolve as _resolve\n"
                "__compat_exports__ = {'Invocation': ('tierweave.training.block_contracts', 'Invocation')}\n"
                "__all__ = ('Invocation',)\n"
                "def __getattr__(name):\n"
                "    return _resolve(name, __compat_exports__)\n"
            ),
            "tierweave/training/__init__.py": "",
            "tierweave/training/block_contracts.py": "class Invocation: pass\n",
        }

    def test_checked_lazy_exports_preserve_external_named_and_star_imports(self):
        report = self.check({
            **self.compatibility_files(),
            "tests/test_legacy.py": "from tierweave.core.blocks import Invocation\n",
            "examples/legacy.py": "from tierweave.core.blocks import *\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_internal_named_legacy_import_is_rejected_and_checks_real_layer(self):
        report = self.check({
            **self.compatibility_files(),
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/consumer.py": "from ..core.blocks import Invocation\n",
        })
        codes = {item.code for item in report.diagnostics if item.path.endswith("consumer.py")}
        self.assertTrue({"legacy-import", "layer"} <= codes)

    def test_training_must_also_use_canonical_names(self):
        report = self.check({
            **self.compatibility_files(),
            "tierweave/training/consumer.py": "from ..core.blocks import Invocation\n",
        })
        self.assertTrue(any(item.code == "legacy-import" for item in report.diagnostics))

    def test_attribute_and_getattr_cannot_hide_legacy_dependencies(self):
        forms = (
            "import tierweave.core.blocks as blocks\nvalue = blocks.Invocation\n",
            "import tierweave.core.blocks\nvalue = tierweave.core.blocks.Invocation\n",
            "from tierweave.core import blocks\nvalue = getattr(blocks, 'Invocation')\n",
            "from importlib import import_module as load\nblocks = load('tierweave.core.blocks')\nvalue = blocks.Invocation\n",
            "import importlib\nvalue = importlib.import_module('tierweave.core.blocks').Invocation\n",
        )
        for source in forms:
            with self.subTest(source=source):
                report = self.check({
                    **self.compatibility_files(),
                    "tierweave/runtime/__init__.py": "",
                    "tierweave/runtime/consumer.py": source,
                })
                self.assertTrue(any(item.code == "legacy-import" for item in report.diagnostics), report.diagnostics)

    def test_internal_star_import_tracks_lazy_targets(self):
        report = self.check({
            **self.compatibility_files(),
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/consumer.py": "from ..core.blocks import *\n",
        })
        self.assertTrue(any(item.code == "legacy-import" for item in report.diagnostics))

    def test_compatibility_targets_and_attributes_are_checked(self):
        for target in ("missing", "Invocation"):
            files = self.compatibility_files()
            files["tierweave/core/blocks.py"] = files["tierweave/core/blocks.py"].replace(
                "'tierweave.training.block_contracts', 'Invocation'",
                f"'tierweave.training.{'missing' if target == 'Invocation' else 'block_contracts'}', '{target}'",
            )
            report = self.check(files)
            self.assertTrue(any(item.code == "compatibility" for item in report.diagnostics), report.diagnostics)

    def test_compatibility_is_not_a_general_layer_escape(self):
        files = self.compatibility_files()
        files["tierweave/core/arbitrary.py"] = files["tierweave/core/blocks.py"]
        report = self.check(files)
        self.assertTrue(any(item.code == "compatibility" and "restricted" in item.message for item in report.diagnostics))

    def test_mutable_or_eager_compatibility_tables_are_rejected(self):
        for suffix in (
            "__compat_exports__['Invocation'] = ('tierweave.training.block_contracts', 'Invocation')\n",
            "__compat_exports__.update({})\n",
            "value = _resolve('Invocation', __compat_exports__)\n",
            "loader = _resolve\nvalue = loader('Invocation', __compat_exports__)\n",
        ):
            files = self.compatibility_files()
            files["tierweave/core/blocks.py"] += suffix
            report = self.check(files)
            self.assertTrue(any(item.code == "compatibility" for item in report.diagnostics), report.diagnostics)

    def test_literal_dynamic_import_obeys_layer_rules_and_unknown_target_is_rejected(self):
        for code, expected in (
            ("from importlib import import_module\nvalue = import_module('tierweave.training.block_contracts')\n", "layer"),
            ("from importlib import import_module\ndef load(name): return import_module(name)\n", "dynamic-import"),
        ):
            report = self.check({
                **self.compatibility_files(),
                "tierweave/runtime/__init__.py": "",
                "tierweave/runtime/consumer.py": code,
            })
            self.assertTrue(any(item.code == expected for item in report.diagnostics), report.diagnostics)

    def test_resolver_cannot_be_called_from_ordinary_implementation(self):
        for source in (
            "from ._compat import resolve\nvalue = resolve('Invocation', {})\n",
            "import tierweave.core as core\nvalue = core._compat.resolve('Invocation', {})\n",
            "import importlib\nvalue = importlib.import_module('tierweave.core._compat').resolve('Invocation', {})\n",
        ):
            report = self.check({
                **self.compatibility_files(),
                "tierweave/core/consumer.py": source,
            })
            self.assertTrue(any(item.code == "compatibility" for item in report.diagnostics), report.diagnostics)

    def test_relative_dynamic_imports_resolve_package_before_checking_layers(self):
        forms = (
            "import_module('..training', package=__package__)",
            "import_module('..training', __package__)",
            "import_module('..training', package='tierweave.runtime')",
            "import_module('..training', 'tierweave.runtime')",
            "import_module(name='..training', package=__package__)",
        )
        for path in ("tierweave/runtime/consumer.py", "tierweave/runtime/__init__.py"):
            for expression in forms:
                with self.subTest(path=path, expression=expression):
                    report = self.check({
                        **self.compatibility_files(),
                        "tierweave/runtime/__init__.py": "",
                        path: f"from importlib import import_module\nvalue = {expression}\n",
                    })
                    self.assertTrue(any(item.code == "layer" and item.path == path
                                        for item in report.diagnostics), report.diagnostics)

    def test_relative_dynamic_import_can_access_allowed_layer_but_not_legacy_name(self):
        base = {
            **self.compatibility_files(),
            "tierweave/runtime/__init__.py": "",
        }
        report = self.check({
            **base,
            "tierweave/runtime/consumer.py": (
                "from importlib import import_module as load\n"
                "core = load('..core', package=__package__)\n"
            ),
        })
        self.assertTrue(report.ok, report.diagnostics)
        report = self.check({
            **base,
            "tierweave/runtime/consumer.py": (
                "from importlib import import_module as load\n"
                "blocks = load('..core.blocks', package=__package__)\n"
                "value = blocks.Invocation\n"
            ),
        })
        self.assertTrue(any(item.code == "legacy-import" for item in report.diagnostics), report.diagnostics)

    def test_relative_dynamic_import_rejects_unknown_or_invalid_package_context(self):
        forms = (
            "def load(package): return import_module('..training', package=package)\n",
            "value = import_module('.training')\n",
            "value = import_module('...training', package=__package__)\n",
            "__package__ = 'tierweave.runtime'\nvalue = import_module('..training', package=__package__)\n",
        )
        for suffix in forms:
            with self.subTest(suffix=suffix):
                report = self.check({
                    **self.compatibility_files(),
                    "tierweave/runtime/__init__.py": "",
                    "tierweave/runtime/consumer.py": "from importlib import import_module\n" + suffix,
                })
                self.assertTrue(any(item.code == "dynamic-import" for item in report.diagnostics), report.diagnostics)

    def test_training_does_not_depend_on_legacy_planning_package(self):
        report = self.check({
            "tierweave/training/__init__.py": "",
            "tierweave/training/consumer.py": "import tierweave.planning\n",
            "tierweave/planning/__init__.py": "",
        })
        self.assertTrue(any(item.code == "layer" for item in report.diagnostics), report.diagnostics)


if __name__ == "__main__":
    unittest.main()
