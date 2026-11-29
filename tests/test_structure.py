"""Specifications for the source-only structure checker; not executed here."""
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


if __name__ == "__main__":
    unittest.main()
