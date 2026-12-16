"""Regression tests for source-only dependency, import and export validation."""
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

    def test_communication_is_shared_below_runtime_and_modeling(self):
        files = {
            "tierweave/communication/__init__.py": "",
            "tierweave/communication/contracts.py": "class Operation: pass\n",
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/consumer.py": "from ..communication.contracts import Operation\n",
            "tierweave/modeling/__init__.py": "",
            "tierweave/modeling/consumer.py": "from ..communication.contracts import Operation\n",
        }
        report = self.check(files)
        self.assertTrue(report.ok, report.diagnostics)
        files["tierweave/communication/consumer.py"] = (
            "from ..runtime.consumer import Operation\n"
            "from ..modeling.consumer import Operation\n"
        )
        files["tierweave/core/consumer.py"] = "from ..communication.contracts import Operation\n"
        report = self.check(files)
        forbidden = {(item.path, item.line) for item in report.diagnostics if item.code == "layer"}
        self.assertEqual(forbidden, {
            ("tierweave/communication/consumer.py", 1),
            ("tierweave/communication/consumer.py", 2),
            ("tierweave/core/consumer.py", 1),
        })

    def test_external_workloads_can_use_production_code_and_the_runner(self):
        report = self.check({
            "tierweave/core/types.py": "class Task: pass\n",
            "tierweave/benchmarking/__init__.py": "",
            "tierweave/benchmarking/runner.py": "from ..core.types import Task\nclass Case: pass\n",
            "tierweave/modeling/__init__.py": "",
            "examples/benchmarking/defaults.json": "{}\n",
            "tierweave/modeling/kernel.py": (
                "def configure():\n    import torch\n    torch.backends.cudnn.benchmark = False\n"
            ),
            "examples/benchmarking/workloads/modeling.py": (
                "from tierweave.modeling.kernel import configure\n"
                "from tierweave.benchmarking.runner import Case\n"
            ),
            "scripts/benchmark.py": "from examples.benchmarking.workloads.modeling import Case\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_benchmark_cuda_and_distributed_access_belongs_in_backends(self):
        path = "tierweave/benchmarking/runner.py"
        native = (
            "def prepare(torch):\n"
            "    import torch as t\n"
            "    from importlib import import_module as load\n"
            "    import torch.distributed as dist\n"
            "    from torch import cuda as gpu\n"
            "    from torch.cuda.memory import memory_allocated\n"
            "    torch.cuda.synchronize()\n"
            "    t.distributed.barrier()\n"
            "    load('torch.distributed.nn')\n"
            "    __import__('torch', fromlist=['cuda'])\n"
        )
        report = self.check({
            "tierweave/benchmarking/__init__.py": "",
            path: native,
            "tierweave/benchmarking/backends/__init__.py": "",
            "tierweave/benchmarking/backends/torch.py": native,
            "tierweave/benchmarking/measurement.py": (
                "def measure(case, value):\n"
                "    import torch as t\n"
                "    return t.version.cuda, case.distributed, t.sum(value)\n"
            ),
        })
        self.assertEqual([(item.path, item.line, item.code) for item in report.diagnostics],
                         [(path, line, "benchmark-backend") for line in range(4, 11)])

    def test_native_cuda_and_collective_apis_stay_lazy_in_layer_backends(self):
        path = "tierweave/modeling/kernel.py"
        native = (
            "def prepare(torch_module):\n"
            "    import torch as t\n"
            "    import torch.distributed as dist\n"
            "    from importlib import import_module as load\n"
            "    from torch import cuda as gpu\n"
            "    t.cuda.current_device()\n"
            "    getattr(torch_module, 'cuda')\n"
            "    from flash_attn.cute import flash_attn_func\n"
            "    load('deep_ep')\n"
            "    dist.distributed_c10d._coalescing_manager()\n"
            "    getattr(dist.distributed_c10d, '_CoalescingManager', None)\n"
            "    from torch.distributed.distributed_c10d import _coalescing_manager\n"
            "    return t.version.cuda, dist.is_initialized()\n"
        )
        report = self.check({
            "tierweave/modeling/__init__.py": "",
            path: native,
            "tierweave/modeling/backends/__init__.py": "",
            "tierweave/modeling/backends/kernel.py": native,
            "tierweave/modeling/backends/eager.py": "import flashinfer\n",
            "examples/kernel.py": native,
        })
        self.assertEqual(sorted((item.path, item.line, item.code) for item in report.diagnostics),
                         [("tierweave/modeling/backends/eager.py", 1, "eager-kernel")]
                         + [(path, line, "cuda-backend") for line in range(5, 13)])

    def test_production_packages_exclude_benchmark_code_and_manifests(self):
        paths = {
            "tierweave/inference/benchmark.py",
            "tierweave/inference/benchmark.json",
            "tierweave/training/engine/benchmark.json",
            "tierweave/modeling/gpt/_benchmark.py",
            "tierweave/training/engine/_benchmark_workloads.py",
            "tierweave/training/state/gradient_benchmark.py",
            "tierweave/runtime/benchmarks/__init__.py",
            "tierweave/runtime/benchmarks/driver.py",
            "tierweave/core/benchmark.yaml",
            "tierweave/core/benchmarks.json",
        }
        report = self.check({
            **{f"tierweave/{layer}/__init__.py": "" for layer in ("inference", "modeling", "training", "runtime")},
            **{path: "" for path in paths},
        })
        self.assertEqual({item.path for item in report.diagnostics if item.code == "layout"}, paths)

    def test_production_paths_cannot_read_manifests_or_select_benchmark_mode(self):
        report = self.check({
            "tierweave/core/execution.py": (
                "def run(config, benchmark_mode=False):\n"
                "    if config.benchmark_mode: return 1\n"
                "    return config.get('benchmark_mode')\n"
                "manifest = open('benchmark.json')\n"
                "run(None, benchmark_mode=True)\n"
                "backend = {'benchmark_fusion': False}\n"
            ),
            "examples/benchmarking/catalog.py": "manifest = open('benchmark.json')\n",
        })
        self.assertEqual({(item.path, item.line) for item in report.diagnostics if item.code == "benchmark"},
                         {("tierweave/core/execution.py", number) for number in range(1, 6)})

    def test_production_and_benchmark_runner_cannot_import_each_other(self):
        report = self.check({
            "tierweave/__init__.py": "from . import benchmarking\n",
            "tierweave/modeling/__init__.py": "from ..benchmarking.runner import Case\n",
            "tierweave/inference/__init__.py": "from tierweave import benchmarking as runner\n",
            "tierweave/training/__init__.py": "import tierweave.benchmarking\n",
            "tierweave/training/state/__init__.py": "",
            "tierweave/training/state/gradients.py": (
                "from importlib import import_module as load\n"
                "def deferred(): return load('...benchmarking', __package__)\n"
                "runner = __import__('tierweave', fromlist=['benchmarking'])\n"
            ),
            "tierweave/benchmarking/__init__.py": "from .. import training\n",
            "tierweave/benchmarking/runner.py": (
                "import tierweave.modeling\n"
                "engine = __import__('tierweave.inference')\n"
                "class Case: pass\n"
            ),
        })
        self.assertEqual({(item.path, item.line) for item in report.diagnostics if item.code == "layer"}, {
            ("tierweave/__init__.py", 1),
            ("tierweave/modeling/__init__.py", 1),
            ("tierweave/inference/__init__.py", 1),
            ("tierweave/training/__init__.py", 1),
            ("tierweave/training/state/gradients.py", 2),
            ("tierweave/training/state/gradients.py", 3),
            ("tierweave/benchmarking/__init__.py", 1),
            ("tierweave/benchmarking/runner.py", 1),
            ("tierweave/benchmarking/runner.py", 2),
        })

    def test_package_imports_cannot_reach_examples_external_workloads_or_scripts(self):
        for path in ("tierweave/core/__init__.py", "tierweave/benchmarking/runner.py"):
            with self.subTest(path=path):
                report = self.check({
                    "tierweave/benchmarking/__init__.py": "",
                    path: (
                        "import importlib as modules\n"
                        "from builtins import __import__ as load\n"
                        "import benchmarks.modeling as cases\n"
                        "from benchmarks import training\n"
                        "from scripts import benchmark\n"
                        "def deferred(): return modules.import_module('scripts.benchmark')\n"
                        "cases = load('benchmarks')\n"
                        "import scripts.benchmark as cli\n"
                        "from benchmarks.training import *\n"
                        "import examples.benchmarking.catalog as catalog\n"
                        "from examples import benchmarking\n"
                        "def example(): return modules.import_module('examples.benchmarking.workloads')\n"
                        "training = load('examples.training')\n"
                    ),
                })
                self.assertEqual({(item.path, item.line) for item in report.diagnostics if item.code == "layer"},
                                 {(path, line) for line in range(3, 14)})

    def test_dynamic_package_children_follow_the_same_layer_rules_as_from_imports(self):
        path = "tierweave/runtime/__init__.py"
        report = self.check({
            "tierweave/benchmarking/__init__.py": "",
            path: (
                "import builtins as bi\n"
                "import importlib\n"
                "bi.__import__('tierweave', fromlist=('core',))\n"
                "bi.__import__('tierweave', globals(), locals(), ('benchmarking',))\n"
                "importlib.__import__('tierweave', fromlist=['benchmarking'])\n"
                "def load(names): return __import__('tierweave', fromlist=names)\n"
            ),
        })
        self.assertEqual([(item.line, item.code) for item in report.diagnostics],
                         [(4, "layer"), (5, "layer"), (6, "dynamic-import")])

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
            "tierweave/training/__init__.py": "",
            "tierweave/training/planning/__init__.py": "",
            "tierweave/training/planning/placement.py": (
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
            "tierweave/unimplemented/__init__.py": "",
        })
        codes = {diagnostic.code for diagnostic in report.diagnostics}
        self.assertTrue({"syntax", "whitespace", "layout"} <= codes)

    def test_inference_and_training_are_independent_consumers_of_shared_layers(self):
        files = {
            "tierweave/inference/__init__.py": "",
            "tierweave/inference/engine/__init__.py": "",
            "tierweave/inference/engine/execution.py": "from ...runtime.weights import Weights\nfrom ...core.state import State\n",
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/weights.py": "class Weights: pass\n",
            "tierweave/modeling/__init__.py": "",
            "tierweave/core/state.py": "class State: pass\n",
            "tierweave/training/__init__.py": "",
            "tierweave/training/state/__init__.py": "class Optimizer: pass\n",
        }
        self.assertTrue(self.check(files).ok)
        files["tierweave/inference/engine/execution.py"] += "from ...training.state import Optimizer\n"
        files["tierweave/training/state/__init__.py"] += "from ...inference.engine.execution import Weights\n"
        files["tierweave/runtime/weights.py"] += "from ..inference.engine.execution import State\n"
        forbidden = {item.path for item in self.check(files).diagnostics if item.code == "layer"}
        self.assertEqual(forbidden, {"tierweave/inference/engine/execution.py", "tierweave/training/state/__init__.py",
                                     "tierweave/runtime/weights.py"})

    def test_only_inference_adapters_discover_modeling_components(self):
        files = {
            "tierweave/inference/__init__.py": "",
            "tierweave/inference/adapters/__init__.py": "",
            "tierweave/inference/adapters/gpt.py": "from ...modeling.component import Component\n",
            "tierweave/modeling/__init__.py": "",
            "tierweave/modeling/component.py": "class Component: pass\n",
        }
        self.assertTrue(self.check(files).ok)
        files["tierweave/inference/engine/__init__.py"] = ""
        files["tierweave/inference/engine/execution.py"] = "from ...modeling.component import Component\n"
        files["tierweave/inference/state/__init__.py"] = ""
        files["tierweave/inference/state/cache.py"] = "from ...modeling.component import Component\n"
        files["tierweave/inference/backends/__init__.py"] = ""
        files["tierweave/inference/backends/torch.py"] = "from ...modeling.component import Component\n"
        paths = {item.path for item in self.check(files).diagnostics if item.code == "inference-layer"}
        self.assertEqual(paths, {"tierweave/inference/engine/execution.py", "tierweave/inference/state/cache.py",
                                "tierweave/inference/backends/torch.py"})

    def test_prepared_computation_uses_native_kernels_without_model_discovery(self):
        files = {
            "tierweave/inference/__init__.py": "",
            "tierweave/inference/backends/__init__.py": "",
            "tierweave/inference/backends/computation.py": (
                "from ...modeling.backends.kernel import Kernel\n"
                "from ...modeling.gpt.components.utils import bind_component_kernels\n"),
            "tierweave/modeling/__init__.py": "",
            "tierweave/modeling/model.py": "class Model: pass\n",
            "tierweave/modeling/backends/__init__.py": "",
            "tierweave/modeling/backends/kernel.py": "class Kernel: pass\n",
            "tierweave/modeling/gpt/__init__.py": "",
            "tierweave/modeling/gpt/components/__init__.py": "",
            "tierweave/modeling/gpt/components/utils.py": "def bind_component_kernels(): pass\n",
        }
        self.assertTrue(self.check(files).ok)
        files["tierweave/inference/backends/computation.py"] += "from ...modeling.model import Model\n"
        files["tierweave/inference/backends/torch.py"] = "from ...modeling.backends.kernel import Kernel\n"
        paths = {item.path for item in self.check(files).diagnostics if item.code == "inference-layer"}
        self.assertEqual(paths, {"tierweave/inference/backends/computation.py",
                                "tierweave/inference/backends/torch.py"})

    def test_relative_import_cannot_escape_package(self):
        report = self.check({"tierweave/core/broken.py": "from ...outside import value\n"})
        self.assertTrue(any(diagnostic.code == "import" and "escapes" in diagnostic.message
                            for diagnostic in report.diagnostics))

    def test_literal_dynamic_import_obeys_layer_rules_and_unknown_target_is_rejected(self):
        for code, expected in (
            ("from importlib import import_module\nvalue = import_module('tierweave.training.block_contracts')\n", "layer"),
            ("from importlib import import_module\ndef load(name): return import_module(name)\n", "dynamic-import"),
        ):
            report = self.check({
                "tierweave/training/__init__.py": "",
                "tierweave/training/block_contracts.py": "class Invocation: pass\n",
                "tierweave/runtime/__init__.py": "",
                "tierweave/runtime/consumer.py": code,
            })
            self.assertTrue(any(item.code == expected for item in report.diagnostics), report.diagnostics)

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
                        "tierweave/training/__init__.py": "",
                        "tierweave/runtime/__init__.py": "",
                        path: f"from importlib import import_module\nvalue = {expression}\n",
                    })
                    self.assertTrue(any(item.code == "layer" and item.path == path
                                        for item in report.diagnostics), report.diagnostics)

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
                    "tierweave/training/__init__.py": "",
                    "tierweave/runtime/__init__.py": "",
                    "tierweave/runtime/consumer.py": "from importlib import import_module\n" + suffix,
                })
                self.assertTrue(any(item.code == "dynamic-import" for item in report.diagnostics), report.diagnostics)

    def test_star_imports_resolve_transitive_exports(self):
        report = self.check({
            "tierweave/core/types.py": "class Task: pass\n__all__ = ('Task',)\n",
            "tierweave/core/__init__.py": "from .types import *\n__all__ = ('Task',)\n",
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/consumer.py": "from ..core import *\ndef build(): return Task()\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_named_module_star_and_dynamic_imports_obey_layer_rules(self):
        forms = (
            "from ..training.block_contracts import Invocation\n",
            "from ..training.block_contracts import *\n",
            "import tierweave.training.block_contracts as blocks\nvalue = blocks.Invocation\n",
            "from tierweave.training import block_contracts\nvalue = getattr(block_contracts, 'Invocation')\n",
            "from importlib import import_module as load\nvalue = load('tierweave.training.block_contracts').Invocation\n",
            "import importlib as imports\nvalue = imports.import_module('tierweave.training.block_contracts').Invocation\n",
        )
        for source in forms:
            with self.subTest(source=source):
                report = self.check({
                    "tierweave/training/__init__.py": "",
                    "tierweave/training/block_contracts.py": "class Invocation: pass\n",
                    "tierweave/runtime/__init__.py": "",
                    "tierweave/runtime/consumer.py": source,
                })
                self.assertTrue(any(item.code == "layer" and item.path.endswith("consumer.py")
                                    for item in report.diagnostics), report.diagnostics)

    def test_relative_dynamic_import_can_access_allowed_layer(self):
        report = self.check({
            "tierweave/runtime/__init__.py": "",
            "tierweave/runtime/consumer.py": (
                "from importlib import import_module as load\n"
                "core = load('..core', package=__package__)\n"
            ),
        })
        self.assertTrue(report.ok, report.diagnostics)

    def training_packages(self):
        files = {"tierweave/training/__init__.py": ""}
        for package in ("optimizers", "adapters", "state", "pipeline", "planning",
                        "policy", "compilation", "engine", "inspection"):
            files[f"tierweave/training/{package}/__init__.py"] = ""
            files[f"tierweave/training/{package}/api.py"] = "class Value: pass\n"
        return files

    def test_training_metadata_dependencies_and_same_feature_imports_are_allowed(self):
        # Contracts and their resolution can belong to the same feature while
        # producing valid dependencies in both directions between packages.
        pairs = (
            ("state", "policy"), ("policy", "state"),
            ("adapters", "policy"), ("policy", "adapters"),
            ("state", "optimizers"), ("pipeline", "state"),
            ("planning", "pipeline"), ("compilation", "pipeline"),
            ("engine", "compilation"), ("inspection", "engine"),
        )
        for source, target in pairs:
            with self.subTest(source=source, target=target):
                report = self.check({
                    **self.training_packages(),
                    f"tierweave/training/{source}/consumer.py":
                        f"from ..{target}.api import Value\n",
                })
                self.assertTrue(report.ok, report.diagnostics)
        files = self.training_packages()
        for package in ("optimizers", "adapters", "state", "pipeline", "planning",
                        "policy", "compilation", "engine", "inspection"):
            files[f"tierweave/training/{package}/consumer.py"] = "from .api import Value\n"
        report = self.check(files)
        self.assertTrue(report.ok, report.diagnostics)

    def test_training_reverse_dependencies_are_rejected_at_the_source(self):
        for source, target in (
            ("state", "engine"), ("engine", "inspection"), ("engine", "planning"),
            ("pipeline", "compilation"), ("planning", "engine"),
            ("optimizers", "policy"), ("adapters", "state"),
            ("compilation", "inspection"),
        ):
            with self.subTest(source=source, target=target):
                path = f"tierweave/training/{source}/consumer.py"
                report = self.check({
                    **self.training_packages(),
                    path: f"from ..{target}.api import Value\n",
                })
                violations = [item for item in report.diagnostics if item.code == "training-layer"]
                self.assertEqual(len(violations), 1, report.diagnostics)
                self.assertEqual((violations[0].path, violations[0].line), (path, 1))
                self.assertIn(f"training.{source}", violations[0].message)
                self.assertIn(f"training.{target}", violations[0].message)

    def test_engine_has_no_benchmark_exception_for_planning(self):
        files = self.training_packages()
        path = "tierweave/training/engine/benchmark.py"
        files[path] = "from ..planning.api import Value\n"
        report = self.check(files)
        self.assertEqual({item.code for item in report.diagnostics if item.path == path},
                         {"training-layer", "layout"})

    def test_training_rules_cover_named_module_star_and_dynamic_imports(self):
        forms = (
            ("from tierweave.training.engine.api import Value\n", 1),
            ("from ..engine.api import Value\n", 1),
            ("from ..engine.api import *\n", 1),
            ("import tierweave.training.engine.api as api\n", 1),
            ("from ..engine import api\n", 1),
            ("from .. import engine\n", 1),
            ("from importlib import import_module as load\n"
             "value = load('tierweave.training.engine.api')\n", 2),
            ("import importlib as imports\n"
             "value = imports.import_module('..engine.api', package=__package__)\n", 2),
            ("value = __import__('tierweave.training.engine.api')\n", 1),
            ("def deferred():\n    from ..engine.api import Value\n    return Value\n", 2),
        )
        path = "tierweave/training/state/consumer.py"
        for source, line in forms:
            with self.subTest(source=source):
                report = self.check({**self.training_packages(), path: source})
                violations = [item for item in report.diagnostics if item.code == "training-layer"]
                self.assertEqual(len(violations), 1, report.diagnostics)
                self.assertEqual((violations[0].path, violations[0].line), (path, line))

    def test_training_feature_initializers_cannot_reexport_forbidden_dependencies(self):
        path = "tierweave/training/state/__init__.py"
        report = self.check({
            **self.training_packages(),
            path: "from ..engine.api import Value\n__all__ = ('Value',)\n",
        })
        self.assertTrue(any(item.code == "training-layer" and item.path == path
                            for item in report.diagnostics), report.diagnostics)

    def test_training_internal_imports_cannot_bypass_owners_through_facades(self):
        forms = (
            "from tierweave.training import Value\n",
            "from .. import Value\n",
            "from .. import *\n",
            "import tierweave.training as training\n",
            "from .. import contracts\n",
            "from ..contracts import Value\n",
            "from importlib import import_module as load\n"
            "value = load('tierweave.training.contracts')\n",
        )
        path = "tierweave/training/state/consumer.py"
        for source in forms:
            with self.subTest(source=source):
                report = self.check({
                    **self.training_packages(),
                    "tierweave/training/__init__.py": "from .policy.api import Value\n",
                    "tierweave/training/contracts.py": "from .policy.api import Value\n",
                    path: source,
                })
                self.assertTrue(any(item.code == "training-layer" and item.path == path
                                    for item in report.diagnostics), report.diagnostics)

    def test_training_public_facades_remain_available_to_external_callers(self):
        report = self.check({
            **self.training_packages(),
            "tierweave/training/__init__.py": "from .engine.api import Value\n",
            "tierweave/training/contracts.py": "from .policy.api import Value\n",
            "examples/train.py": (
                "from tierweave.training import Value\n"
                "from tierweave.training.contracts import Value as Config\n"
            ),
            "tests/test_training.py": "from tierweave.training import *\n",
        })
        self.assertTrue(report.ok, report.diagnostics)

    def test_training_unknown_features_require_explicit_dependency_rules(self):
        for source, target in (("state", "checkpoint"), ("checkpoint", "state"),
                               ("checkpoint", "checkpoint")):
            with self.subTest(source=source, target=target):
                path = f"tierweave/training/{source}/consumer.py"
                report = self.check({
                    **self.training_packages(),
                    "tierweave/training/checkpoint/__init__.py": "",
                    "tierweave/training/checkpoint/api.py": "class Value: pass\n",
                    path: f"from tierweave.training.{target}.api import Value\n",
                })
                self.assertTrue(any(item.code == "training-layer" and item.path == path
                                    for item in report.diagnostics), report.diagnostics)

    def test_training_implicit_ancestors_and_own_reexports_are_allowed(self):
        report = self.check({
            **self.training_packages(),
            "tierweave/training/__init__.py": "from .engine.api import Value\n",
            "tierweave/training/optimizers/__init__.py": "from .api import Value\n",
            "tierweave/training/state/consumer.py": "from ..optimizers.api import Value\n",
        })
        self.assertTrue(report.ok, report.diagnostics)


if __name__ == "__main__":
    unittest.main()
