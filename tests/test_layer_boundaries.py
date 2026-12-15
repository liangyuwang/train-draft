"""Exercise shared-layer isolation in fresh interpreters, without tensor code."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(sys.version_info < (3, 10), "TierWeave requires Python 3.10 or newer")
class LayerBoundaryTests(unittest.TestCase):
    def run_python(self, source, root=ROOT):
        # Exclude site packages, PYTHONPATH and the original working directory.
        program = "import sys\nsys.path.insert(0, sys.argv[1])\n" + textwrap.dedent(source)
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", program, str(root)],
            cwd=root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_benchmark_runner_works_with_only_core_and_benchmarking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = ROOT / "tierweave"
            package = root / "tierweave"
            package.mkdir()
            shutil.copyfile(source / "__init__.py", package / "__init__.py")
            for layer in ("core", "benchmarking"):
                shutil.copytree(source / layer, package / layer, ignore=shutil.ignore_patterns("__pycache__"))

            self.run_python("""
                from contextlib import nullcontext
                import json
                from pathlib import Path
                from tierweave.benchmarking import (
                    AccuracyCheck, BenchmarkCase, BenchmarkRegistry, PreparedBenchmark, run_benchmark, run_manifest,
                )

                def prepare(name):
                    methods = {"sum": lambda: sum(range(5)), "formula": lambda: 4 * 5 // 2}
                    return nullcontext(PreparedBenchmark(run=methods[name]))

                def compare(expected, actual):
                    return (AccuracyCheck("sum", expected == actual == 10, "exact", {}),)

                case = BenchmarkCase(name="integer_sum", reference="sum", variable="method", conditions={},
                                     timing_scope="calculation", prepare=prepare, compare=compare)
                report = run_benchmark(case, ["formula"], warmup=0, repeats=1)
                assert [result.status for result in report.results] == ["reference", "passed"]

                registry = BenchmarkRegistry()
                registry.register("local.sum", lambda point, *, seed, device: case, candidates=["formula"])
                experiment = {"name": "sum", "workload": "local.sum", "parameters": {},
                              "baseline": "sum", "candidates": "registered"}
                path = Path("local.json")
                path.write_text(json.dumps({"schema_version": 1, "benchmarks": [experiment]}))
                suite = run_manifest(path, registry=registry, warmup=0, repeats=1)
                assert suite.passed and len(suite.reports) == 1
                assert not {"torch", "examples", "scripts", "benchmarks"}.intersection(sys.modules)
            """, root)

    def test_shared_imports_work_when_training_and_torch_are_unavailable(self):
        self.run_python("""
            import importlib
            import sys

            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if (fullname.partition('.')[0] in {'benchmarks', 'examples', 'scripts'}
                            or fullname == 'tierweave.training' or fullname.startswith('tierweave.training.')
                            or fullname == 'tierweave.inference' or fullname.startswith('tierweave.inference.')
                            or fullname == 'torch' or fullname.startswith('torch.')):
                        raise AssertionError('Shared import attempted: ' + fullname)

            sys.meta_path.insert(0, ForbiddenImports())
            for name in ('tierweave', 'tierweave.core', 'tierweave.resharding', 'tierweave.runtime',
                         'tierweave.orchestration.weight_handoff',
                         'tierweave.compiler', 'tierweave.configuration',
                         'tierweave.benchmarking', 'tierweave.modeling',
                         'tierweave.modeling.gpt', 'tierweave.modeling.gpt.components'):
                importlib.import_module(name)
            from tierweave.runtime import Executor, ThreadBackend
            from tierweave.core import Lane, Task, TaskGraph
            graph = TaskGraph()
            graph.add(Task('value', Lane.CPU, lambda context: 7))
            with ThreadBackend() as backend:
                assert Executor(backend).run(graph, outputs=('value',)).outputs['value'] == 7
            from tierweave.core import (CpuCommunicationPlan, GroupRegistry, GroupSpec,
                ParallelTopology, ParameterRegion, SharedCollectiveRoute, StorageArena)
            from tierweave.runtime import ProcessGroups
            arena = StorageArena('weights', 'bfloat16', 4, (0,),
                (ParameterRegion('w', 0, 4, (2, 2)),), 'device')
            assert arena.nbytes == 8
            group = GroupSpec('payload', 'shared', (0,))
            route = SharedCollectiveRoute('values', group, 4, 0, 'float32', 'bfloat16',
                (group,), (0,), group)
            plan = CpuCommunicationPlan((group,), (route,))
            groups = ProcessGroups(ParallelTopology(GroupRegistry(1, (group,))), 0, {}, 'gloo')
            groups.configure_cpu(plan, create=False)
            assert groups.cpu_local('values') == (group, None)
            assert not any(name.startswith('tierweave.training') for name in sys.modules)
            assert 'torch' not in sys.modules
        """)

    def test_training_metadata_and_adapters_import_without_torch(self):
        self.run_python("""
            import sys

            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == 'torch' or fullname.startswith('torch.'):
                        raise AssertionError('Metadata import attempted: ' + fullname)

            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.training import make_1f1b_schedule
            from tierweave.training.adapters import FunctionalBlock, gpt_invocations
            from tierweave.training.adapters.contracts import Invocation
            from tierweave.training.planning import plan_bucket_layout, partition_pipeline
            assert not {'benchmarks', 'examples', 'scripts', 'tierweave.benchmarking'}.intersection(sys.modules)
            from examples.benchmarking.workloads.training_step import training_step_case
            from examples.benchmarking.workloads.gradient_accumulation import gradient_accumulation_case

            assert gradient_accumulation_case().variable == 'precision.grad_storage_dtype'
            assert training_step_case().variable == 'offload.weight'

            schedule = make_1f1b_schedule(2, 4)
            schedule.validate()
            assert schedule.stages == 2 and schedule.microbatches == 4
            assert all(callable(value) for value in (FunctionalBlock, gpt_invocations,
                Invocation, plan_bucket_layout, partition_pipeline))
            assert 'torch' not in sys.modules
        """)


if __name__ == "__main__":
    unittest.main()
