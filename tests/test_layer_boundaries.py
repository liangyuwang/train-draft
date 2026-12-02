"""Exercise shared-layer isolation in fresh interpreters, without tensor code."""
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(sys.version_info < (3, 10), "TierWeave requires Python 3.10 or newer")
class LayerBoundaryTests(unittest.TestCase):
    def run_python(self, source):
        result = subprocess.run(
            [sys.executable, "-B", "-c", textwrap.dedent(source)],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_shared_imports_work_when_training_and_torch_are_unavailable(self):
        self.run_python("""
            import importlib
            import sys

            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if (fullname == 'tierweave.training' or fullname.startswith('tierweave.training.')
                            or fullname == 'torch' or fullname.startswith('torch.')):
                        raise AssertionError('Shared import attempted: ' + fullname)

            sys.meta_path.insert(0, ForbiddenImports())
            for name in ('tierweave', 'tierweave.core', 'tierweave.runtime',
                         'tierweave.compiler', 'tierweave.configuration',
                         'tierweave.profiling', 'tierweave.modeling', 'tierweave.planning'):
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

    def test_legacy_exports_are_identical_to_their_canonical_definitions(self):
        self.run_python("""
            import importlib
            import pickle
            import sys
            for name in ('tierweave.core', 'tierweave.core.blocks', 'tierweave.core.parameters',
                         'tierweave.core.optimizer', 'tierweave.core.schedules',
                         'tierweave.core.pipeline_layout', 'tierweave.core.precision',
                         'tierweave.core.layout', 'tierweave.modeling',
                         'tierweave.modeling.functional', 'tierweave.planning',
                         'tierweave.planning.profiles', 'tierweave.planning.placement',
                         'tierweave.planning.buckets', 'tierweave.planning.cost_model',
                         'tierweave.planning.virtual_pipeline'):
                module = importlib.import_module(name)
                for symbol, (target, attribute) in module.__compat_exports__.items():
                    assert getattr(module, symbol) is getattr(importlib.import_module(target), attribute), (name, symbol)
                    legacy_global = ('c' + name + '\\n' + symbol + '\\n.').encode('ascii')
                    assert pickle.loads(legacy_global) is getattr(module, symbol), (name, symbol)
                try:
                    getattr(module, '_missing_migration_export')
                except AttributeError:
                    pass
                else:
                    raise AssertionError('Unknown attribute was accepted: ' + name)
            assert 'torch' not in sys.modules
        """)


if __name__ == "__main__":
    unittest.main()
