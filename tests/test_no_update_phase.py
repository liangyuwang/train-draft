"""Global no-update phases preserve values while publishing the next epoch."""
import importlib.util
from itertools import product
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, Lane, Task, TaskGraph
from tierweave.runtime import Executor, Residency, TorchBackend
from tierweave.training import EngineConfig, OptimizerConfig, ParameterSpec, ParameterStore, UpdateGraphBuilder
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


class NoUpdateGraphTests(unittest.TestCase):
    def test_no_update_keeps_manifest_and_gates_owner_preparation(self):
        from test_updates import graph_fixture, settings
        communicator = SimpleNamespace(groups=SimpleNamespace(
            resolve=lambda name: (SimpleNamespace(ranks=(0, 1)), None)))
        for owner in (0, 1):
            results = []
            for enabled in (True, False):
                graph, store, backward, releases = graph_fixture(owner=owner)
                keys = tuple(store.entries)
                result = UpdateGraphBuilder(store, keys, keys, settings(), communicator,
                    {key: 'dense_dp/0' for key in keys}, 0, update_parameters=enabled).build(
                        graph, begin_id='begin', last_backward=backward, reader_releases=releases,
                        commit_dependencies=('pipeline_ready',))
                results.append(result)
                graph.validate()
                if not enabled:
                    self.assertFalse(any('/optimizer/' in key or 'optimizer_phase_ready' in key
                                         for key in graph.tasks))
                    if owner == 0:
                        for key in keys:
                            prepared = graph.tasks[f'step0/publish/{key}/prepare_unchanged']
                            self.assertIn('step0/accept_gradients', prepared.dependencies)
                            self.assertIn(f'step0/reduce/{key}', prepared.dependencies)
                            self.assertIn('pipeline_ready', prepared.dependencies)
                            self.assertTrue(set(releases[key]) <= set(prepared.dependencies))
            self.assertEqual(results[0].manifest, results[1].manifest)

    def test_update_selection_is_explicit_boolean(self):
        from test_updates import graph_fixture, settings
        _, store, _, _ = graph_fixture()
        keys = tuple(store.entries)
        with self.assertRaisesRegex(TypeError, 'update_parameters'):
            UpdateGraphBuilder(store, keys, keys, settings(), None, {}, 0, update_parameters=0)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires existing PyTorch')
class NoUpdateStateTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.config = OptimizerConfig(kind='adamw', lr=0.03, weight_decay=0.1, beta1=0.8, beta2=0.95)
        self.initial = torch.tensor([[1., -2.], [3., -4.]])

    def make_store(self, residency, gradient, master, state):
        spec = ParameterSpec('weight', dtype='float32', optimizer=self.config, residency=residency,
                             gradient_residency=gradient, master_weight_residency=master,
                             optimizer_state_residency=state)
        declaration = ParameterLayoutSpec('weight', (2, 2), 0, 'replicas', dtype='float32',
            residency=residency.value, state_names=('first_moment', 'second_moment'),
            gradient_residency=gradient, master_weight_residency=master, optimizer_state_residency=state)
        layout = plan_bucket_layout((declaration,), (GroupSpec('replicas', 'replica', (0,)),),
                                    rank_stages={0: 0}, rank_hosts={0: 0}, bucket_target_bytes=64)
        store = ParameterStore.from_plan(layout, {'weight': spec}, {'weight': self.initial},
                                         device='cpu', max_pinned_bytes=65536)
        store.configure_slots(1, 1, invocation_keys=(('weight',),), grad_transfer_window=1)
        self.addCleanup(store.close)
        return store

    def run_step(self, store, version, gradient, *, update_parameters, arena=None):
        graph = TaskGraph()
        graph.add(Task('begin', Lane.COMPUTE, lambda ctx: store.begin_step(version)))
        def contribute(ctx):
            if arena is None:
                store.gradient('weight').copy_(gradient)
            else:
                store._accumulate_cpu_span('weight', store.gradient('weight'), gradient, arena, version)
        graph.add(Task('backward', Lane.CPU, contribute, ('begin',)))
        graph.add(Task('release', Lane.CPU, lambda ctx: None, ('backward',)))
        result = UpdateGraphBuilder(store, ('weight',), ('weight',), EngineConfig(check_finite=True),
            None, {}, version, update_parameters=update_parameters).build(
                graph, begin_id='begin', last_backward={'weight': 'backward'},
                reader_releases={'weight': ('release',)}, optimizer_dependencies=('release',))
        with TorchBackend('cpu', cpu_workers=2) as backend:
            Executor(backend).run(graph, outputs=result.commits)
        return result

    def snapshot(self, entry):
        tensors = {'master': entry.master, 'backing': entry.backing, **entry.optimizer_state}
        if entry.gpu_weight is not None:
            tensors['resident'] = entry.gpu_weight
        return {key: (tensor.clone(), tensor.data_ptr()) for key, tensor in tensors.items()}

    def assert_snapshot(self, entry, snapshot):
        tensors = {'master': entry.master, 'backing': entry.backing, **entry.optimizer_state}
        if entry.gpu_weight is not None:
            tensors['resident'] = entry.gpu_weight
        for key, (expected, pointer) in snapshot.items():
            self.torch.testing.assert_close(tensors[key], expected, rtol=0, atol=0)
            self.assertEqual(tensors[key].data_ptr(), pointer)

    def test_apply_skip_apply_all_storage_placements(self):
        torch = self.torch
        for residency, gradient, master, state in product(Residency, ('cpu', 'device'),
                                                         ('cpu', 'device'), ('cpu', 'device')):
            if residency is Residency.STREAMED and master == 'device':
                continue
            with self.subTest(residency=residency, gradient=gradient, master=master, state=state):
                store = self.make_store(residency, gradient, master, state)
                entry = store.entries['weight']
                reference = torch.nn.Parameter(self.initial.clone())
                optimizer = torch.optim.AdamW([reference], lr=self.config.lr, weight_decay=self.config.weight_decay,
                                              betas=(self.config.beta1, self.config.beta2), eps=self.config.eps)
                for version, enabled in enumerate((True, False, True)):
                    contribution = torch.full_like(self.initial, (0.1, 7.0, 0.3)[version])
                    before = self.snapshot(entry)
                    if enabled:
                        reference.grad = contribution
                        optimizer.step()
                    else:
                        # Neither a zero update nor a hidden speculative optimizer call is allowed.
                        blocked = ('prepare_cpu_update', 'compute_cpu_transform', 'stage_component_update',
                                   'compute_component_update', 'stage_optimizer_bucket', 'compute_bucket_update')
                        from contextlib import ExitStack
                        with ExitStack() as guards:
                            for name in blocked:
                                guards.enter_context(patch.object(store, name, side_effect=AssertionError(name)))
                            self.run_step(store, version, contribution, update_parameters=False)
                    if enabled:
                        self.run_step(store, version, contribution, update_parameters=True)
                    else:
                        self.assert_snapshot(entry, before)
                    torch.testing.assert_close(entry.master, reference)
                    self.assertEqual(entry.optimizer_step, (1, 1, 2)[version])
                    self.assertEqual((entry.version, entry.master_version), (version + 1,) * 2)
                    if store.buckets[store.bucket_order[0]].device_publication:
                        torch.testing.assert_close(entry.backing, self.initial)
                        self.assertEqual(entry.weight.backing_version, 0)
                    else:
                        torch.testing.assert_close(entry.backing, reference)
                        self.assertEqual(entry.weight.backing_version, version + 1)
                    self.assertIsNone(entry.weight.pending_version)
                    if residency is Residency.RESIDENT:
                        self.assertEqual(entry.gpu_version, version + 1)
                        torch.testing.assert_close(entry.gpu_weight, reference)
                    self.assertFalse(store._cpu_publication_mirrors)
                    self.assertFalse(store._publication_buffers)
                    store.weights.require_drained()
                for name, native_name in (('first_moment', 'exp_avg'), ('second_moment', 'exp_avg_sq')):
                    torch.testing.assert_close(entry.optimizer_state[name], optimizer.state[reference][native_name])
                snapshot = store.state_dict()
                torch.testing.assert_close(snapshot['parameters']['weight']['backing'], reference)
                self.assertEqual(entry.weight.backing_version, 3)

    def test_shared_cpu_gradient_epoch_advances_after_no_update(self):
        torch = self.torch
        store = self.make_store(Residency.STREAMED, 'cpu', 'cpu', 'cpu')
        entry = store.entries['weight']
        epoch = [-1]
        lock = RLock()
        arena = SimpleNamespace(lock=lambda: lock, tensor=entry.gradient,
                                read_version=lambda: epoch[0],
                                write_version=lambda value: epoch.__setitem__(0, value))
        store._gradient_arenas['weight'] = arena
        self.run_step(store, 0, torch.full_like(self.initial, 5.0), update_parameters=False, arena=arena)
        self.assertEqual((entry.version, entry.optimizer_step, epoch[0]), (1, 0, 0))
        self.run_step(store, 1, torch.full_like(self.initial, 0.25), update_parameters=True, arena=arena)
        self.assertEqual((entry.version, entry.optimizer_step, epoch[0]), (2, 1, 1))
        torch.testing.assert_close(entry.gradient, torch.full_like(self.initial, 0.25))

    def test_no_update_preparation_checks_readers_and_does_not_commit_weights_early(self):
        store = self.make_store(Residency.RESIDENT, 'cpu', 'device', 'device')
        entry = store.entries['weight']
        bucket = store.bucket_order[0]
        before = self.snapshot(entry)
        lease = store.acquire_weights(('weight',), 0)
        with self.assertRaisesRegex(RuntimeError, 'readers'):
            store.prepare_unchanged_bucket_publication(bucket, 1)
        self.assertEqual((entry.version, entry.master_version), (0, 0))
        store.release_weights(lease)
        store.prepare_unchanged_bucket_publication(bucket, 1)
        self.assertEqual((entry.version, entry.gpu_version, entry.master_version), (0, 0, 1))
        self.assert_snapshot(entry, before)
        with self.assertRaises(RuntimeError):
            store.acquire_weights(('weight',), 0)
        with self.assertRaises(RuntimeError):
            store.prepare_unchanged_bucket_publication(bucket, 1)
        store.prepare_cpu_publication(bucket, 1)  # No device-master mirror is needed.
        staged = store.stage_cpu_publication(bucket, 1)
        from tierweave.core import TaskContext
        store.load_cpu_publication(staged, TaskContext('copy', {}, None))
        staged.release()
        store.commit_cpu_publication(bucket, 1)
        self.assertEqual((entry.version, entry.optimizer_step), (1, 0))
        self.assert_snapshot(entry, before)

    def test_failed_finite_gate_does_not_prepare_a_new_epoch(self):
        store = self.make_store(Residency.STREAMED, 'cpu', 'cpu', 'cpu')
        entry = store.entries['weight']
        before = self.snapshot(entry)
        with self.assertRaises(FloatingPointError):
            self.run_step(store, 0, self.torch.full_like(self.initial, float('nan')), update_parameters=False)
        self.assert_snapshot(entry, before)
        self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))
        self.assertIsNone(entry.weight.pending_version)
        store.weights.require_drained()


if __name__ == '__main__':
    unittest.main()
