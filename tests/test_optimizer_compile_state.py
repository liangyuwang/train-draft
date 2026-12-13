"""Compiled optimizer candidates preserve store commits, publication and retirement."""
from dataclasses import replace
import importlib.util
import operator
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupSpec, Lane, Task, TaskContext, TaskGraph
from tierweave.runtime import Executor, Residency, TorchBackend
from tierweave.training import EngineConfig, ParameterSpec, ParameterStore, UpdateGraphBuilder
from tierweave.training.optimizers import (
    OptimizerConfig, OptimizerUnitLayout, RuntimeOptimizerConfig, get_optimizer,
)
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class OptimizerCompileStateTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.ctx = TaskContext("compiled-update", {}, None)
        self.compiled_calls = []

    def aot_backend(self, graph, inputs):
        from torch._dynamo.backends.registry import lookup_backend

        compiled = lookup_backend("aot_eager")(graph, inputs)
        def run(*args):
            self.compiled_calls.append(1)
            return compiled(*args)
        return run

    def make_store(self, configurations, *, options, placements=None, planned=True, matrix_batch_bytes=0,
                   bucket_target_bytes=65536, gradient_reduction_device=None, grad_storage_dtype="float32",
                   device="cpu"):
        torch = self.torch
        placements = placements or [(Residency.RESIDENT, "device", "device", "device")] * len(configurations)
        values, specs, declarations = {}, {}, []
        for index, (config, (residency, gradient, master, state)) in enumerate(zip(configurations, placements)):
            key = f"weight{index}"
            values[key] = torch.arange(6, dtype=torch.float32).reshape(3, 2) * .1 + index * .2
            specs[key] = ParameterSpec(key, dtype="float32", optimizer=config, residency=residency,
                gradient_reduction_device=gradient_reduction_device, grad_storage_dtype=grad_storage_dtype,
                gradient_residency=gradient, master_weight_residency=master, optimizer_state_residency=state)
            declarations.append(ParameterLayoutSpec(key, (3, 2), 0, "replicas", dtype="float32",
                gradient_reduction_device=gradient_reduction_device, grad_storage_dtype=grad_storage_dtype,
                residency=residency.value, state_names=get_optimizer(config).plan((3, 2), config).state_names,
                gradient_residency=gradient, master_weight_residency=master, optimizer_state_residency=state))
        if planned:
            layout = plan_bucket_layout(declarations, (GroupSpec("replicas", "dense_dp", (0,)),),
                rank_stages={0: 0}, rank_hosts={0: 0}, bucket_target_bytes=bucket_target_bytes)
            store = ParameterStore.from_plan(layout, specs, values, device=device, max_pinned_bytes=1 << 20,
                                              optimizer_compile_options=options,
                                              optimizer_matrix_batch_bytes=matrix_batch_bytes)
        else:
            store = ParameterStore(device, max_pinned_bytes=1 << 20, optimizer_compile_options=options)
            for key, spec in specs.items():
                store.register(spec, values[key])
        self.addCleanup(store.close)
        store.configure_slots(1, 1, invocation_keys=(tuple(specs),), grad_transfer_window=1)
        return store

    @staticmethod
    def config(kind):
        return OptimizerConfig(kind=kind, lr=.03, weight_decay=.1, beta1=.8, beta2=.95,
                               momentum=.8, ns_steps=2, orthogonal_dtype="float32")

    def gradients(self, store, version):
        return {key: self.torch.sin(self.torch.arange(6).reshape(3, 2) * .3 + index + version * .2)
                for index, key in enumerate(store.entries)}

    def publish(self, store, version, ctx=None):
        ctx = ctx or self.ctx
        for bucket in store.bucket_order:
            if store.buckets[bucket].device_publication:
                value = store.prepare_device_bucket_publication(bucket, version, ctx)
                store.commit_device_bucket_publication(bucket, version, value)
            elif store.buckets[bucket].gradient_residency == "cpu":
                store.prepare_cpu_publication(bucket, version)
                staged = store.stage_cpu_publication(bucket, version)
                store.load_cpu_publication(staged, ctx)
                staged.release()
                store.commit_cpu_publication(bucket, version)
            else:
                staged = store.publication_stage_bucket(bucket, version)
                value = store.load_publication_bucket(staged, ctx)
                staged.release()
                store.commit_local_bucket_publication(bucket, version, value)

    def assert_drained(self, store):
        store.weights.require_drained()
        self.assertEqual(store.pool.used_bytes, 0)
        self.assertFalse(any(entry.active_leases for entry in store.entries.values()))

    def assert_states_equal(self, left, right):
        for key, actual in left.entries.items():
            expected = right.entries[key]
            self.torch.testing.assert_close(actual.master, expected.master)
            self.torch.testing.assert_close(dict(actual.optimizer_state), dict(expected.optimizer_state))
            self.assertEqual((actual.version, actual.master_version, actual.optimizer_step),
                             (expected.version, expected.master_version, expected.optimizer_step))
            if actual.gpu_weight is not None:
                self.torch.testing.assert_close(actual.gpu_weight, expected.gpu_weight)
            self.assertIsNone(actual.weight.pending_version)
        self.assert_drained(left)
        self.assert_drained(right)

    def test_component_bucket_compiles_together_and_reuses_graph_with_live_steps_and_scalars(self):
        graphs, calls = [], []

        def backend(graph, inputs):
            graphs.append(graph)
            def run(*args):
                calls.append(1)
                return graph(*args)
            return run

        base = RuntimeOptimizerConfig(kind="adamw", bindings={name: f"optim.{name}"
            for name in ("lr", "beta1", "beta2", "eps", "weight_decay")})
        store = self.make_store([base, base], options={"backend": backend})
        self.assertEqual(len(store.bucket_order), 1)
        bucket = store.bucket_order[0]
        self.assertEqual(len(store.buckets[bucket].keys), 2)
        expected = {key: entry.master.clone() for key, entry in store.entries.items()}
        states = {key: {name: value.clone() for name, value in entry.optimizer_state.items()}
                  for key, entry in store.entries.items()}
        for version in range(2):
            config = replace(base, lr=.03 / (version + 1), weight_decay=.1,
                             beta1=.8 - version * .1, beta2=.95, eps=.001 * (version + 1))
            ctx = TaskContext("live-controls", {}, None,
                              bindings=SimpleNamespace(optimizer_configs={id(base): config}))
            coefficient = .4 / (version + 1)
            store.begin_step(version)
            for key, gradient in self.gradients(store, version).items():
                store.gradient(key).copy_(gradient)
                direction, states[key] = get_optimizer(config).update_direction(
                    gradient * coefficient, states[key], config, version + 1)
                get_optimizer(config).apply_master_(expected[key], direction, config)
            before = {key: (entry.master.clone(), {name: value.clone()
                       for name, value in entry.optimizer_state.items()}) for key, entry in store.entries.items()}
            packet = store.stage_component_update(bucket, coefficient)
            store.load_component_update(packet, ctx)
            store.compute_component_update(packet, ctx)
            for key, (master, state) in before.items():
                self.torch.testing.assert_close(store.entries[key].master, master, rtol=0, atol=0)
                self.torch.testing.assert_close(dict(store.entries[key].optimizer_state), state, rtol=0, atol=0)
            staged = store.stage_weights(tuple(store.entries), version)
            reader = store.load_weights(staged, ctx)
            staged.release()
            with self.assertRaisesRegex(RuntimeError, "readers"):
                store.commit_component_device(packet, ctx)
            store.release_weights(reader)
            store.commit_component_device(packet, ctx)
            store.copy_component_update(packet, ctx)
            store.apply_component_update(packet, ctx=ctx)
            self.publish(store, version + 1, ctx)
            for key, entry in store.entries.items():
                self.torch.testing.assert_close(entry.master, expected[key])
                self.torch.testing.assert_close(dict(entry.optimizer_state), states[key])
            self.assertEqual(len(graphs), 1)
            self.assertEqual(len(calls), version + 1)
            self.assert_drained(store)
            with self.assertRaises(RuntimeError):
                store.apply_component_update(packet, ctx=ctx)

    def run_graph_step(self, store, version, *, enabled, max_grad_norm=None):
        keys = tuple(store.entries)
        gradients = self.gradients(store, version)
        graph = TaskGraph()
        graph.add(Task("begin", Lane.COMPUTE, lambda ctx: store.begin_step(version)))
        def contribute(ctx):
            for key, gradient in gradients.items():
                store.gradient(key).copy_(gradient)
        graph.add(Task("backward", Lane.CPU, contribute, ("begin",)))
        graph.add(Task("release", Lane.CPU, lambda ctx: None, ("backward",)))
        config = EngineConfig(check_finite=True, max_grad_norm=max_grad_norm, optimizer_window=1)
        result = UpdateGraphBuilder(store, keys, keys, config, None, {}, version,
            update_parameters=enabled, prefix=f"step{version}").build(graph, begin_id="begin",
                last_backward=dict.fromkeys(keys, "backward"),
                reader_releases=dict.fromkeys(keys, ("release",)), optimizer_dependencies=("release",))
        with TorchBackend("cpu", cpu_workers=2) as backend:
            Executor(backend).run(graph, outputs=result.commits)
        return graph, result

    def test_host_reduced_bfloat16_inputs_use_cpu_optimizer_math_and_preserve_skipped_steps(self):
        configs = [self.config(kind) for kind in ("adamw", "muon")]
        stores = [self.make_store(configs, options=options, gradient_reduction_device="cpu",
                                  grad_storage_dtype="bfloat16",
                                  placements=[(Residency.RESIDENT, "device", "cpu", "cpu")] * 2)
                  for options in (None, {"backend": self.aot_backend})]
        masters = {key: entry.master.clone() for key, entry in stores[0].entries.items()}
        states = {key: {name: tensor.clone() for name, tensor in entry.optimizer_state.items()}
                  for key, entry in stores[0].entries.items()}
        for version, enabled in enumerate((True, False, True)):
            grads = self.gradients(stores[0], version)
            count = 1 + int(version == 2)
            if enabled:
                for key, config in zip(masters, configs):
                    algorithm = get_optimizer(config)
                    quantized = grads[key].to(self.torch.bfloat16).float()
                    direction, states[key] = algorithm.update_direction(quantized, states[key], config, count)
                    algorithm.apply_master_(masters[key], direction, config)
            for store in stores:
                self.run_graph_step(store, version, enabled=enabled)
                for key, entry in store.entries.items():
                    self.torch.testing.assert_close(store.optimizer_gradient(key), grads[key].to(self.torch.bfloat16))
                    self.torch.testing.assert_close(entry.master, masters[key])
                    self.torch.testing.assert_close(entry.optimizer_state, states[key])
                    self.assertEqual((entry.version, entry.optimizer_step), (version + 1, count))
                self.assert_drained(store)
        self.assertTrue(self.compiled_calls)

    def make_mixed_cpu_store(self, *, gradient="cpu"):
        configs = [self.config(kind) for kind in ("adamw", "muon", "adamw", "muon")]
        store = self.make_store(configs, options=None, matrix_batch_bytes=1 << 16, bucket_target_bytes=48,
                                placements=[(Residency.STREAMED, gradient, "cpu", "cpu")] * len(configs))
        self.assertEqual([bucket.keys for bucket in store.buckets.values()],
                         [("weight0", "weight1"), ("weight2", "weight3")])
        return store

    def test_device_reduction_mixed_owner_updates_join_at_publication(self):
        from tests.test_component_updates import ancestors

        store = self.make_mixed_cpu_store(gradient="device")
        reference = self.make_mixed_cpu_store(gradient="cpu")
        self.run_graph_step(reference, 0, enabled=True, max_grad_norm=.5)
        graph, plan = self.run_graph_step(store, 0, enabled=True, max_grad_norm=.5)
        for bucket in store.buckets.values():
            prefix = f"step0/optimizer/{bucket.id}"
            copy = prefix + "/gradient_to_cpu"
            adamw, sibling = prefix + "/adamw_apply", prefix + "/apply"
            self.assertIn(plan.reduction_ids[bucket.id], ancestors(graph, copy))
            self.assertIn(copy, ancestors(graph, adamw))
            self.assertNotIn(adamw, ancestors(graph, sibling))
            self.assertNotIn(sibling, ancestors(graph, adamw))
            for task in (adamw, sibling):
                self.assertTrue({plan.acceptance_id, "release"} <= ancestors(graph, task))
                self.assertIn(task, ancestors(graph, plan.publication_ids[bucket.id]))
        first, second = store.bucket_order
        first_copy = ancestors(graph, f"step0/optimizer/{first}/gradient_to_cpu")
        self.assertTrue({plan.acceptance_id, "release"}.isdisjoint(first_copy))
        self.assertIn(f"step0/optimizer/{first}/adamw_apply",
                      ancestors(graph, f"step0/optimizer/{second}/gradient_to_cpu"))
        self.assert_states_equal(store, reference)
        for key, entry in store.entries.items():
            self.torch.testing.assert_close(entry.backing, reference.entries[key].backing)

    def test_rejected_gradients_retire_an_early_owner_download(self):
        from threading import Event
        from tierweave.training.optimizers.norms import accepted_coefficient

        store = self.make_store([self.config("adamw")], options=None,
                                placements=[(Residency.RESIDENT, "device", "cpu", "cpu")])
        gradients = self.gradients(store, 0)
        gradients["weight0"].fill_(float("nan"))
        transfer = store.copy_cpu_adamw_gradients
        downloaded, leases = Event(), []

        def record_download(*args):
            packet = transfer(*args)
            leases.append(packet.host)
            downloaded.set()
            return packet

        def accept(*args, **kwargs):
            self.assertTrue(downloaded.wait(5), "owner gradient did not download before acceptance")
            return accepted_coefficient(*args, **kwargs)

        with patch.object(self, "gradients", return_value=gradients), \
             patch.object(store, "copy_cpu_adamw_gradients", record_download), \
             patch("tierweave.training.compilation.updates.accepted_coefficient", accept):
            with self.assertRaisesRegex(FloatingPointError, "Nonfinite global gradients"):
                self.run_graph_step(store, 0, enabled=True)
        self.assertEqual(len(leases), 1)
        self.assertTrue(leases[0].released)
        entry = store.entries["weight0"]
        self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))
        self.assert_drained(store)

    def test_mixed_owner_alias_preserves_snapshot_and_serial_commit_order(self):
        from tests.test_component_updates import ancestors

        store = self.make_mixed_cpu_store(gradient="device")
        bucket = store.buckets[store.bucket_order[0]]
        adam, muon = (store.entries[key] for key in bucket.keys)
        class CustomSettings(OptimizerConfig):
            pass

        original_spec = muon.spec
        muon.spec = replace(original_spec, optimizer=CustomSettings(kind="muon"))
        self.assertFalse(store.optimizer_branches_disjoint(bucket))
        muon.spec = original_spec
        with patch.object(store, "_check_optimizer_branch_storage",
                          wraps=store._check_optimizer_branch_storage) as check:
            self.assertTrue(store.optimizer_branches_disjoint(bucket))
            self.assertTrue(store.optimizer_branches_disjoint(bucket))
            self.assertEqual(check.call_count, 1)
            original = muon.optimizer_state["momentum"]
            muon.optimizer_state["momentum"] = adam.master.view_as(original)
            self.assertFalse(store.optimizer_branches_disjoint(bucket))
            muon.optimizer_state["momentum"] = original
            self.assertTrue(store.optimizer_branches_disjoint(bucket))
            self.assertEqual(check.call_count, 3)

        backing = muon.backing
        muon.backing = adam.master
        self.assertFalse(store.optimizer_branches_disjoint(bucket))
        muon.backing = backing
        # AdamW downloads its flat reduction region even if the entry view changes.
        gradient = adam.gradient
        adam.gradient = gradient.clone()
        muon.master = gradient
        self.assertFalse(store.optimizer_branches_disjoint(bucket))
        adam.gradient = gradient

        # Two different tensor objects with partially overlapping master regions.
        shared = self.torch.linspace(0, 1, 9)
        expected = shared.clone()
        adam.master, muon.master = shared[:6].view_as(adam.master), shared[3:].view_as(muon.master)
        gradients = self.gradients(store, 0)
        for entry, master in ((muon, expected[3:]), (adam, expected[:6])):
            config = entry.spec.optimizer
            algorithm = get_optimizer(config)
            direction, _ = algorithm.update_direction(gradients[entry.spec.key], entry.optimizer_state, config, 1)
            algorithm.apply_master_(master.view_as(entry.master), direction, config)

        graph, _ = self.run_graph_step(store, 0, enabled=True)
        prefix = f"step0/optimizer/{bucket.id}/"
        self.assertIn(prefix + "apply", ancestors(graph, prefix + "gradient_to_cpu"))
        self.assertIn(prefix + "apply", ancestors(graph, prefix + "adamw_apply"))
        self.torch.testing.assert_close(shared, expected)
        self.assert_drained(store)

    def test_mixed_cpu_updates_batch_across_gradient_buckets_and_publish_both_results(self):
        from tests.test_component_updates import ancestors
        from tierweave.training.optimizers import eager

        store = self.make_mixed_cpu_store()
        masters = {k: e.master.clone() for k, e in store.entries.items()}
        states = {k: {n: t.clone() for n, t in e.optimizer_state.items()} for k, e in store.entries.items()}
        step = 0
        for version, enabled in enumerate((True, False, True)):
            grads = self.gradients(store, version)
            if enabled:
                step += 1
                for key, entry in store.entries.items():
                    config = entry.spec.optimizer
                    optimizer = get_optimizer(config)
                    direction, states[key] = optimizer.update_direction(grads[key], states[key], config, step)
                    optimizer.apply_master_(masters[key], direction, config)
            with patch.object(self.torch, "_fused_adamw_", wraps=self.torch._fused_adamw_) as fused, \
                 patch.object(eager, "_write_batch", wraps=eager._write_batch) as batched:
                graph, update = self.run_graph_step(store, version, enabled=enabled)
            self.assertEqual([len(c.args[0]) for c in fused.call_args_list], [2] if enabled else [])
            self.assertEqual([len(c.args[0]) for c in batched.call_args_list if c.args[1] == "finish"],
                             [2] if enabled else [])
            if enabled:
                adam = f"step{version}/optimizer_work/adamw/0/adamw_apply"
                muon = f"step{version}/optimizer_work/muon/0/cpu_apply"
                self.assertNotIn(adam, ancestors(graph, muon))
                self.assertNotIn(muon, ancestors(graph, adam))
                for apply in (adam, muon):
                    self.assertTrue({"release", update.acceptance_id, *update.reduction_ids.values()}
                                    <= ancestors(graph, apply))
                for publication in update.publication_ids.values():
                    self.assertTrue({adam, muon} <= ancestors(graph, publication))
            for key, entry in store.entries.items():
                self.torch.testing.assert_close(entry.master, masters[key])
                self.torch.testing.assert_close(entry.backing, masters[key])
                self.torch.testing.assert_close(dict(entry.optimizer_state), states[key])
                self.torch.testing.assert_close(entry.gradient, grads[key], rtol=0, atol=0)
                self.assertEqual((entry.version, entry.master_version, entry.optimizer_step),
                                 (version + 1, version + 1, step))
            self.assert_drained(store)

    def test_failed_muon_batch_retires_transfers_without_publishing_either_mixed_bucket(self):
        from tierweave.training.optimizers import eager

        store = self.make_mixed_cpu_store()
        before = {key: entry.backing.clone() for key, entry in store.entries.items()}
        with patch.object(eager, "_write_batch", side_effect=MemoryError("cannot pack Muon work")) as transform:
            with self.assertRaisesRegex(MemoryError, "cannot pack Muon work"):
                self.run_graph_step(store, 0, enabled=True)
        transform.assert_called_once()
        for key, entry in store.entries.items():
            self.assertEqual(entry.version, 0)
            self.assertIsNone(entry.weight.pending_version)
            self.torch.testing.assert_close(entry.backing, before[key], rtol=0, atol=0)
            if entry.spec.optimizer.kind == "muon":
                self.assertEqual((entry.master_version, entry.optimizer_step), (0, 0))
                self.torch.testing.assert_close(entry.master, before[key], rtol=0, atol=0)
        self.assert_drained(store)

    def test_cross_bucket_work_preserves_each_restored_optimizer_step(self):
        store = self.make_mixed_cpu_store()
        self.run_graph_step(store, 0, enabled=True)
        saved = store.state_dict()
        for key in ("weight2", "weight3"):
            record = saved["parameters"][key]
            record["optimizer_step"] = 0
            for state in record["optimizer_state"].values():
                state.zero_()
        store.load_state_dict(saved)
        gradients = self.gradients(store, 1)
        with patch.object(self.torch, "_fused_adamw_", wraps=self.torch._fused_adamw_) as fused:
            self.run_graph_step(store, 1, enabled=True)
        fused.assert_called_once()
        self.assertEqual([s.item() for s in fused.call_args.args[5]], [2., 1.])
        for key, entry in store.entries.items():
            record = saved["parameters"][key]
            config = entry.spec.optimizer
            algorithm = get_optimizer(config)
            step = record["optimizer_step"] + 1
            direction, state = algorithm.update_direction(gradients[key], record["optimizer_state"], config, step)
            master = record["master"].clone()
            algorithm.apply_master_(master, direction, config)
            self.torch.testing.assert_close(entry.master, master)
            self.torch.testing.assert_close(dict(entry.optimizer_state), state)
            self.assertEqual(entry.optimizer_step, step)
        self.assert_drained(store)

    def test_adamw_failure_drains_an_inflight_muon_transfer(self):
        from threading import Event
        from tierweave.training import Microbatch, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch
        store = self.make_mixed_cpu_store()

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = torch.nn.ParameterList([
                    torch.nn.Parameter(e.master.clone()) for e in store.entries.values()])

            def forward(self, value):
                return value @ sum(self.weights).T

        call = Invocation("block", FunctionalBlock(Block(), {f"weights.{i}": key
                          for i, key in enumerate(store.entries)}))
        loaded, closing = Event(), Event()
        leases = []
        with TorchBackend("cpu", cpu_workers=2) as backend:
            engine = TrainingEngine(store, (call,), Executor(backend),
                config=EngineConfig(prefetch_depth=1, grad_transfer_window=1, optimizer_window=1))
            transfer, close = store.load_cpu_transform, backend.close

            def hold_transfer(update, ctx):
                result = transfer(update, ctx)
                leases.extend((result.host_input, result.device_input))
                loaded.set()
                self.assertTrue(closing.wait(5), "failed step did not drain its backend")
                return result

            def fail_adamw(*args, **kwargs):
                self.assertTrue(loaded.wait(5), "independent Muon load never ran")
                raise RuntimeError("injected AdamW failure")

            def drain():
                closing.set()
                close()

            with patch.object(store, "load_cpu_transform", hold_transfer), \
                 patch.object(store, "apply_cpu_adamw", fail_adamw), patch.object(backend, "close", drain):
                batch = Microbatch(torch.ones(1, 2), torch.zeros(1, 3))
                with self.assertRaisesRegex(RuntimeError, "injected AdamW failure"):
                    engine.train_step([batch], lambda out, target: (out - target).square().sum())
                backend.close()
        self.assertEqual(len(leases), 2)
        self.assertTrue(all(lease.released for lease in leases))
        self.assertTrue(all(e.version == e.master_version == e.optimizer_step == 0 for e in store.entries.values()))
        self.assert_drained(store)

    def test_cuda_host_reduction_reuses_one_pinned_slot_and_publishes_cpu_adamw(self):
        from tierweave.training import Microbatch, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock

        torch = self.torch
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA for pinned D2H and weight publication")
        config = self.config("adamw")
        store = self.make_store([config] * 3, options=None, device="cuda",
            placements=[(Residency.RESIDENT, "device", "cpu", "cpu")] * 3,
            bucket_target_bytes=24, gradient_reduction_device="cpu")
        self.assertEqual(len(store.bucket_order), 3)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = torch.nn.ParameterList(
                    torch.nn.Parameter(entry.master.clone()) for entry in store.entries.values())

            def forward(self, x):
                return x @ sum(self.weights).T

        reference = Block()
        optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr, betas=(config.beta1, config.beta2),
                                      eps=config.eps, weight_decay=config.weight_decay)
        call = Invocation("block", FunctionalBlock(Block(), {f"weights.{i}": key
                          for i, key in enumerate(store.entries)}))
        inputs = torch.tensor([[1., 0.], [0., 1.]])
        target = torch.tensor([[0., 1., 2.], [2., 0., 1.]])
        batch = Microbatch(inputs.cuda(), target.cuda())
        def loss(out, labels):
            return (out - labels).square().sum()

        slots = []
        stage = store.stage_gradient_reduction
        def observe_stage(bucket, ctx):
            packet = stage(bucket, ctx)
            self.assertTrue(packet.tensor.is_pinned())
            slots.append(packet.tensor.data_ptr())
            return packet

        with TorchBackend("cuda", cpu_workers=2) as backend, patch.object(store, "stage_gradient_reduction", observe_stage):
            engine = TrainingEngine(store, (call,), Executor(backend),
                config=EngineConfig(prefetch_depth=1, grad_transfer_window=1, optimizer_window=1))
            for version in (1, 2):
                optimizer.zero_grad()
                loss(reference(inputs), target).backward()
                optimizer.step()
                engine.train_step([batch], loss)
                for (key, entry), parameter in zip(store.entries.items(), reference.weights):
                    self.assertEqual((store.gradient(key).device.type, store.optimizer_gradient(key).device.type),
                                     ("cuda", "cpu"))
                    torch.testing.assert_close(store.optimizer_gradient(key), parameter.grad)
                    torch.testing.assert_close(entry.master, parameter)
                    torch.testing.assert_close(entry.gpu_weight.cpu(), parameter)
                    self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (version,) * 3)
                self.assert_drained(store)
        self.assertEqual(len(slots), 6)
        self.assertEqual(len(set(slots)), 1)

    def test_compiled_bucket_rechecks_batch_membership_with_live_controls_and_steps(self):
        torch = self.torch
        calls = []

        def backend(graph, inputs):
            batched = any(node.target in (operator.matmul, torch.matmul, torch.bmm)
                          and node.meta["example_value"].ndim == 3 for node in graph.graph.nodes)

            def run(*args):
                calls.append(batched)
                return graph(*args)
            return run

        config = self.config("muon")
        store = self.make_store([config, config], options={"backend": backend}, matrix_batch_bytes=1 << 16)
        bucket, = store.bucket_order
        values = tuple(self.gradients(store, 0).values())
        states = [{"momentum": value.mul(.3)} for value in values]
        targets = tuple((torch.empty_like(value), {"momentum": torch.empty_like(value)}) for value in values)
        # Equal controls may move together over time. A differing control or
        # update count separates the members even if the cached shapes match.
        for momenta, steps, expect_batch in (
                ((.7, .7), (1, 1), True), ((.5, .5), (2, 2), True),
                ((.6, .8), (3, 3), False), ((.7, .7), (3, 4), False),
                ((.8, .8), (4, 4), True)):
            requests = tuple((value, state, replace(config, momentum=momentum), step)
                             for value, state, momentum, step in zip(values, states, momenta, steps))
            with self.subTest(momenta=momenta, steps=steps):
                calls.clear()
                result = store._optimizer_math(("bucket", bucket), requests, coefficient=.625, destinations=targets)
                self.assertTrue(calls)
                self.assertEqual(any(calls), expect_batch)
                for (value, state, current, step), (direction, replacements) in zip(requests, result):
                    expected = get_optimizer(current).update_direction(value * .625, state, current, step)
                    torch.testing.assert_close((direction, replacements), expected)

    def test_apply_skip_apply_matches_eager_for_mixed_component_and_cpu_transform_placements(self):
        placements = [
            (Residency.RESIDENT, "device", "device", "device"),
            (Residency.RESIDENT, "device", "device", "cpu"),
            (Residency.RESIDENT, "device", "cpu", "device"),
            (Residency.STREAMED, "device", "cpu", "cpu"),
            (Residency.STREAMED, "cpu", "cpu", "cpu"),
        ]
        configurations = [self.config(kind) for kind in ("adamw", "muon") for _ in placements]
        eager = self.make_store(configurations, options=None, placements=placements * 2)
        compiled = self.make_store(configurations, options={"backend": self.aot_backend}, placements=placements * 2)
        for version, enabled in enumerate((True, False, True)):
            before = {key: (entry.master.clone(), {name: value.clone()
                       for name, value in entry.optimizer_state.items()}) for key, entry in compiled.entries.items()}
            with patch.object(self.torch, "_fused_adamw_", wraps=self.torch._fused_adamw_) as fused:
                self.run_graph_step(eager, version, enabled=enabled)
                self.assertEqual(fused.call_count, 2 if enabled else 0)
            calls_before = len(self.compiled_calls)
            if enabled:
                with patch.object(self.torch, "_fused_adamw_", side_effect=AssertionError("bypassed compile")):
                    self.run_graph_step(compiled, version, enabled=True)
                self.assertGreater(len(self.compiled_calls), calls_before)
            else:
                from contextlib import ExitStack
                with ExitStack() as guards:
                    for method in ("prepare_cpu_update", "compute_cpu_transform", "compute_component_update",
                                   "compute_bucket_update", "compute_update", "compute_task"):
                        guards.enter_context(patch.object(compiled, method, side_effect=AssertionError(method)))
                    self.run_graph_step(compiled, version, enabled=False)
                self.assertEqual(len(self.compiled_calls), calls_before)
                for key, (master, state) in before.items():
                    self.torch.testing.assert_close(compiled.entries[key].master, master, rtol=0, atol=0)
                    self.torch.testing.assert_close(dict(compiled.entries[key].optimizer_state), state, rtol=0, atol=0)
            self.assert_states_equal(compiled, eager)
            for entry in compiled.entries.values():
                self.assertEqual((entry.version, entry.optimizer_step), (version + 1, (1, 1, 2)[version]))
        actual, expected = compiled.state_dict(), eager.state_dict()
        for key, saved in actual["parameters"].items():
            for field, value in saved.items():
                if field in ("master", "backing", "optimizer_state"):
                    self.torch.testing.assert_close(value, expected["parameters"][key][field])
                else:
                    self.assertEqual(value, expected["parameters"][key][field])

    def test_mixed_bucket_groups_cpu_adamw_by_effective_controls(self):
        torch = self.torch
        from tests.test_component_updates import ancestors
        from tierweave.training.optimizers import AdamWOptimizer, catalog

        class CustomAdamW(AdamWOptimizer):
            kind = "test.cpu_adamw.custom"

            def execute_phase(self, name, value, state, config, step):
                output, changes = super().execute_phase(name, value, state, config, step)
                return (output.neg() if name == "direction" else output), changes

        registration = patch.dict(catalog._algorithms, {CustomAdamW.kind: CustomAdamW()})
        registration.start()
        self.addCleanup(registration.stop)
        adam = self.config("adamw")
        configs = (adam, self.config("muon"), replace(adam, lr=0., beta2=.6),
                   replace(adam, kind=CustomAdamW.kind), adam)
        for placement in ("cpu", "device"):
            with self.subTest(gradient=placement):
                store = self.make_store(configs, options=None,
                    placements=[(Residency.STREAMED, placement, "cpu", "cpu")] * len(configs))
                bucket, = store.buckets.values()
                self.assertEqual(len(bucket.keys), len(configs))
                masters = {key: entry.master.clone() for key, entry in store.entries.items()}
                states = {key: {name: value.clone() for name, value in entry.optimizer_state.items()}
                          for key, entry in store.entries.items()}
                for version in range(2):
                    gradients = self.gradients(store, version)
                    for key, entry in store.entries.items():
                        config = entry.spec.optimizer
                        algorithm = get_optimizer(config)
                        direction, states[key] = algorithm.update_direction(
                            gradients[key], states[key], config, version + 1)
                        algorithm.apply_master_(masters[key], direction, config)
                    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
                        graph, _ = self.run_graph_step(store, version, enabled=True)
                    prefix = f"step{version}/optimizer/{bucket.id}/"
                    sibling = prefix + ("cpu_apply" if placement == "cpu" else "apply")
                    self.assertIn(sibling, ancestors(graph, prefix + "adamw_apply"))
                    if placement == "device":
                        self.assertIn(sibling, ancestors(graph, prefix + "gradient_to_cpu"))
                    self.assertEqual(sorted(len(call.args[0]) for call in fused.call_args_list), [1, 2])
                    for key, entry in store.entries.items():
                        torch.testing.assert_close(entry.master, masters[key])
                        torch.testing.assert_close(dict(entry.optimizer_state), states[key])
                        torch.testing.assert_close(entry.gradient, gradients[key], rtol=0, atol=0)
                        self.assertEqual((entry.version, entry.optimizer_step), (version + 1, version + 1))
                    self.assert_drained(store)

    def test_cpu_adamw_validates_every_reader_before_writing_and_releases_gradient_slot(self):
        torch = self.torch
        base = RuntimeOptimizerConfig(kind="adamw", bindings={"lr": "optim.lr"})
        store = self.make_store([base, base], options=None,
                                placements=[(Residency.RESIDENT, "device", "cpu", "cpu")] * 2)
        bucket, = store.bucket_order
        store.begin_step(0)
        values = self.gradients(store, 0)
        for key, gradient in values.items():
            store.gradient(key).copy_(gradient)
        config = replace(base, lr=.081)
        ctx = TaskContext("bound-update", {}, None, bindings=SimpleNamespace(optimizer_configs={id(base): config}))
        initial = {k: e.master.clone() for k, e in store.entries.items()}
        staged = store.stage_weights(("weight1",), 0)
        reader = store.load_weights(staged, ctx)
        staged.release()
        packet = store.copy_cpu_adamw_gradients(bucket, ctx)
        with self.assertRaisesRegex(RuntimeError, "readers"):
            store.apply_cpu_adamw(bucket, 0, .25, ctx, gradients=packet)
        self.assertTrue(packet.host.released)
        for key, entry in store.entries.items():
            torch.testing.assert_close(entry.master, initial[key], rtol=0, atol=0)
            self.assertTrue(all(torch.count_nonzero(t) == 0 for t in entry.optimizer_state.values()))
            self.assertEqual((entry.master_version, entry.optimizer_step), (0, 0))
        store.release_weights(reader)
        packet = store.copy_cpu_adamw_gradients(bucket, ctx)
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
            store.apply_cpu_adamw(bucket, 0, .25, ctx, gradients=packet)
            self.assertEqual(fused.call_count, 1)
            self.assertEqual(fused.call_args.kwargs["lr"], .081)
        self.assertTrue(packet.host.released)
        self.publish(store, 1, ctx)
        self.assert_drained(store)
        for key, entry in store.entries.items():
            algorithm = get_optimizer(config)
            direction, state = algorithm.update_direction(values[key] * .25,
                algorithm.initial_state(initial[key], config), config, 1)
            algorithm.apply_master_(initial[key], direction, config)
            torch.testing.assert_close(entry.master, initial[key])
            torch.testing.assert_close(dict(entry.optimizer_state), state)

    def test_matrix_batch_failure_retires_tentative_slots_before_publication(self):
        config = self.config("muon")
        for gradient, master, state in (("device", "cpu", "cpu"), ("cpu", "cpu", "cpu"),
                                        ("device", "device", "cpu")):
            with self.subTest(gradient=gradient, master=master):
                store = self.make_store([config] * 2, options=None, matrix_batch_bytes=1 << 16,
                    placements=[(Residency.RESIDENT, gradient, master, state)] * 2)
                bucket, = store.bucket_order
                store.begin_step(0)
                before = {k: (e.master.clone(), e.optimizer_state["momentum"].clone()) for k, e in store.entries.items()}
                if gradient == "cpu":
                    packet = store.prepare_cpu_update(bucket)
                    store.load_cpu_transform(packet, self.ctx)
                    compute = lambda: store.compute_cpu_transform(packet, self.ctx)
                elif master == "device":
                    packet = store.stage_component_update(bucket)
                    store.load_component_update(packet, self.ctx)
                    compute = lambda: store.compute_component_update(packet, self.ctx)
                else:
                    host = store.stage_optimizer_bucket(bucket)
                    packet = store.load_optimizer_bucket(host, self.ctx)
                    host.release()
                    compute = lambda: store.compute_bucket_update(bucket, packet, self.ctx)
                with patch("torch.stack", side_effect=MemoryError("cannot pack matrices")) as stack:
                    with self.assertRaisesRegex(MemoryError, "cannot pack matrices"):
                        compute()
                stack.assert_called_once()
                self.assert_drained(store)
                for key, entry in store.entries.items():
                    self.torch.testing.assert_close(entry.master, before[key][0], rtol=0, atol=0)
                    self.torch.testing.assert_close(entry.optimizer_state["momentum"], before[key][1], rtol=0, atol=0)
                    self.assertEqual((entry.version, entry.master_version, entry.optimizer_step), (0, 0, 0))

    def test_matrix_batch_unconfirmed_completion_keeps_leases_and_original_error(self):
        from unittest.mock import Mock
        config = self.config("muon")
        store = self.make_store([config] * 2, options=None, matrix_batch_bytes=1 << 16)
        bucket, = store.bucket_order
        store.begin_step(0)
        packet = store.stage_component_update(bucket)
        store.load_component_update(packet, self.ctx)
        complete = Mock(side_effect=RuntimeError("device not drained"))
        with patch.object(store.weights, "device_operations", replace(store.device_operations,
                          complete_external_event=complete)), patch("torch.stack", side_effect=MemoryError("cannot pack")):
            with self.assertRaisesRegex(MemoryError, "cannot pack") as failure:
                store.compute_component_update(packet, self.ctx)
        self.assertIn("device not drained", str(failure.exception.__cause__))
        resources = complete.call_args.kwargs["resources"]
        self.assertTrue(any(resource is packet.device_output for resource in resources))
        self.assertFalse(packet.device_output.released)
        self.assertFalse(packet.computed)
        # The injected event is simulated on CPU, where work has completed.
        packet.device_output.release()
        self.assert_drained(store)

    def test_muon_matrix_batches_preserve_offload_and_publication(self):
        placements = [placement for placement in (
            (Residency.RESIDENT, "device", "device", "device"),
            (Residency.RESIDENT, "device", "device", "cpu"),
            (Residency.STREAMED, "device", "cpu", "cpu"),
            (Residency.STREAMED, "cpu", "cpu", "cpu"),
        ) for _ in range(2)]
        configs = [self.config("muon")] * len(placements)
        reference = self.make_store(configs, options=None, placements=placements)
        batched = self.make_store(configs, options=None, placements=placements, matrix_batch_bytes=1 << 16)
        compiled = self.make_store(configs, options={"backend": self.aot_backend}, placements=placements,
                                   matrix_batch_bytes=1 << 16)
        self.assertTrue(all(len(bucket.keys) == 2 for bucket in batched.buckets.values()))
        for version, enabled in enumerate((True, False, True)):
            self.run_graph_step(reference, version, enabled=enabled)
            calls_before = len(self.compiled_calls)
            for store in (batched, compiled):
                self.run_graph_step(store, version, enabled=enabled)
                self.assert_states_equal(store, reference)
                actual = store.state_dict()["parameters"]
                expected = reference.state_dict()["parameters"]
                for key in actual:
                    self.torch.testing.assert_close(actual[key]["backing"], expected[key]["backing"])
                    self.assertEqual(actual[key]["optimizer_step"], (1, 1, 2)[version])
            self.assertEqual(len(self.compiled_calls) > calls_before, enabled)

    def test_legacy_single_and_bucket_candidates_match_eager_and_discard_without_mutation(self):
        for kind in ("adamw", "muon"):
            for mode in ("single", "bucket"):
                with self.subTest(kind=kind, mode=mode):
                    configurations = [self.config(kind)] * (1 if mode == "single" else 2)
                    placements = [(Residency.STREAMED, "device", "cpu", "cpu")] * len(configurations)
                    eager = self.make_store(configurations, options=None, placements=placements, planned=mode == "bucket")
                    compiled = self.make_store(configurations, options={"backend": self.aot_backend},
                                               placements=placements, planned=mode == "bucket")
                    for version in range(2):
                        for store in (eager, compiled):
                            store.begin_step(version)
                            for key, gradient in self.gradients(store, version).items():
                                store.gradient(key).copy_(gradient)
                            key = "weight0" if mode == "single" else store.bucket_order[0]
                            if mode == "bucket" and kind == "adamw" and store is eager:
                                gradients = store.copy_cpu_adamw_gradients(key, self.ctx)
                                store.apply_cpu_adamw(key, version, 1., self.ctx, gradients=gradients)
                                self.publish(store, version + 1)
                                continue
                            stage = store.stage_optimizer if mode == "single" else store.stage_optimizer_bucket
                            load = store.load_optimizer if mode == "single" else store.load_optimizer_bucket
                            compute = store.compute_update if mode == "single" else store.compute_bucket_update
                            copy = store.copy_update_to_cpu if mode == "single" else store.copy_bucket_update_to_cpu
                            apply = store.apply_update if mode == "single" else store.apply_bucket_update
                            for accepted in ((False, True) if version == 0 else (True,)):
                                before = {name: entry.master.clone() for name, entry in store.entries.items()}
                                staged = stage(key)
                                loaded = load(staged, self.ctx)
                                staged.release()
                                calls_before = len(self.compiled_calls)
                                candidate = compute(key, loaded, self.ctx)
                                self.assertEqual(len(self.compiled_calls) - calls_before, int(store is compiled))
                                packet = copy(candidate, self.ctx)
                                store.release_bucket_update(candidate, loaded)
                                apply(packet, commit=accepted, ctx=self.ctx)
                                if not accepted:
                                    for name, entry in store.entries.items():
                                        self.torch.testing.assert_close(entry.master, before[name], rtol=0, atol=0)
                                        self.assertEqual(entry.optimizer_step, 0)
                                        self.assertTrue(all(self.torch.count_nonzero(value) == 0
                                                            for value in entry.optimizer_state.values()))
                                    self.assert_drained(store)
                            self.publish(store, version + 1)
                        self.assert_states_equal(compiled, eager)

    def test_managed_muon_task_preserves_independent_units_and_candidate_lifetime(self):
        from tests.optimizer_task_fixtures import fixture, plan

        torch = self.torch
        config = self.config("muon")
        parameters, groups, bindings = fixture()
        layout = plan(parameters, groups, bindings, optimizer_configs={"w": config},
                      optimizer_unit_layouts={"w": OptimizerUnitLayout(0, 2)})
        task = layout.optimizer_plan.tasks[0]
        host = ParameterStore("cpu", rank=task.host_rank, optimizer_compile_options={"backend": self.aot_backend})
        self.addCleanup(host.close)
        host._configure_optimizer_tasks(layout.optimizer_plan)
        state = host.optimizer_unit_states[task.id]
        algorithm = get_optimizer(config)
        reference = [algorithm.initial_state_for_shape(task.math_shape[1:], config, device="cpu")
                     for _ in range(task.math_shape[0])]
        self.assertGreater(len(reference), 1)
        for version in range(2):
            gradient = torch.sin(torch.arange(task.numel).reshape(task.shape) * .13 + version)
            before = {name: value.clone() for name, value in state.states.items()}
            expected, next_states = [], []
            for index, unit in enumerate(gradient.split(2, dim=0)):
                direction, values = algorithm.update_direction(unit * .4, reference[index], config, version + 1)
                expected.append(direction)
                next_states.append(values)
            for accepted in ((False, True) if version == 0 else (True,)):
                calls_before = len(self.compiled_calls)
                candidate = host.compute_task(task.id, gradient, .4, version, self.ctx)
                self.assertEqual(len(self.compiled_calls), calls_before + 1)
                torch.testing.assert_close(candidate.direction, torch.cat(expected), atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(state.states, before, rtol=0, atol=0)
                with self.assertRaisesRegex(RuntimeError, "outstanding candidate"):
                    host.compute_task(task.id, gradient, .4, version, self.ctx)
                if accepted:
                    host.copy_task_candidate(candidate, self.ctx)
                    host.commit_task(candidate)
                else:
                    host.discard_task(candidate)
                    torch.testing.assert_close(state.states, before, rtol=0, atol=0)
                self.assertTrue(candidate.consumed)
                self.assertIsNone(candidate.direction)
                self.assertFalse(candidate.states)
                self.assertFalse(candidate.retained)
                self.assertEqual(host.pool.used_bytes, 0)
            reference = next_states
            torch.testing.assert_close(state.states["momentum"], torch.stack([value["momentum"] for value in reference]))
            self.assertEqual((state.version, state.optimizer_step), (version + 1, version + 1))
            with self.assertRaisesRegex(RuntimeError, "stale version"):
                host.compute_task(task.id, gradient, .4, version, self.ctx)

    def test_declared_boundaries_reuse_all_preparations_and_retire_replaced_or_closed_regions(self):
        import gc
        import weakref
        from unittest.mock import patch

        created = []
        class PreparedMath:
            def __init__(self, *args, **kwargs):
                created.append(weakref.ref(self))

            def __call__(self, *args, **kwargs):
                return ()

        config = self.config("muon")
        store = self.make_store([config] * 257, options={}, planned=False)
        self.assertEqual(len(store.bucket_order), 257)
        with patch("tierweave.training.optimizers.compiled.CompiledOptimizerMath", PreparedMath):
            for step in (1, 2):
                for bucket_id in store.bucket_order:
                    entry = store.entries[store.buckets[bucket_id].keys[0]]
                    request = ((entry.gradient, entry.optimizer_state, config, step),)
                    store._optimizer_math(("bucket", bucket_id), request)
                self.assertEqual(len(created), len(store.bucket_order))
                self.assertTrue(all(reference() is not None for reference in created))
            first = store.bucket_order[0]
            entry = store.entries[store.buckets[first].keys[0]]
            store._optimizer_math(("bucket", first),
                ((entry.gradient, entry.optimizer_state, replace(config, ns_steps=3), 3),))
            gc.collect()
            self.assertEqual(len(created), 258)
            self.assertIsNone(created[0]())
            self.assertEqual(len(store._compiled_optimizer_math), 257)
            store.close()
            gc.collect()
            self.assertFalse(store._compiled_optimizer_math)
            self.assertTrue(all(reference() is None for reference in created))


if __name__ == "__main__":
    unittest.main()
