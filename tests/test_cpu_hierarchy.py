"""External-only distributed CPU hierarchy regressions; not executed here."""
from datetime import timedelta
from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def _hierarchy_worker(rank, world_size, rendezvous):
    import torch
    import torch.distributed as dist

    from tierweave.core import Lane, MemoryDomain, ParallelMesh, ResourceTopology, TaskContext
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tierweave.training.planning.buckets import plan_bucket_layout
    from tierweave.runtime import Communicator, ProcessGroups, Residency
    from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=30))
    # Two accumulation partitions inside one coherent domain exercise both
    # hierarchy levels without requiring CUDA or an external network.
    topology = ResourceTopology(dict.fromkeys(range(4), 0),
                                (MemoryDomain("shared", (0, 1, 2, 3)),),
                                accumulation_groups=((0, 1), (2, 3)))
    mesh = ParallelMesh(1, 4, topology=topology)
    groups = ProcessGroups.create(mesh, backend="gloo", warmup=False)
    communicator = Communicator(groups)
    config = OptimizerConfig(kind="adamw", lr=0.03)
    declarations = tuple(ParameterLayoutSpec(
        key, (2, 2), 0, "dense_dp/0", residency="streamed",
        state_names=("first_moment", "second_moment"), owner_rank=owner,
        gradient_residency="cpu",
    ) for key, owner in (("a", 0), ("b", 3)))
    layout = plan_bucket_layout(declarations, mesh.groups(), rank_stages=dict.fromkeys(range(4), 0),
                                topology=topology, bucket_target_bytes=16)
    # The merged backing/gradient arenas use targets distinct from at least
    # one initializer/optimizer owner while every bucket remains contiguous.
    layout = replace(layout, buffers=tuple(
        replace(buffer, cpu_locations=(1, 1, 3, 3))
        if buffer.kind in {"backing", "gradient"} else buffer for buffer in layout.buffers
    ))
    specifications = {item.key: ParameterSpec(
        item.key, residency=Residency.STREAMED, optimizer=config, gradient_residency="cpu",
    ) for item in declarations}
    store = ParameterStore.from_plan(layout, specifications, {key: torch.ones(2, 2) for key in specifications},
                                    device="cpu", rank=rank, communicator=communicator)
    store.configure_slots(1, 1, invocation_keys=(("a", "b"),), grad_transfer_window=1)
    checkpoint = store.state_dict()

    def context(order=0):
        return TaskContext("test", {}, None, lane=Lane.CPU_COMM, communication_order=order)

    def contribute(version, multiplier):
        lease = store.reserve_gradient_transfer(("a", "b"), version)
        packet = {key: None if multiplier is None else torch.full((2, 2), (rank + 1) * multiplier)
                  for key in specifications}
        store.accumulate_cpu_gradients(store.copy_gradients_to_cpu(packet, lease, context()))

    def reduce_and_check(expected):
        for index, bucket in enumerate(layout.buckets):
            communicator.host_reduce(context(index), bucket.id, store.bucket_gradient(bucket.id))
            if rank == bucket.owner_rank:
                torch.testing.assert_close(store.bucket_gradient(bucket.id), torch.full((4,), expected))

    try:
        store.begin_step(0)
        contribute(0, 1.0)
        contribute(0, 2.0)
        reduce_and_check(30.0)  # A shared local sum is sent once, not once per GPU rank.
        for index, bucket in enumerate(layout.buckets):
            if rank == bucket.owner_rank:
                store.apply_cpu_update(store.prepare_cpu_update(bucket.id))
            communicator.host_broadcast(context(index), bucket.id, store.bucket_backing(bucket.id),
                prepare=lambda bucket=bucket: store.prepare_cpu_publication(bucket.id, 1))
            store.commit_cpu_publication(bucket.id, 1)
            torch.testing.assert_close(store.bucket_backing(bucket.id),
                                       torch.full((4,), 0.97).to(torch.bfloat16))
        store.begin_step(1)
        contribute(1, None)
        reduce_and_check(0.0)
        # Rewinding a checkpoint must rewind the shared gradient epoch as well.
        store.load_state_dict(checkpoint)
        store.begin_step(0)
        contribute(0, 1.0)
        reduce_and_check(10.0)
        assert store.pool.active_leases == 0
    finally:
        store.close()
        groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable; never install dependencies")
class CpuHierarchyTests(unittest.TestCase):
    def test_shared_host_sums_owner_updates_publication_and_checkpoint_epochs(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(_hierarchy_worker, args=(4, rendezvous), nprocs=4, join=True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class SharedGradientEpochTests(unittest.TestCase):
    def setUp(self):
        import torch

        from tierweave.core import GroupSpec, TaskContext
        from tierweave.training import ParameterSpec, ParameterStore
        from tierweave.training.state.layout import ParameterLayoutSpec
        from tierweave.training.planning import plan_bucket_layout

        self.torch = torch
        parameters = tuple(ParameterLayoutSpec(key, (2, 2), 0, "replicas", dtype="float32",
                                               gradient_residency="cpu") for key in ("a", "b"))
        plan = plan_bucket_layout(parameters, (GroupSpec("replicas", "shared", (0,)),),
                                  rank_stages={0: 0}, bucket_target_bytes=16)
        specs = {key: ParameterSpec(key, dtype="float32", gradient_residency="cpu") for key in ("a", "b")}
        self.store = ParameterStore.from_plan(plan, specs, {key: torch.ones(2, 2) for key in specs},
                                              device="cpu", max_pinned_bytes=65536)
        self.addCleanup(self.store.close)
        self.context = TaskContext("test", {}, None)
        self.arena = self.store._gradient_arenas["a"]
        self.assertIs(self.arena, self.store._gradient_arenas["b"])

    def transfer(self, values):
        lease = self.store.reserve_gradient_transfer(tuple(values), 0)
        packet = {key: None if value is None else self.torch.full((2, 2), float(value))
                  for key, value in values.items()}
        return self.store.copy_gradients_to_cpu(packet, lease, self.context)

    def test_none_first_contribution_clears_all_parameters_once_and_restore_rewinds(self):
        checkpoint = self.store.state_dict()
        self.store.begin_step(0)
        with self.arena.lock():
            self.arena.tensor.fill_(9)
        self.store.accumulate_cpu_gradients(self.transfer({"a": None}))
        self.torch.testing.assert_close(self.arena.tensor, self.torch.zeros(8))
        self.store.accumulate_cpu_gradients(self.transfer({"b": 2}))
        self.store.accumulate_cpu_gradients(self.transfer({"a": 3}))
        self.store.accumulate_cpu_gradients(self.transfer({"a": 1}))
        self.torch.testing.assert_close(self.store.gradient("a"), self.torch.full((2, 2), 4.0))
        self.torch.testing.assert_close(self.store.gradient("b"), self.torch.full((2, 2), 2.0))
        with self.arena.lock():
            self.assertEqual(self.arena.read_version(), 0)
        self.store.load_state_dict(checkpoint)
        with self.arena.lock():
            self.assertEqual(self.arena.read_version(), -1)
            self.torch.testing.assert_close(self.arena.tensor, self.torch.zeros(8))
        self.store.begin_step(0)
        self.store.accumulate_cpu_gradients(self.transfer({"b": 5}))
        self.torch.testing.assert_close(self.store.gradient("a"), self.torch.zeros(2, 2))
        self.torch.testing.assert_close(self.store.gradient("b"), self.torch.full((2, 2), 5.0))
        self.assertEqual(self.store.pool.active_leases, 0)

    def test_stale_shared_epoch_rejects_contribution_without_touching_payload(self):
        self.store.begin_step(0)
        with self.arena.lock():
            self.arena.tensor.fill_(7)
            self.arena.write_version(1)
        for value in (None, 3):
            with self.subTest(value=value):
                transfer = self.transfer({"a": value})
                with self.assertRaisesRegex(RuntimeError, "stale gradient contribution"):
                    self.store.accumulate_cpu_gradients(transfer)
                self.assertTrue(transfer.host.released)
                self.assertEqual(transfer.gradients, {})
                with self.arena.lock():
                    self.assertEqual(self.arena.read_version(), 1)
                    self.torch.testing.assert_close(self.arena.tensor, self.torch.full((8,), 7.0))
        self.assertEqual(self.store.pool.active_leases, 0)

    def test_invalid_version_and_failed_clear_do_not_publish_a_new_epoch(self):
        self.store.begin_step(0)
        with self.arena.lock():
            self.arena.tensor.fill_(6)
        for version in (False, 0.0):
            with self.subTest(version=version):
                transfer = self.transfer({"a": 1})
                transfer.version = version  # Equal to 0, but not an integer epoch.
                with self.assertRaisesRegex(ValueError, "Gradient version"):
                    self.store.accumulate_cpu_gradients(transfer)
                self.assertTrue(transfer.host.released)
        transfer = self.transfer({"b": 2})
        with patch.object(self.arena.tensor, "zero_", side_effect=RuntimeError("clear failed")):
            with self.assertRaisesRegex(RuntimeError, "clear failed"):
                self.store.accumulate_cpu_gradients(transfer)
        with self.arena.lock():
            self.assertEqual(self.arena.read_version(), -1)
            self.torch.testing.assert_close(self.arena.tensor, self.torch.full((8,), 6.0))
        self.assertTrue(transfer.host.released)
        self.assertEqual(transfer.gradients, {})
        self.assertEqual(self.store.pool.active_leases, 0)


if __name__ == "__main__":
    unittest.main()
