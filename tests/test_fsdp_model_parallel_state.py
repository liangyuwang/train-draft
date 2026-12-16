"""Keep disjoint TP ranges fixed while changing FSDP ownership with real DCP."""
from contextlib import closing
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, ParameterShard
from tierweave.training import (
    CheckpointError, CheckpointManager, OptimizerConfig, ParameterLayoutSpec,
    ParameterSpec, ParameterStore, ParameterStoreState,
)
from tierweave.training.planning import plan_bucket_layout


def _mesh(dp):
    ranks = tuple(range(2 * dp))
    groups = [GroupSpec("dp", "replica", ranks)]
    groups.extend(GroupSpec(f"dp/{i}", "replica", ranks[i::2]) for i in range(2))
    groups.extend(GroupSpec(f"tp/{i}", "tensor", ranks[2 * i:2 * i + 2]) for i in range(dp))
    return ParallelTopology(GroupRegistry(len(ranks), tuple(groups)))


def _shards(i):
    ranges = tuple((offset + i * 2, offset + i * 2 + 2) for offset in (0, 4, 8))
    return {f"qkv/tp/{i}": ParameterShard("qkv", (5, 12), 1, ranges),
            "scale": ParameterShard("scale", (5,), gradient_reduction="sum")}


def _provider(mesh, rank, communicator=None):
    import torch

    placement = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    fields = dict(state_names=("first_moment", "second_moment"), **placement)
    params = [ParameterLayoutSpec("scale", (5,), 0, "dp", owner_rank=0, **fields)]
    params.extend(ParameterLayoutSpec(f"qkv/tp/{i}", (5, 6), 0, f"dp/{i}", owner_rank=i, **fields)
                  for i in range(2))
    layout = plan_bucket_layout(params, mesh.groups(), rank_stages=dict.fromkeys(range(mesh.world_size), 0))
    i = rank % 2
    # The reference uses independent global coordinates. DP cuts through a local row.
    all_columns = torch.arange(60, dtype=torch.float32).view(5, 3, 2, 2)
    local = all_columns[:, :, i, :].reshape(-1)
    width = 30 // (mesh.world_size // 2)
    scale = torch.arange(5, dtype=torch.float32) + 100
    n = (5 + mesh.world_size - 1) // mesh.world_size
    expected = {f"qkv/tp/{i}": local[rank // 2 * width:(rank // 2 + 1) * width],
                "scale": scale[rank * n:(rank + 1) * n]}
    specs = {key: ParameterSpec(key, optimizer=OptimizerConfig(kind="adamw"), **placement) for key in expected}
    initial = expected if mesh.world_size == 4 else {k: torch.zeros_like(v) for k, v in expected.items()}
    store = ParameterStore.from_plan(layout, specs, initial, rank=rank, device="cpu", communicator=communicator,
        optimizer_partition="sliced", weight_partition="sharded", initial_value_layout="owned")
    return ParameterStoreState(store, parameter_shards=_shards(i)), expected


def _worker(rank, dp, rendezvous, directory):
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups

    mesh = _mesh(dp)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=mesh.world_size,
                            timeout=timedelta(seconds=60))
    try:
        with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
            provider, expected = _provider(mesh, rank, Communicator(groups))
            with (closing(provider.store), CheckpointManager(directory, rank=rank, world_size=mesh.world_size,
                  control_group=dist.group.WORLD, max_staging_bytes=provider.estimate_snapshot_bytes()) as manager):
                _exercise(manager, provider, expected, rank, dp)
    finally:
        dist.destroy_process_group()


def _exercise(manager, provider, expected, rank, dp):
    import torch

    check = unittest.TestCase()
    store = provider.store
    key = f"qkv/tp/{rank % 2}"
    check.assertEqual(store.entries.keys(), expected.keys())
    count = sum(value.numel() for value in expected.values())
    check.assertEqual(provider.estimate_snapshot_bytes(), 12 * count)
    check.assertEqual(sum(value.numel() for value in store.arenas.values()), 4 * count)
    if dp == 2:
        state = provider.state_dict()
        for saved in state["parameters"].values():
            saved["version"] = 3
            if saved["master"] is not None:
                saved["optimizer_step"] = 2
                saved["optimizer_state"]["first_moment"].copy_(saved["master"] + 1)
                saved["optimizer_state"]["second_moment"].copy_(saved["master"] + 2)
        provider.load_state_dict(state)
        # One replica describes a different stripe with the same local shape.
        shards = _shards(rank % 2)
        if rank == 2:
            shards[key] = _shards(1)["qkv/tp/1"]
        invalid = ParameterStoreState(store, parameter_shards=shards)
        with check.assertRaisesRegex(CheckpointError, "qkv/tp/0"):
            manager.save(step=3, states={"model": invalid}, compatibility={})
        manager.save(step=3, states={"model": provider}, compatibility={})
    else:
        # These adjacent ranges still cover the tensor, but change TP coordinates.
        shards = _shards(rank % 2)
        start = 6 * (rank % 2)
        shards[key] = ParameterShard("qkv", (5, 12), 1, ((start, start + 6),))
        invalid = ParameterStoreState(store, parameter_shards=shards)
        with check.assertRaisesRegex(CheckpointError, "unchanged TP"):
            manager.load(states={"model": invalid}, expected_compatibility={}, reshard=True)
        check.assertEqual(store.entries[key].master.count_nonzero().item(), 0)
        info = manager.load(states={"model": provider}, expected_compatibility={}, reshard=True)
        check.assertEqual(info.step, 3)
    for key, reference in expected.items():
        entry = store.entries[key]
        check.assertEqual(entry.version, 3)
        check.assertIsNone(entry.backing)
        check.assertEqual(entry.gradient.numel(), reference.numel())
        if reference.numel():
            check.assertEqual((entry.master_version, entry.optimizer_step), (3, 2))
            torch.testing.assert_close(entry.master, reference)
            torch.testing.assert_close(entry.optimizer_state["first_moment"], reference + 1)
            torch.testing.assert_close(entry.optimizer_state["second_moment"], reference + 2)
        else:
            check.assertIsNone(entry.master)
            check.assertEqual(entry.optimizer_step, 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ModelParallelStateTests(unittest.TestCase):
    def test_disjoint_tp_coordinates_survive_a_dp_change(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            for dp in (2, 3):
                rendezvous = (Path(root) / f"group-{dp}").as_uri()
                mp.spawn(_worker, args=(dp, rendezvous, str(Path(root) / "checkpoint")), nprocs=2 * dp)
