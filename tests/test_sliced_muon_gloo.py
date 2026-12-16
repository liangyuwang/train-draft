"""Compare Muon on flat DP intervals with complete matrices and independent heads."""
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _worker(rank, size, rendezvous, directory, sharded):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups
    from tierweave.training.checkpointing import CheckpointManager
    from tierweave.training.optimizers import OptimizerUnitLayout

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size,
                            timeout=timedelta(seconds=45))
    try:
        group = GroupSpec("copies", "replica", tuple(range(size)))
        topology = ParallelTopology(GroupRegistry(size, (group,)))
        rows = OptimizerUnitLayout(0, 2)
        cases = [((6, 4), rows)]
        if size == 2:
            cases.extend([((8, 4), rows), ((4, 6), OptimizerUnitLayout(1, 2)), ((9, 4), None),
                          ((1, 1), OptimizerUnitLayout(0, 1))])
        with CheckpointManager(directory, rank=rank, world_size=size, control_group=dist.group.WORLD) as manager:
            for shape, units in cases:
                with closing(ProcessGroups.create(topology, backend="gloo", warmup=False)) as groups:
                    _compare(rank, groups, group, shape, units, manager, sharded)
    finally:
        dist.destroy_process_group()


def _compare(rank, groups, group, shape, units, manager, sharded):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tests.test_checkpoint_distributed import _equal
    from tierweave.core import ParameterShard
    from tierweave.runtime import Communicator, Executor, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, OptimizerConfig, ParameterLayoutSpec, ParameterSpec,
        ParameterStore, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.checkpointing import ParameterStoreState
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    torch.manual_seed(242)
    size = group.size
    model = nn.Linear(shape[1], shape[0], bias=units is None)
    weights = dict(model.named_parameters())
    config = OptimizerConfig(kind="muon", lr=.031, weight_decay=.13, momentum=.72,
                             ns_steps=3, nesterov=units is not None, orthogonal_dtype="float32")
    adamw = OptimizerConfig(kind="adamw", lr=.017, weight_decay=.02)
    options = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    specs, params, shards, states = {}, [], {}, {}
    for key, weight in weights.items():
        recipe = config if key == "weight" else adamw
        algorithm = get_optimizer(recipe)
        fields = algorithm.initial_state(weight, recipe)
        states[key] = fields
        specs[key] = ParameterSpec(key, optimizer=recipe, **options)
        shards[key] = ParameterShard(f"model.{key}", tuple(weight.shape))
        params.append(ParameterLayoutSpec(key, tuple(weight.shape), 0, group.name, owner_rank=0,
                                          state_names=tuple(fields), **options))
    # Force three separate split transfers for the column case.
    column = shape == (4, 6)
    layout = plan_bucket_layout(params, (group,), rank_stages=dict.fromkeys(group.ranks, 0),
                                optimizer_group_bytes=32 if column else 512)
    comm = Communicator(groups, implementations={group.name: {
        "reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}})
    initial = {k: torch.zeros_like(v) if size == 3 else v.detach().clone() for k, v in weights.items()}
    store = ParameterStore.from_plan(layout, specs, initial, rank=rank, device="cpu", communicator=comm,
        optimizer_partition="sliced", weight_partition="sharded" if sharded else "replicated",
        sliced_unit_layouts={} if units is None else {"weight": units})
    calls = (Invocation("linear", FunctionalBlock(deepcopy(model).to("meta"), {k: k for k in weights})),)
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        provider = ParameterStoreState(store, parameter_shards=shards)
        if size == 3:
            info = manager.load(states={"model": provider}, expected_compatibility={}, reshard=True)
            assert info.step == 2
        engine = TrainingEngine(store, calls, Executor(backend, capacities={"communication_temporary_bytes": 2048}),
            config=EngineConfig(check_finite=True, max_grad_norm=.035, optimizer_window=2 if column else 1), communicator=comm)

        def loss(output, target):
            return (output - target).square().sum()

        for step in range(3):
            model.zero_grad(set_to_none=True)
            x = torch.arange(6 * shape[1], dtype=torch.float32).view(6, -1).sin() + step * .025
            y = torch.arange(6 * shape[0], dtype=torch.float32).view(6, -1).cos() - step * .15
            expected = loss(model(x), y) / 6
            expected.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), .035)
            assert norm > .035
            with torch.no_grad():
                for key, weight in weights.items():
                    recipe = specs[key].optimizer
                    algorithm = get_optimizer(recipe)
                    parts = (weight.split(units.block_size, dim=units.axis) if units else (weight,))
                    for i, unit in enumerate(parts):
                        index = [slice(None)] * weight.ndim
                        if units:
                            index[units.axis] = slice(i * units.block_size, (i + 1) * units.block_size)
                        index = tuple(index)
                        state = {name: field[index] for name, field in states[key].items()}
                        direction, updated = algorithm.update_direction(weight.grad[index], state, recipe, step + 1)
                        algorithm.apply_master_(unit, direction, recipe)
                        for name, field in updated.items():
                            states[key][name][index].copy_(field)
            if size == 3 and step < 2:
                continue
            batches = [Microbatch(x.chunk(size)[rank], y.chunk(size)[rank])]
            with patch.object(comm, "all_to_all", wraps=comm.all_to_all) as exchange:
                result = engine.train_step(batches, loss, loss_scale=1 / 6, control_group=dist.group.WORLD)
                # DP=2 cuts the middle row head in half. DP=3 owns complete heads.
                aligned = size == 3 or shape in {(8, 4), (1, 1)}
                assert exchange.call_count == (0 if aligned else 6 if column else 2)
                if shape == (6, 4) and not aligned:
                    assert sum(exchange.call_args_list[0].kwargs["input_splits"]) == 4
            actual = torch.tensor(result.local_loss)
            dist.all_reduce(actual)
            torch.testing.assert_close(actual, expected.detach())
            offset = 0
            width = (sum(w.numel() for w in weights.values()) + size - 1) // size
            for key in layout.parameter_order:
                weight, entry = weights[key], store.entries[key]
                if sharded:
                    assert entry.gpu_weight is entry.backing is None
                    offset, width = 0, (weight.numel() + size - 1) // size
                else:
                    torch.testing.assert_close(entry.gpu_weight, weight, atol=2e-6, rtol=5e-5)
                start = max(0, rank * width - offset)
                stop = min(weight.numel(), (rank + 1) * width - offset)
                offset += weight.numel()
                if start >= stop:
                    assert entry.master is None and not entry.optimizer_state
                    continue
                assert entry.optimizer_step == entry.master_version == entry.version == step + 1
                torch.testing.assert_close(entry.master, weight.flatten()[start:stop], atol=2e-6, rtol=5e-5)
                assert entry.optimizer_state.keys() == states[key].keys()
                for name, full in states[key].items():
                    torch.testing.assert_close(entry.optimizer_state[name], full.flatten()[start:stop],
                                               atol=1e-8, rtol=5e-5)
            if shape == (6, 4) and step == 1:
                manager.save(step=2, states={"model": provider}, compatibility={})

        before = store.state_dict()
        with patch.object(comm, "all_to_all", wraps=comm.all_to_all) as exchange:
            if rank == 1:
                batches[0].target.fill_(float("nan"))
            with unittest.TestCase().assertRaises(FloatingPointError):
                engine.train_step(batches, loss, control_group=dist.group.WORLD)
            exchange.assert_not_called()
        _equal(store.state_dict(), before)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedMuonTests(unittest.TestCase):
    def test_aligned_split_and_mixed_recipes_and_changed_world_momentum(self):
        self._compare(False)

    def test_sharded_weights(self):
        self._compare(True)

    def _compare(self, sharded):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            for size in (2, 3):
                init = (Path(root) / f"group-{size}").as_uri()
                mp.spawn(_worker, args=(size, init, str(Path(root) / "checkpoint"), sharded), nprocs=size)
