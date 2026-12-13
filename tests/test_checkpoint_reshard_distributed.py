"""Cross-world recovery preserves tensors and runtime-bound scheduled updates."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


def _adamw_axis_worker(rank, world, rendezvous, directory, phase):
    import torch
    import torch.distributed as dist
    from tierweave.core import ParameterShard
    from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
    from tierweave.training.checkpointing import CheckpointManager, ParameterStoreState

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    shape = (6, 8)
    # The source ranks each own three disjoint rows. Target ranks own uneven
    # contiguous column bands. Both layouts cover one logical model weight.
    axis = 0 if phase == "save" else 1
    ranges = (tuple((i, i + 1) for i in range(rank, shape[0], world)) if phase == "save"
              else ((shape[1] * rank // world, shape[1] * (rank + 1) // world),))
    shard = ParameterShard("matrix", shape, axis, ranges)
    key = f"{phase}.{rank}"
    store = ParameterStore("cpu", rank=rank)
    try:
        global_value = torch.arange(48, dtype=torch.float32).reshape(shape)
        indices = torch.tensor([i for start, stop in ranges for i in range(start, stop)])
        value = global_value.index_select(axis, indices)
        config = OptimizerConfig(kind="adamw", lr=.01)
        store.register(ParameterSpec(key, owner_rank=rank, dtype="float32", optimizer=config),
                       torch.zeros_like(value))
        provider = ParameterStoreState(store, parameter_shards={key: shard})
        with CheckpointManager(directory, rank=rank, world_size=world, control_group=dist.group.WORLD,
                               max_staging_bytes=4 * value.numel() * value.element_size()) as manager:
            if phase == "save":
                snapshot = provider.state_dict()
                saved = snapshot["parameters"][key]
                saved["version"], saved["optimizer_step"] = 7, 5
                saved["backing"].copy_(value)
                saved["master"].copy_(value + .25)
                saved["optimizer_state"]["first_moment"].copy_(value + 1)
                saved["optimizer_state"]["second_moment"].copy_(value + 2)
                provider.load_state_dict(snapshot)
                manager.save(step=7, states={"store": provider}, compatibility={})
            else:
                manager.load(states={"store": provider}, expected_compatibility={}, reshard=True)
                restored = provider.state_dict()["parameters"][key]
                assert (restored["version"], restored["optimizer_step"]) == (7, 5)
                for actual, delta in ((restored["backing"], 0), (restored["master"], .25),
                                      (restored["optimizer_state"]["first_moment"], 1),
                                      (restored["optimizer_state"]["second_moment"], 2)):
                    torch.testing.assert_close(actual, value + delta, rtol=0, atol=0)
    finally:
        store.close()
        dist.destroy_process_group()


def _worker(rank, world_size, rendezvous, directory, mode, phase):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.core.parameter_layout import ParameterPack, declare_parameter_layout
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Microbatch, ParameterSpec, ParameterStore, StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.checkpointing import CheckpointError, CheckpointManager, MappingState, ParameterStoreState, RNGState
    from tierweave.training.checkpointing import dcp_backend
    from tierweave.training.optimizers import OptimizerUnitLayout, RuntimeOptimizerConfig, get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tests.test_checkpoint_distributed import _equal

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    store = groups = None
    try:
        muon, expanded = mode in {"muon", "whole_axes"}, phase == "expand"
        names = ("whole", "heads") if muon else ("first", "second")
        if mode == "whole_axes":
            names = ("whole",)
        shape = (8, 4) if muon else (4, 4)
        tp_degree = 2 if muon else 1
        tp_rank, dp_rank = rank % tp_degree, rank // tp_degree
        dp_size = world_size // tp_degree
        prefix = {"save": "old", "expand": "packed", "shrink": "restored"}[phase]
        replicas = tuple(GroupSpec(f"{prefix}/replica/{member}", "replica",
                                  tuple(range(member, world_size, tp_degree))) for member in range(tp_degree))
        tp_groups = tuple(GroupSpec(f"{prefix}/tp/{member}", "tp", (2 * member, 2 * member + 1))
                          for member in range(dp_size)) if muon else ()
        partitions = ({group.name: tuple(GroupSpec(f"{prefix}/zero/{member}/{index}", "optimizer_shard", ranks)
                       for index, ranks in enumerate(((0, 1), (2, 3)) if not muon else
                                                     tuple((owner,) for owner in group.ranks)))
                       for member, group in enumerate(replicas)} if expanded else None)
        bound_fields = ("lr", "weight_decay", "momentum", "ns_steps") if muon else ("lr", "weight_decay", "beta1")
        config = RuntimeOptimizerConfig(kind="muon" if muon else "adamw", lr=.013, weight_decay=.04,
            momentum=.8, ns_steps=3, orthogonal_dtype="float32",
            bindings={field: f"optim.{field}" for field in bound_fields})
        algorithm = get_optimizer(config)

        def controls_for(version):
            values = {"lr": .03 if version == 3 else .006, "weight_decay": .01 if version == 3 else .08}
            if muon:
                values.update(momentum=.4 if version == 3 else .7, ns_steps=1 if version == 3 else 2)
            else:
                values["beta1"] = .6 if version == 3 else .8
            return {f"optim.{field}": value for field, value in values.items()}

        axis = 1 if mode == "whole_axes" and expanded else 0
        width = shape[axis] // tp_degree

        def shard_for(name, member):
            return (ParameterShard(f"model.{name}", shape, axis, ((width * member, width * (member + 1)),))
                    if muon else ParameterShard(f"model.{name}", shape))

        def local_value(value, member=tp_rank):
            return value.narrow(axis, width * member, width) if muon else value

        def initial_value(name):
            offset = names.index(name) * .25
            return torch.linspace(-.3, .5, shape[0] * shape[1]).reshape(shape) + offset

        def gradient(name, version):
            return torch.cos(torch.arange(shape[0] * shape[1]).reshape(shape) * .17 + version + names.index(name)) * .1

        key_for = lambda name, member: f"{prefix}.{name}/tp{member}" if muon else f"{prefix}.{name}"
        local_names = {name: key_for(name, tp_rank) for name in names}

        class Objective(nn.Module):
            def __init__(self):
                super().__init__()
                for name in names:
                    self.register_parameter(name, nn.Parameter(local_value(initial_value(name)).clone()))

            def forward(self, coefficients):
                offset, value = 0, coefficients.new_zeros(())
                for name in names:
                    parameter = getattr(self, name)
                    value = value + (parameter.flatten() * coefficients[offset:offset + parameter.numel()]).sum()
                    offset += parameter.numel()
                return value

        module = Objective()
        if expanded and not muon:
            declare_parameter_layout(module, "test.reshard.objective.v1", packs=(
                ParameterPack.from_shapes("pair", tuple((name, shape) for name in names),
                                          (2, *shape), permutation=(1, 2, 0)),))
        if muon:
            declare_parameter_sharding(module, ParameterShardingContract(
                tp_groups[dp_rank], tp_rank,
                tuple(replace(shard_for(name, tp_rank), key=name) for name in names)))
        values = {local_names[name]: parameter.detach().clone() for name, parameter in module.named_parameters()}
        block = FunctionalBlock(module, local_names)
        declarations, bindings = [], []
        for name in names:
            for member in range(tp_degree):
                shard, key = shard_for(name, member), key_for(name, member)
                owner = replicas[member].ranks[0 if phase == "save" else -1]
                declarations.append(ParameterLayoutSpec(key, shard.local_shape, 0, replicas[member].name,
                    dtype="float32", residency="streamed", owner_rank=owner,
                    state_names=() if muon else algorithm.plan(shape, config).state_names,
                    optimizer_unit=f"model.{name}" if muon else None))
                for copy, group in enumerate(tp_groups):
                    bindings.append(OptimizerParameterShard(f"model.{name}", key, 2 * copy + member, group, shard))
        plan = plan_bucket_layout(declarations, (*replicas, *tp_groups),
            rank_stages=dict.fromkeys(range(world_size), 0), bucket_target_bytes=4096 if expanded else 32,
            parameter_layouts=block.parameter_layouts, optimizer_shard_groups=partitions,
            optimizer_parameter_shards=bindings,
            optimizer_configs={f"model.{name}": config for name in names} if muon else None,
            optimizer_unit_layouts={"model.heads": OptimizerUnitLayout(0, 2)} if "heads" in names else None)
        registry = {group.name: group for group in (*replicas, *tp_groups, *plan.optimizer_groups)}
        groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world_size, tuple(registry.values()))),
                                      backend="gloo", warmup=False)
        communicator = Communicator(groups)
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.STREAMED, optimizer=config)
                 for key in values}
        store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=rank,
                                         communicator=communicator, max_pinned_bytes=2 << 20)
        module.to("meta")
        provider = ParameterStoreState(store, parameter_shards=None if muon else {
            local_names[name]: shard_for(name, 0) for name in names})
        progress = {"step": 3 if phase == "save" else 0, "cursor": 9 if phase == "save" else -1}
        torch.manual_seed(1000 + rank)
        states = {"a_progress": MappingState(progress), "store": provider, "z_rng": RNGState()}
        compatibility = {"model": "reshard-fixture", "optimizer": mode}
        root = Path(directory)
        manager = CheckpointManager(root / ("expanded" if phase == "shrink" else "original"),
                                    rank=rank, world_size=world_size, control_group=dist.group.WORLD)

        expected = {name: initial_value(name) + 3 for name in names}
        expected_states = {name: [dict((field.name, torch.full(field.shape, 3.25 + index))
                                     for index, field in enumerate(algorithm.plan(unit.shape, config).states))
                                 for unit in (expected[name].split(2, dim=0) if name == "heads" else (expected[name],))]
                           for name in names}

        def update_expected(version):
            controls = controls_for(version)
            effective = replace(config, **{field: controls[name] for field, name in config.bindings})
            for name in names:
                units = expected[name].split(2, dim=0) if name == "heads" else (expected[name],)
                gradients = gradient(name, version).split(2, dim=0) if name == "heads" else (gradient(name, version),)
                for index, (unit, grad) in enumerate(zip(units, gradients)):
                    direction, expected_states[name][index] = algorithm.update_direction(
                        grad, expected_states[name][index], effective, version)
                    algorithm.apply_master_(unit, direction, effective)

        def check_store(version):
            for name, key in local_names.items():
                entry = store.entries[key]
                assert entry.spec.optimizer == config
                torch.testing.assert_close(entry.backing, local_value(expected[name]), rtol=3e-5, atol=3e-6)
                assert entry.version == version
                if entry.master is not None:
                    torch.testing.assert_close(entry.master, local_value(expected[name]), rtol=3e-5, atol=3e-6)
                    assert entry.optimizer_step == version - 1
                if not muon:
                    for field, value in entry.optimizer_state.items():
                        torch.testing.assert_close(value, expected_states[name][0][field], rtol=3e-5, atol=3e-6)
            for state in store.optimizer_unit_states.values():
                assert state.task.optimizer == config
                name = state.task.unit_key.removeprefix("model.")
                if name == "heads":
                    indices = [index for start, stop in state.task.shards[0].shard.ranges
                               for index in range(start // 2, stop // 2)]
                    wanted = torch.stack([expected_states[name][index]["momentum"] for index in indices])
                else:
                    wanted = expected_states[name][0]["momentum"]
                torch.testing.assert_close(state.states["momentum"], wanted, rtol=3e-5, atol=3e-6)
                assert state.version == version and state.optimizer_step == version - 1

        def save_corrupted(name, step, victim, change):
            save = dcp_backend.save

            def corrupt(directory, payload, *, rank, process_group):
                if rank == victim:
                    payload = deepcopy(payload)
                    change(payload["states"]["store"]["state"])
                return save(directory, payload, rank=rank, process_group=process_group)

            with CheckpointManager(root / name, rank=rank, world_size=world_size,
                                   control_group=dist.group.WORLD) as damaged:
                with patch.object(dcp_backend, "save", corrupt):
                    damaged.save(step=step, states=states, compatibility=compatibility)

        if phase == "save":
            snapshot = store.state_dict()
            for name, key in local_names.items():
                value = snapshot["parameters"][key]
                value["version"], value["optimizer_step"] = 3, 2
                value["backing"].copy_(local_value(expected[name]))
                if value["master"] is not None:
                    value["master"].copy_(local_value(expected[name]))
                for index, tensor in enumerate(value["optimizer_state"].values()):
                    tensor.fill_(3.25 + index)
            for value in snapshot.get("optimizer_tasks", {}).values():
                value["version"], value["optimizer_step"] = 3, 2
                for tensor in value["states"].values():
                    tensor.fill_(3.25)
            store.load_state_dict(snapshot)
            check_store(3)
            manager.save(step=3, states=states, compatibility=compatibility)
            if not muon:
                save_corrupted("damaged", 3, 1,
                    lambda saved: saved["parameters"][local_names[names[0]]]["backing"].add_(1))
        else:
            before, rng = store.state_dict(), torch.get_rng_state().clone()

            def reject(path=None, **options):
                try:
                    manager.load(path, states=states, expected_compatibility=compatibility, **options)
                except CheckpointError:
                    pass
                else:
                    raise AssertionError("Incompatible or ambiguous restore was accepted")
                _equal(store.state_dict(), before)
                assert progress == {"step": 0, "cursor": -1}
                torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

            reject()  # Default restore remains same-layout only.
            reject(reshard=True)  # Cross-world application state needs an explicit policy.
            selected = {"a_progress": 0, "z_rng": None}
            if expanded and not muon:
                reject(root / "damaged", reshard=True, state_sources=selected)
            if not expanded:
                reject(root / "damaged-expanded", reshard=True, state_sources=selected)
            info = manager.load(states=states, expected_compatibility=compatibility,
                                reshard=True, state_sources=selected)
            expected_version = 3 if expanded else 4
            if not expanded:
                update_expected(3)
            assert info.step == expected_version
            assert progress == {"step": expected_version, "cursor": 4 * expected_version - 3}
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            check_store(expected_version)
            with TorchBackend("cpu", cpu_workers=2) as backend:
                engine = TrainingEngine(store, (Invocation("objective", block, activation_bytes=1024),),
                    Executor(backend), communicator=communicator,
                    parameter_groups={key: replicas[tp_rank].name for key in values},
                    behavior=StepBehavior(runtime={name: StepField(
                        "int" if type(getattr(config, field)) is int else "float", getattr(config, field))
                        for field, name in config.bindings}),
                    config=EngineConfig(prefetch_depth=1, optimizer_window=1))
                coefficients = torch.cat([local_value(gradient(name, expected_version)).flatten() for name in names])
                update_expected(expected_version)
                result = engine.train_step((Microbatch(coefficients, torch.zeros(())),),
                    lambda output, target: output - target, loss_scale=1 / dp_size, control_group=dist.group.WORLD,
                    controls=controls_for(expected_version))
                assert result.version == expected_version + 1
            check_store(expected_version + 1)
            if expanded:
                progress.update(step=4, cursor=13)
                with CheckpointManager(root / "expanded", rank=rank, world_size=world_size,
                                       control_group=dist.group.WORLD) as output:
                    output.save(step=4, states=states, compatibility=compatibility)
                if muon:
                    victim = next(task for task in plan.optimizer_plan.tasks if task.copy_index == 1)
                    save_corrupted("damaged-expanded", 4, victim.host_rank,
                        lambda saved: saved["optimizer_tasks"][victim.id]["states"]["momentum"].add_(1))
                else:
                    key = local_names[names[0]]
                    victim = plan.bucket_for_parameter(key).owner_ranks[-1]
                    save_corrupted("damaged-expanded", 4, victim,
                        lambda saved: next(iter(saved["parameters"][key]["optimizer_state"].values())).add_(1))
        manager.close()
        dist.barrier()
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch and NumPy")
class DistributedReshardingTests(unittest.TestCase):
    def _run_world(self, root, mode, phase, world):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with ExitStack() as stack:
            rendezvous = (root / f"rendezvous-{phase}").as_uri()
            paths = [root / f"{phase}-rank{rank}.log" for rank in range(world)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_checkpoint_reshard_distributed",
                "worker", str(rank), str(world), rendezvous, str(root), mode, phase],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(world)]
            try:
                deadline = time.monotonic() + 120
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers) or time.monotonic() >= deadline:
                        break
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)

    def _roundtrip(self, mode):
        with tempfile.TemporaryDirectory(prefix=f"tierweave-reshard-{mode}-") as directory:
            root = Path(directory)
            for phase, world in (("save", 2), ("expand", 4), ("shrink", 2)):
                self._run_world(root, mode, phase, world)

    def test_adamw_disjoint_rows_to_uneven_columns_across_worlds(self):
        with tempfile.TemporaryDirectory(prefix="tierweave-reshard-axes-") as directory:
            root = Path(directory)
            self._run_world(root, "adamw_axes", "save", 2)
            self._run_world(root, "adamw_axes", "restore", 3)

    def test_adamw_dp_owner_hsdp_copy_bucket_and_pack_changes_preserve_next_update(self):
        self._roundtrip("adamw")

    def test_whole_muon_resume_changes_parameter_axis_and_preserves_next_global_update(self):
        self._roundtrip("whole_axes")

    def test_fixed_tp_whole_and_headwise_muon_tasks_redistribute_across_dp_copies(self):
        self._roundtrip("muon")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        if sys.argv[6] == "adamw_axes":
            _adamw_axis_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[7])
            sys.exit(0)
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7])
    else:
        unittest.main()
