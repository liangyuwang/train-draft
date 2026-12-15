"""Real Gloo checkpoint publication, collective prevalidation and task recovery."""
from contextlib import ExitStack
from copy import deepcopy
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


def _equal(actual, expected):
    import torch

    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            _equal(actual[name], expected[name])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _equal(left, right)
    else:
        assert actual == expected, (actual, expected)


def _install_epoch(store, version):
    """Install a nonzero, internally consistent drained snapshot for I/O tests."""
    state = store.state_dict()
    for saved in state["parameters"].values():
        saved["version"], saved["optimizer_step"] = version, max(0, version - 1)
        saved["backing"].add_(version)
        if saved["master"] is not None:
            saved["master"].copy_(saved["backing"])
        for index, value in enumerate(saved["optimizer_state"].values()):
            value.fill_(version + index + .25)
    for saved in state.get("optimizer_tasks", {}).values():
        saved["version"], saved["optimizer_step"] = version, max(0, version - 1)
        for index, value in enumerate(saved["states"].values()):
            value.fill_(version + index + .5)
    store.load_state_dict(state)
    return store.state_dict()


def _setup_store(rank, world_size, mode, *, preconfigure_cpu=False):
    import torch
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.core.parameter_sharding import ParameterShard
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.optimizers.units import OptimizerUnitLayout
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec

    if mode in {"dense", "replicated"}:
        config = OptimizerConfig(kind="adamw")
        group = GroupSpec("replica", "replica", tuple(range(world_size)))
        declarations = [ParameterLayoutSpec("weight", (4, 4), 0, group.name,
            dtype="float32", owner_rank=world_size - 1,
            state_names=get_optimizer(config).plan((4, 4), config).state_names)]
        partitions = ({group.name: tuple(GroupSpec(f"optimizer/{member}", "optimizer_shard", (member,))
                        for member in group.ranks)} if mode == "replicated" else None)
        layout = plan_bucket_layout(declarations, (group,), rank_stages=dict.fromkeys(range(world_size), 0),
                                    bucket_target_bytes=1 << 20, optimizer_shard_groups=partitions)
        initial = {"weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
        configs = {"weight": config}
        declared = {"weight": ParameterShard("model.weight", (4, 4))}
        groups = (group,)
    else:
        tp_size, copies = 2, world_size // 2
        replicas = tuple(GroupSpec(f"replica/tp{member}", "replica", tuple(range(member, world_size, tp_size)))
                         for member in range(tp_size))
        tp_groups = tuple(GroupSpec(f"tp/copy{copy}", "tp", (2 * copy, 2 * copy + 1))
                          for copy in range(copies))
        declarations, bindings, initial, configs = [], [], {}, {}
        config = OptimizerConfig(kind="muon", orthogonal_dtype="float32", ns_steps=2)
        for unit in ("whole", "heads"):
            for member in range(tp_size):
                key = f"{unit}/tp{member}"
                shard = ParameterShard(unit, (8, 4), 0, ((4 * member, 4 * member + 4),))
                declarations.append(ParameterLayoutSpec(key, shard.local_shape, 0, replicas[member].name,
                    dtype="float32", state_names=(), optimizer_unit=unit))
                initial[key] = torch.arange(32, dtype=torch.float32).reshape(8, 4)[4 * member:4 * member + 4].clone()
                configs[key] = config
                for copy, group in enumerate(tp_groups):
                    bindings.append(OptimizerParameterShard(unit, key, 2 * copy + member, group, shard))
        partitions = ({group.name: tuple(GroupSpec(f"optimizer/{member}/{copy}", "optimizer_shard", (owner,))
                      for copy, owner in enumerate(group.ranks)) for member, group in enumerate(replicas)}
                      if mode == "hsdp" else None)
        groups = (*replicas, *tp_groups)
        layout = plan_bucket_layout(declarations, groups, rank_stages=dict.fromkeys(range(world_size), 0),
            bucket_target_bytes=128, optimizer_parameter_shards=tuple(bindings),
            optimizer_configs={"whole": config, "heads": config},
            optimizer_unit_layouts={"heads": OptimizerUnitLayout(0, 2)},
            optimizer_shard_groups=partitions)
        declared = None
    registry = {group.name: group for group in (*groups, *layout.optimizer_groups)}
    process_groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world_size, tuple(registry.values()))),
                                          backend="gloo", warmup=False)
    try:
        if preconfigure_cpu:
            process_groups.configure_cpu(layout.cpu_communication_plan())
        store = ParameterStore.from_plan(layout,
            {key: ParameterSpec(key, dtype="float32", optimizer=configs[key]) for key in initial},
            initial, device="cpu", rank=rank, communicator=Communicator(process_groups))
    except BaseException:
        process_groups.close()
        raise
    return store, process_groups, declared


def _rejected(callback, message):
    from tierweave.training.checkpointing import CheckpointError

    try:
        callback()
    except CheckpointError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("Invalid distributed checkpoint operation was accepted")


def _save_changed_payload(manager, step, states, compatibility, victim, change):
    """Persist rank-local semantic damage through real DCP, with valid checksums."""
    from tierweave.training.checkpointing import dcp_backend

    original = dcp_backend.save

    def changed(directory, payload, *, rank, process_group):
        if rank == victim:
            payload = deepcopy(payload)
            change(payload["states"]["z_store"]["state"])
        return original(directory, payload, rank=rank, process_group=process_group)

    with patch.object(dcp_backend, "save", changed):
        return manager.save(step=step, states=states, compatibility=compatibility)


def _replica_policy_worker(rank, world_size, rendezvous, directory, mode):
    import torch
    import torch.distributed as dist
    from tierweave.training.checkpointing import CheckpointManager, ParameterStoreState

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=50))
    store, groups = None, None
    try:
        store, groups, declarations = _setup_store(rank, world_size, mode.removesuffix("_policy"))
        _install_epoch(store, 3)
        store.check_replicas()
        if mode == "dense_policy":
            # This rank has a compute copy but no optimizer state. Require the
            # snapshot to refresh its stale mirror before comparing copies.
            victim = 0
            entry = store.entries["weight"]
            tensor = entry.gpu_weight if rank == victim else None
            if rank == victim:
                assert entry.master is None
                entry.weight.backing_version = entry.version - 1
        elif store.optimizer_plan is None:
            victim = world_size - 1
            tensor = store.entries["weight"].optimizer_state["first_moment"] if rank == victim else None
        else:
            task = next(task for task in store.optimizer_plan.tasks if task.copy_index == 1)
            victim = task.host_rank
            tensor = next(iter(store.optimizer_unit_states[task.id].states.values())) if rank == victim else None
        if tensor is not None:
            # One actual FP32 representable step, with unchanged metadata.
            tensor.flatten()[0] = torch.nextafter(tensor.flatten()[0], torch.tensor(float("inf")))
        saved = store.state_dict()

        def reject_value(callback, fragment):
            try:
                callback()
            except ValueError as error:
                assert fragment in str(error), str(error)
            else:
                raise AssertionError("Invalid replica state was accepted")

        reject_value(store.check_replicas, "replicas disagree")
        _equal(store.state_dict(), saved)
        exact = ParameterStoreState(store, parameter_shards=declarations)
        relaxed = ParameterStoreState(store, parameter_shards=declarations, replica_validation="off")
        if mode == "dense_policy":
            policy = exact if rank == victim else relaxed
            reject_value(lambda: policy.validate_distributed_state_dict(saved), "policies disagree")
            divergent = deepcopy(saved)
            if rank == victim:
                divergent["parameters"]["weight"]["version"] += 1
            reject_value(lambda: relaxed.validate_distributed_state_dict(divergent), "parameter versions")
        with CheckpointManager(directory, rank=rank, world_size=world_size,
                               control_group=dist.group.WORLD) as manager:
            _rejected(lambda: manager.save(step=3, states={"store": exact}, compatibility={}),
                      "replicas disagree")
            assert not (Path(directory) / "latest.json").exists()
            manager.save(step=3, states={"store": relaxed}, compatibility={})
            # Same-layout restore keeps each independent replica's saved values.
            if tensor is not None:
                tensor.add_(17)
                if mode == "dense_policy":
                    entry.weight.backing_version = entry.version - 1
            before = store.state_dict()
            _rejected(lambda: manager.load(states={"store": exact}, expected_compatibility={}),
                      "replicas disagree")
            _equal(store.state_dict(), before)
            manager.load(states={"store": relaxed}, expected_compatibility={})
            _equal(store.state_dict(), saved)
            # Resharding still requires equal source replicas before choosing
            # backing/master/task sources that may live on different ranks.
            _rejected(lambda: manager.load(states={"store": relaxed}, expected_compatibility={}, reshard=True),
                      "source replicas disagree")
            _equal(store.state_dict(), saved)

        with patch("tierweave.training.state.snapshots._tensor_fingerprint",
                   side_effect=AssertionError("off must not hash tensor payloads")):
            relaxed.validate_distributed_state_dict(saved)
        if mode == "dense_policy":
            # An invalid rank-local target must prevent even a relaxed restore
            # from writing a peer's valid arena.
            candidate = deepcopy(saved)
            candidate["parameters"]["weight"]["backing"].zero_()
            gradient = entry.gradient
            if rank == victim:
                entry.gradient = gradient.clone()
            try:
                reject_value(store.check_replicas, "snapshot capture failed")
                reject_value(lambda: relaxed.load_state_dict(candidate), "gradient")
            finally:
                entry.gradient = gradient
            _equal(store.state_dict(), saved)
        # Snapshot capture failures must reach peers before any value audit.
        entry = next(iter(store.entries.values()))
        if rank == victim:
            entry.weight.pending_version = 4
        try:
            reject_value(store.check_replicas, "snapshot capture failed")
        finally:
            entry.weight.pending_version = None
        _equal(store.state_dict(), saved)
        if mode == "dense_policy":
            # A private copy failure must reach the manager's control group
            # on all ranks. Intercept a mismatched barrier to avoid a timeout.
            with CheckpointManager(directory, rank=rank, world_size=world_size,
                                   control_group=dist.group.WORLD) as manager, ExitStack() as stack:
                barrier = stack.enter_context(patch.object(groups, "cpu_world_barrier"))
                if rank == victim:
                    stack.enter_context(patch.object(store.weights, "restore_many",
                                                     side_effect=RuntimeError("copy failed on one rank")))
                _rejected(lambda: manager.load(states={"store": relaxed}, expected_compatibility={}),
                          "copy failed on one rank")
        dist.barrier()
        if mode == "dense_policy":
            barrier.assert_not_called()
        print(f"rank={rank} mode={mode} replica policy verification passed", flush=True)
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


def _worker(rank, world_size, rendezvous, directory, mode):
    if mode.endswith("_policy"):
        return _replica_policy_worker(rank, world_size, rendezvous, directory, mode)
    import faulthandler
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
    from tierweave.training.checkpointing import CheckpointManager, MappingState, ParameterStoreState, RNGState
    from tierweave.training.checkpointing import filesystem

    torch.set_num_threads(1)
    faulthandler.dump_traceback_later(35, repeat=True)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=50))
    store, groups = None, None
    try:
        store, groups, declarations = _setup_store(rank, world_size, mode, preconfigure_cpu=mode == "dense")
        provider = ParameterStoreState(store, parameter_shards=declarations)
        application = {"cursor": 3 + rank, "marker": torch.full((3,), rank + .5),
                       "containers": ({}, [], (), None)}
        saved_application = deepcopy(application)
        # Equal field names denote distinct per-rank RNG and application values.
        # DCP's default replicated-tensor dedup must not merge these namespaces.
        torch.manual_seed(100 + rank)
        states = {"a_application": MappingState(application), "z_store": provider, "rng": RNGState()}
        manager = CheckpointManager(directory, rank=rank, world_size=world_size, control_group=dist.group.WORLD)
        compatibility = {"model": "checkpoint-fixture", "parallel": mode}
        saved = _install_epoch(store, 3)
        saved_rng = torch.get_rng_state().clone()
        manager.save(step=3, states=states, compatibility=compatibility)
        damaged_checkpoints = []
        if mode == "dense":
            for corruption in ("shape", "dtype", "keys"):
                damaged = CheckpointManager(Path(directory) / corruption, rank=rank, world_size=world_size,
                                            control_group=dist.group.WORLD)

                def malformed(snapshot):
                    record = snapshot["parameters"]["weight"]
                    if corruption == "shape":
                        record["backing"] = torch.zeros(999)
                    elif corruption == "dtype":
                        record["backing"] = record["backing"].to(torch.float64)
                    else:
                        snapshot["parameters"]["unexpected"] = deepcopy(record)

                _save_changed_payload(damaged, 3, states, compatibility, 1, malformed)
                damaged_checkpoints.append((damaged, "tensor shape" if corruption != "keys" else "parameter identities"))
        elif mode == "tp":
            victim = next(task for task in store.optimizer_plan.tasks if task.host_rank == 1)
            damaged = CheckpointManager(Path(directory) / "task_shape", rank=rank, world_size=world_size,
                                        control_group=dist.group.WORLD)

            def task_shape(snapshot):
                task_state = snapshot["optimizer_tasks"][victim.id]["states"]
                task_state[next(iter(task_state))] = torch.zeros(999)

            _save_changed_payload(damaged, 3, states, compatibility, victim.host_rank, task_shape)
            damaged_checkpoints.append((damaged, "tensor shape"))
        else:
            victim = next(task for task in store.optimizer_plan.tasks if task.copy_index == 1)
            damaged = CheckpointManager(Path(directory) / "task_copy", rank=rank, world_size=world_size,
                                        control_group=dist.group.WORLD)

            def divergent(snapshot):
                next(iter(snapshot["optimizer_tasks"][victim.id]["states"].values())).add_(1)

            _save_changed_payload(damaged, 3, states, compatibility, victim.host_rank, divergent)
            damaged_checkpoints.append((damaged, "optimizer task replicas disagree"))
        _install_epoch(store, 4)
        application["cursor"] = 100 + rank
        application["marker"].fill_(100 + rank)
        torch.rand(13)
        pointers = {key: entry.backing.data_ptr() for key, entry in store.entries.items()}
        task_pointers = {task_id: {name: tensor.data_ptr() for name, tensor in state.states.items()}
                         for task_id, state in store.optimizer_unit_states.items()}
        info = manager.load(states=states, expected_compatibility=compatibility)
        assert info.step == 3 and application["cursor"] == 3 + rank
        _equal(application, saved_application)
        _equal(store.state_dict(), saved)
        torch.testing.assert_close(torch.get_rng_state(), saved_rng, rtol=0, atol=0)
        assert pointers == {key: entry.backing.data_ptr() for key, entry in store.entries.items()}
        assert task_pointers == {task_id: {name: tensor.data_ptr() for name, tensor in state.states.items()}
                                 for task_id, state in store.optimizer_unit_states.items()}
        current = _install_epoch(store, 4)
        application["cursor"] = 100 + rank
        application["marker"].fill_(100 + rank)
        current_application = deepcopy(application)
        current_rng = torch.get_rng_state().clone()

        def unchanged():
            _equal(store.state_dict(), current)
            _equal(application, current_application)
            torch.testing.assert_close(torch.get_rng_state(), current_rng, rtol=0, atol=0)

        # Persisted damage is semantically invalid even though all DCP files and
        # checksums are valid. Earlier-sorted application and RNG remain intact.
        for damaged, message in damaged_checkpoints:
            _rejected(lambda: damaged.load(states=states, expected_compatibility=compatibility), message)
            unchanged()

        if mode == "dense":
            latest = (Path(directory) / "latest.json").read_bytes()
            if rank == 0:
                linked = Path(directory) / filesystem.step_name(5)
                linked.mkdir()
                (linked / "data").symlink_to(info.path / "data", target_is_directory=True)
            _rejected(lambda: manager.save(step=5, states=states, compatibility=compatibility), "link")
            assert (Path(directory) / "latest.json").read_bytes() == latest
            original_write = FileSystemWriter.write_data

            def injected_write(writer, plan, planner):
                if rank == 1:
                    raise OSError("injected rank write failure")
                return original_write(writer, plan, planner)

            with patch.object(FileSystemWriter, "write_data", injected_write):
                _rejected(lambda: manager.save(step=4, states=states, compatibility=compatibility), "injected rank write")
            assert (Path(directory) / "latest.json").read_bytes() == latest
            assert not (Path(directory) / filesystem.step_name(4) / "manifest.json").exists()
            unchanged()
            disagreement = dict(compatibility, rank_specific=rank)
            _rejected(lambda: manager.save(step=4, states=states, compatibility=disagreement), "declarations disagree")
            _rejected(lambda: manager.load(states=states,
                expected_compatibility=compatibility if rank == 0 else disagreement), "compatibility contract")
            unchanged()
            original_read = FileSystemReader.read_data

            def injected_read(reader, plan, planner):
                if rank == 1:
                    raise OSError("injected rank read failure")
                return original_read(reader, plan, planner)

            with patch.object(FileSystemReader, "read_data", injected_read):
                _rejected(lambda: manager.load(states=states, expected_compatibility=compatibility), "injected rank read")
            unchanged()
            # An incomplete generation may be retried once every rank is healthy.
            manager.save(step=4, states=states, compatibility=compatibility)
            assert filesystem.read_json(Path(directory) / "latest.json")["step"] == 4

        if mode in {"dense", "tp"}:
            # DCP stores ordinary strided tensors. A sparse source introduced
            # after admission must still fail collectively without publication.
            sparse_manager = CheckpointManager(Path(directory) / "sparse", rank=rank, world_size=world_size,
                                               control_group=dist.group.WORLD)

            def sparse(snapshot):
                if mode == "dense":
                    record = snapshot["parameters"]["weight"]
                    record["master"] = record["master"].to_sparse()
                else:
                    task_state = snapshot["optimizer_tasks"][victim.id]["states"]
                    name = next(iter(task_state))
                    task_state[name] = task_state[name].to_sparse()

            _rejected(lambda: _save_changed_payload(sparse_manager, 4, states, compatibility, 1, sparse), "")
            assert not (Path(directory) / "sparse/latest.json").exists()
            assert not (Path(directory) / "sparse/step_00000004/manifest.json").exists()
            unchanged()
        print(f"rank={rank} mode={mode} checkpoint verification passed", flush=True)
        dist.barrier()
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class DistributedCheckpointTests(unittest.TestCase):
    def run_world(self, mode, world_size):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-checkpoint-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            checkpoint = Path(directory) / "checkpoint"
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(world_size)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_checkpoint_distributed", "worker",
                        str(rank), str(world_size), rendezvous, str(checkpoint), mode],
                        cwd=Path(__file__).resolve().parents[1], env=environment,
                        stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(world_size)]
            try:
                deadline = time.monotonic() + 100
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

    def test_two_rank_dense_dp_publication_and_global_prevalidation(self):
        self.run_world("dense", 2)

    def test_two_rank_compute_replicas_with_one_optimizer_owner(self):
        self.run_world("dense_policy", 2)

    def test_two_rank_tp_whole_and_headwise_task_restore(self):
        self.run_world("tp", 2)

    def test_four_rank_hsdp_tp_copy_validation_precedes_every_provider_write(self):
        self.run_world("hsdp", 4)

    def test_four_rank_replicated_policy_preserves_rank_states_through_dcp(self):
        self.run_world("replicated_policy", 4)

    def test_four_rank_hsdp_policy_preserves_task_replicas_and_strict_reshard_audit(self):
        self.run_world("hsdp_policy", 4)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        unittest.main()
