"""Public reshard restore admission, budgets and same-world repacking."""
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

from tierweave.core import GroupSpec, ParameterPack, ParameterShard
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
from tierweave.training.checkpointing import CheckpointError, CheckpointManager, MappingState, ParameterStoreState, RNGState
from tierweave.training.checkpointing import dcp_backend
from tierweave.training.planning import plan_bucket_layout
from tierweave.training.state.layout import ParameterLayoutSpec
from tests.test_checkpoint_distributed import _equal


def _single_parameter_provider(rank, owner, key):
    import torch

    store = ParameterStore("cpu", rank=rank, max_pinned_bytes=1 << 20)
    store.register(ParameterSpec(key, owner_rank=owner, dtype="float32", optimizer=OptimizerConfig(kind="adamw")),
                   torch.arange(6, dtype=torch.float32).reshape(2, 3))
    return ParameterStoreState(store, parameter_shards={key: ParameterShard("model.weight", (2, 3))})


def _policy_worker(rank, rendezvous, directory):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    provider = _single_parameter_provider(rank, 1, "distributed")
    app = {"rank_value": -1}
    states = {"store": provider, "app": MappingState(app), "rng": RNGState(include_python=False)}
    try:
        with CheckpointManager(Path(directory) / "single", rank=rank, world_size=2,
                               control_group=dist.group.WORLD) as source:
            before = provider.state_dict()
            # Keep/apply is collective even though the selected source rank may vary.
            with patch.object(provider, "load_state_dict") as apply:
                try:
                    source.load(states=states, expected_compatibility={}, reshard=True,
                                state_sources={"app": None if rank == 0 else 0, "rng": None})
                except CheckpointError:
                    pass
                else:
                    raise AssertionError("Rank-dependent keep/apply policy was accepted")
                apply.assert_not_called()
            _equal(provider.state_dict(), before)
            assert app == {"rank_value": -1}
            source.load(states=states, expected_compatibility={}, reshard=True,
                        state_sources={"app": 0, "rng": None})
            assert app == {"rank_value": 17}
            entry = provider.store.entries["distributed"]
            torch.testing.assert_close(entry.backing, torch.arange(6, dtype=torch.float32).reshape(2, 3) + 7)
            assert entry.version == 3 and entry.optimizer_step == 2
            assert (entry.master is not None) == (rank == 1)
        with CheckpointManager(Path(directory) / "distributed", rank=rank, world_size=2,
                               control_group=dist.group.WORLD) as target:
            app["rank_value"] = 10 + rank
            target.save(step=3, states=states, compatibility={})
            app["rank_value"] = -1
            target.load(states=states, expected_compatibility={}, reshard=True,
                        state_sources={"app": 1 - rank, "rng": None})
            assert app == {"rank_value": 11 - rank}
    finally:
        provider.store.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class ReshardManagerTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-reshard-manager-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manager = CheckpointManager(self.root)
        self.addCleanup(self.manager.close)
        self.source = self.make_provider("old", packed=False)
        source = self.source.state_dict()
        for saved in source["parameters"].values():
            saved["version"], saved["optimizer_step"] = 3, 2
            saved["backing"].add_(3)
            saved["master"].copy_(saved["backing"])
            for index, value in enumerate(saved["optimizer_state"].values()):
                value.fill_(.5 + index)
        self.source.load_state_dict(source)
        self.source_progress = {"step": 3}
        self.source_states = {"a_store": self.source, "y_progress": MappingState(self.source_progress),
                              "z_rng": RNGState(include_python=False)}
        self.target = self.make_provider("new", packed=True)
        self.progress = {"step": -1}
        self.target_states = {"a_store": self.target, "y_progress": MappingState(self.progress),
                              "z_rng": RNGState(include_python=False)}
        self.before = self.target.state_dict()
        self.rng = torch.get_rng_state().clone()

    def make_provider(self, prefix, *, packed):
        torch = self.torch
        group = GroupSpec("dp", "replica", (0,))
        values = {f"{prefix}.{name}": torch.arange(6, dtype=torch.float32).reshape(2, 3) + index
                  for index, name in enumerate(("first", "second"))}
        settings = OptimizerConfig(kind="adamw", lr=.01)
        parameters = [ParameterLayoutSpec(key, (2, 3), 0, group.name, dtype="float32",
                       state_names=("first_moment", "second_moment")) for key in values]
        packs = (ParameterPack.from_shapes("pair", tuple((key, (2, 3)) for key in values),
                                          (2, 2, 3), permutation=(1, 2, 0)),) if packed else ()
        layout = plan_bucket_layout(parameters, (group,), rank_stages={0: 0},
                                     bucket_target_bytes=4096 if packed else 1, parameter_layouts=packs)
        specs = {key: ParameterSpec(key, dtype="float32", optimizer=settings) for key in values}
        store = ParameterStore.from_plan(layout, specs, values, device="cpu", rank=0)
        self.addCleanup(store.close)
        return ParameterStoreState(store, parameter_shards={
            key: ParameterShard(f"model.{key.split('.')[-1]}", (2, 3)) for key in values})

    def save(self, transform=None):
        original = dcp_backend.save

        def changed(directory, payload, **kwargs):
            payload = deepcopy(payload)
            transform(payload)
            return original(directory, payload, **kwargs)

        with (patch.object(dcp_backend, "save", changed) if transform is not None else
              patch.object(dcp_backend, "save", wraps=original)):
            return self.manager.save(step=3, states=self.source_states, compatibility={"model": "fixture"})

    def load(self, **kwargs):
        return self.manager.load(states=self.target_states, expected_compatibility={"model": "fixture"}, **kwargs)

    def unchanged(self):
        _equal(self.target.state_dict(), self.before)
        self.assertEqual(self.progress, {"step": -1})
        self.torch.testing.assert_close(self.torch.get_rng_state(), self.rng, rtol=0, atol=0)

    def assert_restored(self):
        for name in ("first", "second"):
            expected = self.source.store.entries[f"old.{name}"]
            actual = self.target.store.entries[f"new.{name}"]
            for field in ("backing", "master"):
                self.torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
            _equal(dict(actual.optimizer_state), dict(expected.optimizer_state))
            self.assertEqual((actual.version, actual.optimizer_step), (3, 2))

    def test_opt_in_same_world_repacking_renames_keys_without_reallocating_live_storage(self):
        self.save()
        pointers = {key: entry.backing.data_ptr() for key, entry in self.target.store.entries.items()}
        with self.assertRaises(CheckpointError):
            self.load()
        self.unchanged()
        info = self.load(reshard=True, state_sources={"z_rng": None})
        self.assertEqual(info.step, 3)
        self.assertEqual(self.progress, {"step": 3})
        self.assert_restored()
        self.assertEqual(pointers, {key: entry.backing.data_ptr() for key, entry in self.target.store.entries.items()})
        entries = list(self.target.store.entries.values())
        self.assertEqual(entries[0].backing.untyped_storage().data_ptr(), entries[1].backing.untyped_storage().data_ptr())
        self.torch.testing.assert_close(self.torch.get_rng_state(), self.rng, rtol=0, atol=0)

    def test_invalid_public_options_fail_before_tensor_reads_or_provider_apply(self):
        self.save()
        choices = (
            {"reshard": "yes"},
            {"state_sources": {}},
            {"reshard": True, "state_sources": []},
            {"reshard": True, "state_sources": {"missing": 0}},
            {"reshard": True, "state_sources": {"a_store": None}},
            *({"reshard": True, "state_sources": {"y_progress": source}} for source in (-1, 1, True)),
        )
        for options in choices:
            with self.subTest(options=options), patch.object(dcp_backend, "prepare_reads") as read, \
                 patch.object(self.target, "load_state_dict") as apply:
                with self.assertRaises(CheckpointError):
                    self.load(**options)
                read.assert_not_called()
                apply.assert_not_called()
            self.unchanged()

    def test_target_staging_budget_is_checked_before_allocating_tensor_reads(self):
        self.save()
        size = self.target.estimate_snapshot_bytes()
        with CheckpointManager(self.root, max_staging_bytes=size - 1) as small:
            with patch.object(dcp_backend, "prepare_reads") as read, self.assertRaisesRegex(CheckpointError, "budget"):
                small.load(states=self.target_states, expected_compatibility={"model": "fixture"},
                           reshard=True, state_sources={"z_rng": None})
            read.assert_not_called()
        self.unchanged()
        with CheckpointManager(self.root, max_staging_bytes=size) as exact:
            exact.load(states=self.target_states, expected_compatibility={"model": "fixture"},
                       reshard=True, state_sources={"z_rng": None, "y_progress": None})
        self.assert_restored()
        self.assertEqual(self.progress, {"step": -1})

    def test_one_rank_uneven_shards_use_rectangular_reads_and_preserve_adamw_fields(self):
        torch = self.torch
        shape = (3, 4)
        value = torch.arange(12, dtype=torch.float32).reshape(shape)
        providers = []
        for axis, cuts in ((0, (0, 1, 3)), (1, (0, 1, 4))):
            store = ParameterStore("cpu")
            self.addCleanup(store.close)
            shards = {}
            for i, (start, stop) in enumerate(zip(cuts, cuts[1:])):
                key = f"local.{i}"
                shard = ParameterShard("model.matrix", shape, axis, ((start, stop),))
                store.register(ParameterSpec(key, dtype="float32", optimizer=OptimizerConfig(kind="adamw")),
                               torch.zeros(shard.local_shape))
                shards[key] = shard
            providers.append(ParameterStoreState(store, parameter_shards=shards))
        source, target = providers
        state = source.state_dict()
        for key, saved in state["parameters"].items():
            start, stop = source.parameter_shards[key].ranges[0]
            piece = value[start:stop]
            saved["version"], saved["optimizer_step"] = 4, 2
            for buf, delta in ((saved["backing"], 0), (saved["master"], .5),
                               (saved["optimizer_state"]["first_moment"], 1),
                               (saved["optimizer_state"]["second_moment"], 2)):
                buf.copy_(piece + delta)
        source.load_state_dict(state)
        self.manager.save(step=4, states={"store": source}, compatibility={})
        with patch.object(dcp_backend, "prepare_reads", wraps=dcp_backend.prepare_reads) as prepare:
            self.manager.load(states={"store": target}, expected_compatibility={}, reshard=True)
        reads = [read for call in prepare.call_args_list for read in call.args[1].values()]
        self.assertTrue(reads and all(read.lengths != read.reference.shape for read in reads))
        for key, saved in target.state_dict()["parameters"].items():
            start, stop = target.parameter_shards[key].ranges[0]
            piece = value[:, start:stop]
            self.assertEqual((saved["version"], saved["optimizer_step"]), (4, 2))
            for buf, delta in ((saved["backing"], 0), (saved["master"], .5),
                               (saved["optimizer_state"]["first_moment"], 1),
                               (saved["optimizer_state"]["second_moment"], 2)):
                torch.testing.assert_close(buf, piece + delta, rtol=0, atol=0)

    def test_late_application_validation_failure_keeps_every_live_provider_unchanged(self):
        self.save()

        def reject_progress(state):
            raise ValueError("target application rejected saved progress")

        self.target_states["y_progress"] = MappingState(self.progress, validator=reject_progress)
        with patch.object(self.target, "load_state_dict") as apply, \
             self.assertRaisesRegex(CheckpointError, "application rejected"):
            self.load(reshard=True, state_sources={"z_rng": None})
        apply.assert_not_called()
        self.unchanged()

    def test_saved_optimizer_plan_metadata_cannot_disagree_with_its_logical_descriptor(self):
        def damage(payload):
            parameter = payload["states"]["a_store"]["state"]["parameters"]["old.first"]
            parameter["optimizer_plan_signature"] = ("incompatible.optimizer.v1",)

        self.save(damage)
        with self.assertRaises(CheckpointError):
            self.load(reshard=True, state_sources={"z_rng": None})
        self.unchanged()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required for Gloo object planning")
    def test_one_to_two_to_one_owners_and_explicit_per_rank_application_sources(self):
        source = _single_parameter_provider(0, 0, "single")
        self.addCleanup(source.store.close)
        saved = source.state_dict()
        value = saved["parameters"]["single"]
        value["version"], value["optimizer_step"] = 3, 2
        value["backing"].add_(7)
        value["master"].copy_(value["backing"])
        for index, tensor in enumerate(value["optimizer_state"].values()):
            tensor.fill_(.25 + index)
        source.load_state_dict(saved)
        with CheckpointManager(self.root / "single") as manager:
            manager.save(step=3, states={"store": source, "app": MappingState({"rank_value": 17}),
                                        "rng": RNGState(include_python=False)}, compatibility={})
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with ExitStack() as stack:
            rendezvous = (self.root / "rendezvous").as_uri()
            paths = [self.root / f"rank{rank}.log" for rank in range(2)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_checkpoint_reshard_manager",
                "worker", str(rank), rendezvous, str(self.root)], cwd=Path(__file__).resolve().parents[1],
                env=environment, stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(2)]
            try:
                deadline = time.monotonic() + 60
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
        target = _single_parameter_provider(0, 0, "final")
        self.addCleanup(target.store.close)
        app = {"rank_value": -1}
        with CheckpointManager(self.root / "distributed") as manager:
            info = manager.load(states={"store": target, "app": MappingState(app), "rng": RNGState(include_python=False)},
                                expected_compatibility={}, reshard=True, state_sources={"app": 1, "rng": None})
        self.assertEqual(info.step, 3)
        self.assertEqual(app, {"rank_value": 11})
        for field in ("backing", "master", "optimizer_state", "version", "optimizer_step"):
            _equal(target.state_dict()["parameters"]["final"][field], saved["parameters"]["single"][field])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _policy_worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
