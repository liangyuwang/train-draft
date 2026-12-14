"""Colocated actors agree on a failed snapshot before retrying its version."""
from contextlib import contextmanager
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref


def _retry_snapshots(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from examples import weight_handoff
    from tierweave.orchestration.weight_handoff import Source, Target
    from tierweave.resharding import Layout, Shard, Slot, TensorLayout
    from tierweave.runtime.weights import WeightSpec, WeightStore

    def tensor(owner, participant):
        name, shape = f"weight-{owner}", (owner + 2,)
        return TensorLayout(("weight", name), shape, "float32", (Shard.full(shape, (Slot(participant, name),)),))

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=20))
    try:
        specs = {f"weight-{i}": WeightSpec(f"weight-{i}", dtype="float32") for i in range(2)}
        source = WeightStore("cpu", rank)
        key = f"weight-{rank}"
        source.register(specs[key], torch.arange(rank + 2, dtype=torch.float32) + rank)
        snapshots = weight_handoff.Snapshot(Source(source, Layout((tensor(rank, rank),))), dist.group.WORLD)
        target = Target(Layout(tuple(tensor(i, rank) for i in range(2))), specs, "cpu")
        candidates, buffers = [], []

        class Candidate(WeightStore):
            def __init__(self, *args):
                super().__init__(*args)
                candidates.append(weakref.ref(self))

            def allocate_received(self, spec, shape, version):
                value = super().allocate_received(spec, shape, version)
                buffers.append(weakref.ref(value))
                if rank == 1 and spec.key == key:
                    if fault == "allocate":
                        raise MemoryError("injected allocation failure")
                    if fault == "copy":
                        return value[:0]
                return value

            def finish_received(self):
                super().finish_received()
                if rank == 1 and fault == "finish":
                    raise RuntimeError("injected finalization failure")

        class Unstageable:
            def detach(self):
                raise MemoryError("injected staging failure")

        export = source.export_weights

        @contextmanager
        def export_weights(keys, version):
            with export(keys, version) as weights:
                if rank == 1 and fault == "export":
                    raise RuntimeError("injected export failure")
                yield {key: Unstageable()} if rank == 1 and fault == "stage" else weights

        check = unittest.TestCase()

        def rejected():
            try:
                snapshots.publish(version, target)
            except RuntimeError as error:
                return error  # Keep the full traceback alive during the retry.
            raise AssertionError("Faulty generation was published")

        failures = (("allocate", "storage admission"), ("export", "storage admission"),
                    ("stage", "shard staging"), ("copy", "shard copy"), ("finish", "publication"))
        with (patch.object(weight_handoff, "WeightStore", Candidate), patch.object(source, "export_weights", export_weights),
              patch.object(weight_handoff, "plan_reshard", wraps=weight_handoff.plan_reshard) as planner):
            for version, (fault, phase) in enumerate(failures):
                source.restore(key, torch.arange(rank + 2).float() + rank + version, version)
                failure = rejected()
                check.assertRegex(str(failure), f"{phase} failed: rank 1")
                check.assertEqual(source.entries[key].active_leases, 0)
                check.assertIsNone(candidates[-1]())
                check.assertTrue(all(ref() is None for ref in buffers))
                buffers.clear()

                fault = None
                result = snapshots.publish(version, target)
                with result.store.export_weights(specs, version) as values:
                    for i in range(2):
                        torch.testing.assert_close(values[f"weight-{i}"], torch.arange(i + 2).float() + i + version)
                del result, failure
                buffers.clear()
            check.assertEqual(planner.call_count, 1)
            check.assertEqual(snapshots.copy(version, Layout(()), None), {})
            check.assertEqual(planner.call_count, 2)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class ColocatedSnapshotTests(unittest.TestCase):
    def test_single_rank_failures_release_private_generation_and_allow_retry(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            mp.spawn(_retry_snapshots, args=((Path(directory) / "group").as_uri(),), nprocs=2)
