"""Asynchronous DCP publication, immutable staging and isolated communication."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from datetime import timedelta
import gc
import importlib.util
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import weakref

from tierweave.training.checkpointing import CheckpointError, CheckpointManager, MappingState, RNGState
from tierweave.training.checkpointing import filesystem
from tests.checkpoint_fixtures import read_payload


def _close(manager):
    """Clean up a manager whose expected failure may remain pending."""
    try:
        manager.close()
    except CheckpointError:
        pass


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class AsyncCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-async-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.manager = CheckpointManager(self.root)
        self.addCleanup(_close, self.manager)
        self.values = {"step": 0, "tensor": torch.arange(12).reshape(3, 4)}
        self.provider = MappingState(self.values)
        self.states = {"app": self.provider}

    def save(self, step=0):
        return self.manager.save(step=step, states=self.states, compatibility={})

    def async_save(self, step=0):
        return self.manager.async_save(step=step, states=self.states, compatibility={})

    def blocked_writer(self, entered, release):
        from torch.distributed.checkpoint import FileSystemWriter

        original = FileSystemWriter.write_data

        def write(writer, plan, planner):
            entered.set()
            if not release.wait(15):
                raise TimeoutError("Test did not release checkpoint writer")
            return original(writer, plan, planner)

        return patch.object(FileSystemWriter, "write_data", write)

    def test_snapshot_is_independent_and_rng_is_captured_before_background_io(self):
        torch = self.torch
        old_cpu, old_python = torch.get_rng_state(), random.getstate()
        self.addCleanup(torch.set_rng_state, old_cpu)
        self.addCleanup(random.setstate, old_python)
        named = torch.Generator().manual_seed(207)
        rng = RNGState({"sampler": named})
        self.states["rng"] = rng
        self.save()
        previous_latest = (self.root / "latest.json").read_bytes()
        self.values["step"] = 1
        expected = deepcopy(self.values)
        expected_rng = rng.state_dict()
        entered, release = threading.Event(), threading.Event()
        caller = threading.get_ident()
        snapshots, threads, weak_tensors = [], [], []
        original = self.provider.state_dict
        original_rng = rng.state_dict

        def capture():
            threads.append(threading.get_ident())
            value = original()
            snapshots.append(value["step"])
            weak_tensors.append(weakref.ref(value["tensor"]))
            return value

        def capture_rng():
            self.assertEqual(threading.get_ident(), caller)
            return original_rng()

        with self.blocked_writer(entered, release), patch.object(self.provider, "state_dict", capture), \
             patch.object(rng, "state_dict", capture_rng):
            try:
                handle = self.async_save(1)
                self.assertTrue(entered.wait(10))
                self.assertFalse(handle.done())
                self.assertEqual((handle.step, handle.path), (1, self.root / "step_00000001"))
                self.assertGreaterEqual(handle.staging_seconds, 0)
                self.assertGreaterEqual(handle.backpressure_seconds, 0)
                self.assertGreaterEqual(handle.staging_bytes, expected["tensor"].numel() * expected["tensor"].element_size())
                self.assertEqual((self.root / "latest.json").read_bytes(), previous_latest)
                self.assertFalse((handle.path / "manifest.json").exists())
                self.values["step"] = 999
                self.values["tensor"].fill_(999)
                torch.rand(17)
                torch.rand(13, generator=named)
                random.random()
                self.assertEqual(threads, [caller])
                self.assertEqual(snapshots, [1])
            finally:
                release.set()
            self.assertEqual(handle.result(timeout=15), handle.path)
        self.assertEqual(self.manager.wait(), handle.path)
        self.manager.load(states=self.states, expected_compatibility={})
        self.assertEqual(self.values["step"], 1)
        torch.testing.assert_close(self.values["tensor"], expected["tensor"], rtol=0, atol=0)
        from tests.test_checkpoint_distributed import _equal
        _equal(rng.state_dict(), expected_rng)
        self.manager.close()
        gc.collect()
        self.assertIsNone(weak_tensors[0](), "Completed handles must not retain full CPU snapshots")

    def test_second_save_waits_before_capturing_another_snapshot(self):
        entered, release = threading.Event(), threading.Event()
        attempted = threading.Event()
        captured = []
        original = self.provider.state_dict

        def capture():
            captured.append(self.values["step"])
            return original()

        def second_save():
            attempted.set()
            return self.async_save(2)

        with self.blocked_writer(entered, release), patch.object(self.provider, "state_dict", capture), \
             ThreadPoolExecutor(max_workers=1) as caller:
            try:
                first = self.async_save(1)
                self.assertTrue(entered.wait(10))
                self.values["step"] = 2
                second_call = caller.submit(second_save)
                self.assertTrue(attempted.wait(10))
                time.sleep(.05)
                self.assertFalse(second_call.done())
                self.assertEqual(captured, [0])
            finally:
                release.set()
            second = second_call.result(timeout=15)
            first.result(timeout=15)
            second.result(timeout=15)
        self.assertEqual(captured, [0, 2])
        self.assertGreater(second.backpressure_seconds, 0)
        self.assertEqual(read_payload(first.path)["states"]["app"]["state"]["step"], 0)
        self.assertEqual(read_payload(second.path)["states"]["app"]["state"]["step"], 2)

    def test_close_joins_publication_and_rejects_subsequent_operations(self):
        entered, release, closing = threading.Event(), threading.Event(), threading.Event()

        def close():
            closing.set()
            self.manager.close()

        with self.blocked_writer(entered, release), ThreadPoolExecutor(max_workers=1) as caller:
            try:
                handle = self.async_save()
                self.assertTrue(entered.wait(10))
                completion = caller.submit(close)
                self.assertTrue(closing.wait(10))
                time.sleep(.05)
                self.assertFalse(completion.done())
                self.assertFalse((handle.path / "manifest.json").exists())
            finally:
                release.set()
            completion.result(timeout=15)
        self.assertTrue(handle.done())
        self.assertTrue((handle.path / "manifest.json").exists())
        for operation in (lambda: self.async_save(1), lambda: self.save(1),
                          lambda: self.manager.load(states=self.states, expected_compatibility={})):
            with self.assertRaises(RuntimeError):
                operation()

    def test_context_exit_propagates_background_write_failure(self):
        from torch.distributed.checkpoint import FileSystemWriter

        with patch.object(FileSystemWriter, "write_data", side_effect=OSError("async disk failure")):
            with self.assertRaisesRegex(CheckpointError, "async disk failure"):
                with CheckpointManager(self.root / "failed") as manager:
                    manager.async_save(step=0, states=self.states, compatibility={})
        self.assertFalse((self.root / "failed/latest.json").exists())

    def test_interrupted_wait_keeps_the_active_snapshot_tracked(self):
        entered, release = threading.Event(), threading.Event()
        with self.blocked_writer(entered, release):
            try:
                handle = self.async_save()
                self.assertTrue(entered.wait(10))
                with patch.object(handle._completion, "result", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.manager.wait()
                self.assertFalse(handle.done())
                self.assertIs(self.manager._pending, handle)
                self.assertFalse((handle.path / "manifest.json").exists())
                self.values["tensor"].fill_(999)
            finally:
                release.set()
            self.assertEqual(self.manager.wait(), handle.path)
        self.manager.load(states=self.states, expected_compatibility={})
        self.torch.testing.assert_close(self.values["tensor"], self.torch.arange(12).reshape(3, 4), rtol=0, atol=0)

    def test_publication_submit_failure_joins_dcp_and_returns_a_completed_handle(self):
        self.async_save().result(timeout=15)
        self.manager.wait()
        self.values["step"] = 1
        self.values["tensor"].fill_(21)
        snapshots = []
        original = self.provider.state_dict

        def capture():
            state = original()
            snapshots.append(weakref.ref(state["tensor"]))
            return state

        with patch.object(self.manager._executor, "submit", side_effect=RuntimeError("publication thread unavailable")), \
             patch.object(self.provider, "state_dict", capture):
            handle = self.async_save(1)
        self.assertTrue(handle.done())
        self.assertEqual(handle.result(timeout=15), handle.path)
        self.values["step"] = 2
        self.values["tensor"].fill_(999)
        self.manager.load(states=self.states, expected_compatibility={})
        self.assertEqual(self.values["step"], 1)
        self.torch.testing.assert_close(self.values["tensor"], self.torch.full((3, 4), 21), rtol=0, atol=0)

        # Publication errors during the blocking fallback are returned through
        # the handle as well, so only one rank cannot skip the common wait.
        previous = (self.root / "latest.json").read_bytes()
        with patch.object(self.manager._executor, "submit", side_effect=RuntimeError("publication thread unavailable")), \
             patch.object(filesystem, "file_record", side_effect=OSError("fallback checksum failure")):
            failed = self.async_save(2)
        self.assertTrue(failed.done())
        with self.assertRaisesRegex(CheckpointError, "fallback checksum failure"):
            failed.result()
        self.assertEqual((self.root / "latest.json").read_bytes(), previous)
        _close(self.manager)
        gc.collect()
        self.assertIsNone(snapshots[0]())

    def test_budget_rejects_before_allocating_provider_snapshot(self):
        manager = CheckpointManager(self.root / "budget", max_staging_bytes=1)
        self.addCleanup(_close, manager)
        with patch.object(self.provider, "state_dict", side_effect=AssertionError("allocated snapshot")):
            with self.assertRaises(CheckpointError):
                manager.async_save(step=0, states=self.states, compatibility={})
        self.assertFalse((self.root / "budget/latest.json").exists())

    def test_underreported_staging_estimate_rejects_before_writing(self):
        manager = CheckpointManager(self.root / "estimate", max_staging_bytes=1024)
        self.addCleanup(_close, manager)
        with patch.object(self.provider, "estimate_snapshot_bytes", return_value=0):
            with self.assertRaises(CheckpointError):
                manager.async_save(step=0, states=self.states, compatibility={})
        self.assertFalse((self.root / "estimate/latest.json").exists())

    def test_zero_budget_allows_scalar_state_and_rejects_invalid_caps(self):
        for invalid in (-1, True, 1.5):
            with self.subTest(value=invalid), self.assertRaises((TypeError, ValueError)):
                CheckpointManager(self.root / "invalid", max_staging_bytes=invalid)
        with CheckpointManager(self.root / "scalar", max_staging_bytes=0) as manager:
            handle = manager.async_save(step=0, states={"value": MappingState({"step": 0})}, compatibility={})
            self.assertEqual(handle.staging_bytes, 0)
        self.assertEqual(read_payload(handle.path)["states"]["value"]["state"], {"step": 0})


def _worker(rank, world_size, rendezvous, directory, mode):
    import faulthandler
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from tierweave.training.checkpointing import ParameterStoreState
    from tests.test_checkpoint_distributed import _equal, _install_epoch, _rejected, _setup_store

    torch.set_num_threads(1)
    faulthandler.dump_traceback_later(40, repeat=True)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    store = groups = manager = None
    try:
        if mode == "failures":
            states = {"app": MappingState({"rank": rank, "tensor": torch.full((3,), rank + .5)})}
            for failure_kind in ("write", "checksum", "publication"):
                manager = CheckpointManager(Path(directory) / failure_kind, rank=rank, world_size=world_size,
                                            control_group=dist.group.WORLD)
                manager.save(step=0, states=states, compatibility={})
                previous = (manager.directory / "latest.json").read_bytes()
                if failure_kind == "write":
                    original = dcp.FileSystemWriter.write_data

                    def fail(*args, **kwargs):
                        if rank == 1:
                            raise OSError("async rank write failure")
                        return original(*args, **kwargs)
                    injection = patch.object(dcp.FileSystemWriter, "write_data", fail)
                elif failure_kind == "checksum":
                    original = filesystem.file_record

                    def fail(*args, **kwargs):
                        if rank == 1:
                            raise OSError("async rank checksum failure")
                        return original(*args, **kwargs)
                    injection = patch.object(filesystem, "file_record", fail)
                else:
                    original = filesystem.write_json

                    def fail(path, payload):
                        if rank == 0 and Path(path).name == "latest.json":
                            raise OSError("async publication failure")
                        return original(path, payload)
                    injection = patch.object(filesystem, "write_json", fail)
                with injection:
                    handle = manager.async_save(step=1, states=states, compatibility={})
                    _rejected(lambda: handle.result(timeout=30), "failure")
                assert (manager.directory / "latest.json").read_bytes() == previous
                probe = torch.tensor(rank + 1.)
                dist.all_reduce(probe)
                assert probe.item() == world_size * (world_size + 1) / 2
                _close(manager)
                manager = None
        else:
            store, groups, shards = _setup_store(rank, world_size, "hsdp" if mode == "hsdp" else "dense")
            snapshot = _install_epoch(store, 3)
            generator = torch.Generator().manual_seed(100 + rank)
            torch.manual_seed(200 + rank)
            application = {"cursor": rank + 3, "tensor": torch.arange(3) + rank}
            saved_application = deepcopy(application)
            rng = RNGState({"sampler": generator})
            saved_rng = rng.state_dict()
            provider = ParameterStoreState(store, parameter_shards=shards)
            states = {"app": MappingState(application), "store": provider, "rng": rng}
            manager = CheckpointManager(directory, rank=rank, world_size=world_size, control_group=dist.group.WORLD)
            entered, release = threading.Event(), threading.Event()
            original_write, original_async = dcp.FileSystemWriter.write_data, dcp.async_save
            background_groups = []

            def inspect_async(*args, **kwargs):
                background_groups.append(kwargs.get("process_group"))
                return original_async(*args, **kwargs)

            def blocked(writer, plan, planner):
                entered.set()
                if not release.wait(30):
                    raise TimeoutError("Test did not release distributed writer")
                return original_write(writer, plan, planner)

            with patch.object(dcp, "async_save", inspect_async), patch.object(dcp.FileSystemWriter, "write_data", blocked):
                try:
                    handle = manager.async_save(step=3, states=states, compatibility={"mode": mode})
                    assert entered.wait(20)
                    assert not handle.done() and not (handle.path / "manifest.json").exists()
                    assert len(background_groups) == 1 and background_groups[0] is not None
                    assert background_groups[0] is not dist.group.WORLD
                    assert dist.get_world_size(background_groups[0]) == world_size
                    # Real training-world collectives and store mutations run
                    # while DCP's separate communicator remains blocked in I/O.
                    probe = torch.tensor(rank + 1.)
                    dist.all_reduce(probe)
                    assert probe.item() == world_size * (world_size + 1) / 2
                    _install_epoch(store, 4)
                    application["cursor"] = 999
                    application["tensor"].fill_(999)
                    torch.rand(17)
                    torch.rand(13, generator=generator)
                finally:
                    release.set()
                assert handle.result(timeout=30) == handle.path
            manager.load(states=states, expected_compatibility={"mode": mode})
            _equal(store.state_dict(), snapshot)
            _equal(application, saved_application)
            _equal(rng.state_dict(), saved_rng)
            if mode == "dense":
                fallback_snapshot = _install_epoch(store, 4)
                application["cursor"] = 4 + rank
                fallback_application = deepcopy(application)
                fallback_rng = rng.state_dict()
                captured = []
                original_capture = provider.state_dict

                def capture():
                    value = original_capture()
                    captured.append(weakref.ref(next(iter(value["parameters"].values()))["backing"]))
                    return value

                injection = (patch.object(manager._executor, "submit", side_effect=RuntimeError("rank1 publication thread unavailable"))
                             if rank == 1 else nullcontext())
                with injection, patch.object(provider, "state_dict", capture):
                    fallback = manager.async_save(step=4, states=states, compatibility={"mode": mode})
                if rank == 1:
                    assert fallback.done()
                # Rank 1 joins and publishes synchronously after DCP started;
                # rank 0 may already be back in its ordinary training loop.
                probe = torch.tensor(rank + 1.)
                dist.all_reduce(probe)
                assert probe.item() == world_size * (world_size + 1) / 2
                _install_epoch(store, 5)
                application["cursor"] = 999
                torch.rand(13)
                fallback.result(timeout=30)
                manager.load(states=states, expected_compatibility={"mode": mode})
                _equal(store.state_dict(), fallback_snapshot)
                _equal(application, fallback_application)
                _equal(rng.state_dict(), fallback_rng)
            manager.close()
            manager = None
            if mode == "dense":
                gc.collect()
                assert captured[0]() is None, "Fallback completion retained a CPU snapshot"
        dist.barrier()
        print(f"rank={rank} mode={mode} async checkpoint verification passed", flush=True)
    finally:
        if manager is not None:
            _close(manager)
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class DistributedAsyncCheckpointTests(unittest.TestCase):
    def run_world(self, mode, world_size):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-async-world-") as directory, ExitStack() as stack:
            root = Path(directory)
            paths = [root / f"rank{rank}.log" for rank in range(world_size)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_checkpoint_async", "worker",
                        str(rank), str(world_size), (root / "rendezvous").as_uri(), str(root / "checkpoints"), mode],
                        cwd=Path(__file__).resolve().parents[1], env=environment,
                        stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(world_size)]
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

    def test_two_rank_save_overlaps_training_collectives_and_restores_frozen_state(self):
        self.run_world("dense", 2)

    def test_four_rank_hsdp_task_state_remains_consistent_while_training_advances(self):
        self.run_world("hsdp", 4)

    def test_two_rank_background_write_checksum_and_publication_failures_propagate(self):
        self.run_world("failures", 2)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        unittest.main()
