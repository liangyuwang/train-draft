"""Leader-driven TP serving and actual DP routing across process boundaries."""
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def _worker(rank, world_size, path, fd, borrowed=False):
    import torch
    import torch.distributed as dist
    from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime.distributed import ProcessGroups
    from tierweave.inference import InferenceEngine, InferenceServing, gpt_adapter, run_serving_worker
    from tierweave.inference.backends.connection import serve_connection
    from tests.test_inference_tp import _models

    torch.set_num_threads(1)
    store = dist.FileStore(path, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=20))
    specs = tuple(GroupSpec(f"tp{index}", "tensor", (2 * index, 2 * index + 1))
                  for index in range(world_size // 2))
    groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world_size, specs)),
                                   backend="gloo", warmup=False, timeout=timedelta(seconds=2))
    try:
        group = specs[rank // 2]
        _, model, values = _models(group, groups.handles[group.name])
        engine = InferenceEngine(gpt_adapter(model), weight_values=values, num_pages=64,
                                 page_size=2, max_batch_size=3)
        if borrowed:
            # A leader-only policy error must reject setup on every member,
            # without leaving followers blocked or poisoning a reusable engine.
            try:
                if rank % 2:
                    run_serving_worker(engine, control_store=store)
                else:
                    InferenceServing(engine, prefill_chunk_size=0, control_store=store)
            except RuntimeError as error:
                assert "serving.setup" in str(error), str(error)
            else:
                raise AssertionError("Invalid leader policy was accepted")
            # Setup succeeds, then the leader cannot start its scheduling
            # thread. Followers must still receive stop, preserving the engine.
            if rank % 2:
                run_serving_worker(engine, control_store=store)
            else:
                from unittest.mock import patch
                with patch("tierweave.inference.serving.scheduler.Thread.start",
                           side_effect=RuntimeError("worker start failed")):
                    try:
                        InferenceServing(engine, token_budget=6, control_store=store)
                    except RuntimeError as error:
                        assert "worker start failed" in str(error), str(error)
                    else:
                        raise AssertionError("Scheduling thread unexpectedly started")
            assert not engine._closed
        if rank % 2:
            run_serving_worker(engine, control_store=store)
        else:
            service = InferenceServing(engine, prefill_chunk_size=2, token_budget=6,
                                       control_store=store, max_pending=8, max_sessions=8,
                                       own_engine=not borrowed)
            serve_connection(service, Connection(fd))
        if borrowed:
            assert not engine.cache.closed and not engine._closed
            assert engine.cache.num_free_pages == 64
            engine.create("after-serving")
            logits = engine.prefill(("after-serving",), torch.tensor([[1, 2]]))
            assert tuple(logits.shape) == (1, 2, 23)
            engine.release("after-serving")
            engine.close()
        assert engine.cache.closed
        assert engine._closed
        assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())
    finally:
        groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class DistributedServingTests(unittest.TestCase):
    def _launch(self, world_size, exercise, *, borrowed=False):
        from tierweave.inference.backends.connection import ServingClient

        with tempfile.TemporaryDirectory(prefix="tierweave-tp-serving-") as directory:
            path = str(Path(directory) / "rendezvous")
            connections = [multiprocessing.Pipe(duplex=True) for _ in range(world_size // 2)]
            logs, workers, clients = [], [], []
            try:
                for rank in range(world_size):
                    sender = connections[rank // 2][1] if rank % 2 == 0 else None
                    log = open(Path(directory) / f"rank{rank}.log", "w+")
                    logs.append(log)
                    workers.append(subprocess.Popen(
                        [sys.executable, "-B", "-m", "tests.test_inference_tp_serving", "worker",
                         str(rank), str(world_size), path, str(-1 if sender is None else sender.fileno()),
                         str(int(borrowed))],
                        pass_fds=() if sender is None else (sender.fileno(),),
                        cwd=Path(__file__).resolve().parents[1],
                        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                        stdout=log, stderr=subprocess.STDOUT,
                    ))
                for receiver, sender in connections:
                    sender.close()
                    self.assertTrue(receiver.poll(30), "Replica did not finish serving setup")
                    clients.append(ServingClient(receiver))
                exercise(clients)
                for client in clients:
                    client.close()
                codes = [worker.wait(timeout=30) for worker in workers]
                for log in logs:
                    log.seek(0)
                self.assertEqual(codes, [0] * world_size, "\n".join(log.read() for log in logs))
            finally:
                for pair in connections:
                    for connection in pair:
                        connection.close()
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)
                for log in logs:
                    log.close()

    def _reference_service(self, stack):
        import torch
        from tierweave.inference import InferenceEngine, InferenceServing, gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        torch.manual_seed(213)
        model = build_gpt(GPTConfig(vocab_size=23, max_seq_len=24, hidden_size=8,
                                   num_heads=4, num_layers=2, intermediate_size=16, bias=True)).eval()
        engine = InferenceEngine(gpt_adapter(model), num_pages=64, page_size=2, max_batch_size=3)
        return stack.enter_context(InferenceServing(engine, prefill_chunk_size=2,
                                                     token_budget=6, own_engine=True))

    def test_tp_leader_streams_samples_and_resumes_after_idle_beyond_group_timeout(self):
        from tierweave.inference import SamplingParams

        def exercise(clients):
            remote = clients[0]
            with ExitStack() as stack:
                reference = self._reference_service(stack)
                params = SamplingParams(max_new_tokens=3, temperature=0.8, top_k=8, seed=17)
                session = remote.create_session("agent")
                reference.create_session(session)
                first = remote.submit([1, 2, 3], params, session_id=session)
                actual = tuple(event.token_id for event in first.stream(timeout=10))
                expected = reference.generate([1, 2, 3], params, session_id=session).token_ids
                self.assertEqual(actual, expected)
                self.assertEqual(first.result(10).token_ids, expected)
                first.retired.result(10)
                # Deliberately longer than the TP group's native timeout. No
                # model collective should be pending while waiting for a tool.
                time.sleep(3)
                continued = remote.generate([4, 5], params, session_id=session, timeout=10)
                expected = reference.generate([4, 5], params, session_id=session).token_ids
                self.assertEqual(continued.token_ids, expected)
                remote.release_session(session, timeout=10)
                # A rejected remote admission must not close the healthy service.
                invalid = remote.submit([3], params, session_id="missing")
                with self.assertRaises(KeyError):
                    invalid.result(10)
                invalid.retired.result(10)
                # The connection can carry IDs that the bounded UTF-8
                # command transport cannot encode.
                for identifier, reason in (("x" * (64 << 10), "byte capacity"), ("\ud800", "UTF-8")):
                    rejected = remote.submit([3], params, request_id=identifier)
                    with self.assertRaisesRegex(ValueError, reason):
                        rejected.result(10)
                    rejected.retired.result(10)
                self.assertTrue(remote.available)
                remote.generate([3], SamplingParams(max_new_tokens=1), timeout=10)

        self._launch(2, exercise)

    def test_dp_two_tp_replicas_route_concurrently_and_keep_session_affinity(self):
        from tierweave.inference import InferenceRouter, SamplingParams

        def exercise(clients):
            params = SamplingParams(max_new_tokens=3, seed=31)
            with InferenceRouter(clients) as router, ExitStack() as stack:
                reference = self._reference_service(stack)
                one = router.create_session("one")
                two = router.create_session("two")
                self.assertNotEqual(router._sessions[one].replica, router._sessions[two].replica)
                reference.create_session(one)
                reference.create_session(two)
                a = router.submit([1, 2, 3], params, session_id=one, request_id="a")
                b = router.submit([4], params, session_id=two, request_id="b")
                for handle, prompt, session in ((a, [1, 2, 3], one), (b, [4], two)):
                    self.assertEqual(handle.result(10).token_ids,
                                     reference.generate(prompt, params, session_id=session).token_ids)
                    handle.retired.result(10)
                owners = {session: router._sessions[session].replica for session in (one, two)}
                for session, suffix in ((one, [8, 9]), (two, [10])):
                    actual = router.generate(suffix, params, session_id=session, timeout=10)
                    expected = reference.generate(suffix, params, session_id=session)
                    self.assertEqual(actual.token_ids, expected.token_ids)
                    self.assertEqual(router._sessions[session].replica, owners[session])
                # Cancellation is routed to its original owner and ID ownership
                # is released only after the actual worker has retired the job.
                cancelled = router.submit([1], SamplingParams(max_new_tokens=20), request_id="cancel")
                cancelled.cancel()
                cancelled.retired.result(10)
                self.assertNotIn("cancel", router._requests)
                router.release_session(one, timeout=10)
                router.release_session(two, timeout=10)

        self._launch(4, exercise)

    def test_collective_setup_rejection_and_borrowed_engine_reuse_after_stop(self):
        from tierweave.inference import SamplingParams

        def exercise(clients):
            result = clients[0].generate([1, 2, 3], SamplingParams(max_new_tokens=2), timeout=10)
            self.assertEqual(len(result.token_ids), 2)

        self._launch(2, exercise, borrowed=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), bool(int(sys.argv[6])))
    else:
        unittest.main()
