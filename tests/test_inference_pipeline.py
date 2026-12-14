"""Real forward-only PP cached execution and serving on local Gloo ranks."""
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch


def _models(rank, size):
    import torch
    from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath
    from tierweave.core.pipeline_layout import PipelineLayout
    from tierweave.modeling.gpt import GPTConfig, build_gpt, build_pipeline_gpt

    config = GPTConfig(vocab_size=19, max_seq_len=32, hidden_size=8, num_heads=2,
                       num_layers=3, intermediate_size=12, bias=True)
    group = GroupSpec("pp", "pp", tuple(range(size)))
    topology = ParallelTopology(GroupRegistry(size, (group,)), (PipelinePath(group.ranks, group.name),))
    # Two stages deliberately have unequal local cache/parameter schemas.
    indices = ((0,), (1, 2)) if size == 2 else ((0,), (1,), (2,))
    chunks = tuple((( *(('embedding',) if stage == 0 else ()),
                      *(f'blocks.{index}' for index in layers),
                      *(('head',) if stage == size - 1 else ())),)
                   for stage, layers in enumerate(indices))
    layout = PipelineLayout(topology, chunks=chunks)
    torch.manual_seed(412)
    reference = build_gpt(config).eval()
    stage = build_gpt(config, model_factory=partial(build_pipeline_gpt, layout=layout, rank=rank)).eval()
    originals = dict(reference.named_parameters())
    values = {name: originals[name].detach().clone() for name, _ in stage.named_parameters()}
    assert set(values) < set(originals)
    assert {spec.key for spec in stage.cache_specs()} == {
        f"blocks.{index}.attention" for index in indices[rank]}
    with torch.no_grad():
        for parameter in stage.parameters():
            parameter.zero_()
    return reference, stage, values


def _engine(rank, size, *, full_weights=False, budget_headroom=None):
    import torch.distributed as dist
    from tierweave.inference import InferenceEngine, WeightSource, plan_inference
    from tierweave.inference.adapters.pipeline import gpt_pipeline_adapter

    reference, stage, values = _models(rank, size)
    adapter = gpt_pipeline_adapter(stage, process_group=dist.group.WORLD)
    source = WeightSource.from_full(dict(reference.named_parameters())) if full_weights else values
    capacity = dict(page_size=2, num_pages=64, max_batch_size=3)
    budget = (None if budget_headroom is None else
              plan_inference(adapter, **capacity).accounted_bytes + budget_headroom)
    engine = InferenceEngine(adapter, weight_values=source, memory_budget_bytes=budget, **capacity)
    assert set(engine.weights.entries) == set(values)
    assert engine.parallel.pipeline.stage == rank
    assert set(spec.key for spec in engine.cache.specs) == set(spec.key for spec in stage.cache_specs())
    return reference, engine


def _expect_rejection(action, contains):
    try:
        action()
    except RuntimeError as error:
        assert contains in str(error), str(error)
    else:
        raise AssertionError("Distributed failure was not reported")


def _execution(rank, size):
    import torch
    from tierweave.inference.contracts import GenerationRows

    reference, engine = _engine(rank, size, full_weights=True)
    history = {"agent": [], "other": []}
    with engine:
        for identity in history:
            engine.create(identity)

        def append(ids, rows, *, decode=False):
            tokens = torch.tensor(rows, dtype=torch.long)
            actual = (engine.decode if decode else engine.prefill)(ids, tokens)
            expected = []
            with torch.inference_mode():
                for identity, row in zip(ids, rows):
                    history[identity].extend(row)
                    expected.append(reference(torch.tensor([history[identity]]))[:, -len(row):])
            torch.testing.assert_close(actual, torch.cat(expected), atol=3e-6, rtol=3e-5)
            for identity in ids:
                assert engine.cached_length(identity) == len(history[identity])

        append(("agent",), [[1, 2, 3]])
        append(("other",), [[4]])
        append(("agent", "other"), [[5, 6], [7, 8]])
        append(("agent", "other"), [[9], [10]], decode=True)
        # The same prepared PP schedule also serves token generation. Only
        # the last stage produces results, and only the scheduling rank reads them.
        for phase, tokens, rows in (
            ("prefill", [[10, 8], [7, 4]], GenerationRows((), ())),
            ("prefill", [[2, 3], [4, 8]], GenerationRows((1,), (0,))),
            ("decode", [[11], [6]], GenerationRows((0, 1), ())),
        ):
            downloaded = []
            operations = engine._operations
            def copy_to_host(value, context, **kwargs):
                downloaded.append(tuple(value.shape))
                return operations.copy_to_host(value, context, **kwargs)

            with patch.object(engine, "_operations", replace(operations, copy_to_host=copy_to_host)), \
                    patch.object(engine._pipeline, "broadcast", side_effect=AssertionError("full broadcast")), \
                    patch.object(engine._pipeline, "send", wraps=engine._pipeline.send) as sends, \
                    patch.object(engine._pipeline, "receive", wraps=engine._pipeline.receive) as receives:
                ids, scores = engine.generation_step(tuple(history), torch.tensor(tokens), phase=phase, rows=rows)
            shapes = []
            if rows.greedy:
                shapes.append((len(rows.greedy),))
            if rows.sample:
                shapes.append((len(rows.sample), engine.limits.vocab_size))
            assert downloaded == (shapes if rank == 0 else [])
            if rank == size - 1:
                assert [(tuple(call.args[1].shape), call.args[2]) for call in sends.call_args_list] == [
                    (shape, 0) for shape in shapes]
            if rank == 0:
                assert [(tuple(call.args[1].shape), call.args[2]) for call in receives.call_args_list] == [
                    (shape, size - 1) for shape in shapes]
            last = []
            with torch.inference_mode():
                for (identity, previous), row in zip(history.items(), tokens):
                    previous.extend(row)
                    last.append(reference(torch.tensor([previous]))[0, -1])
                    assert engine.cached_length(identity) == len(previous)
            if rank == 0 and rows.greedy:
                torch.testing.assert_close(ids, torch.stack([last[index].argmax() for index in rows.greedy]))
            else:
                assert ids is None
            if rank == 0 and rows.sample:
                torch.testing.assert_close(scores, torch.stack([last[index] for index in rows.sample]),
                                           atol=3e-6, rtol=3e-5)
            else:
                assert scores is None
        pages = engine.cache.used_pages
        reservation_failure = (patch.object(engine.cache, "reserve", side_effect=MemoryError("full"))
                               if rank == size - 1 else nullcontext())
        with reservation_failure:
            _expect_rejection(lambda: engine.decode(("agent",), torch.tensor([[11]])), "admission")
        assert not engine._failed
        assert engine.cached_length("agent") == len(history["agent"])
        assert engine.cache.used_pages == pages
        assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())
        append(("agent",), [[11]], decode=True)
        for identity in history:
            engine.release(identity)
        assert engine.cache.used_pages == 0
    assert engine.cache.closed and engine._closed

    # An owner can fail after appending local KV. Peers must see that failure
    # before any following P2P operation, and every reservation must roll back.
    _, engine = _engine(rank, size)
    engine.create("failure")
    engine.prefill(("failure",), torch.tensor([[1, 2]]))
    previous_pages = engine.cache.used_pages
    forward = engine.adapter.forward

    def fail_after_append(*args, **kwargs):
        forward(*args, **kwargs)
        raise RuntimeError("owner failed after append")

    owner_failure = patch.object(engine.adapter, "forward", side_effect=fail_after_append) if rank == 0 else nullcontext()
    with owner_failure, patch.object(engine._pipeline, "send", wraps=engine._pipeline.send) as sends, \
            patch.object(engine._pipeline, "receive", wraps=engine._pipeline.receive) as receives:
        _expect_rejection(lambda: engine.decode(("failure",), torch.tensor([[3]])), "completion")
        sends.assert_not_called()
        receives.assert_not_called()
    assert engine._failed and engine._drain_error is None
    assert engine.cache.length("failure") == 2
    assert engine.cache.used_pages == previous_pages
    assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())
    engine.release("failure")
    engine.close()
    assert engine.cache.closed and engine._closed

    # The receiver may fail on the second result. Both compact sends must
    # still be unposted, and every stage must roll back its KV append.
    _, engine = _engine(rank, size)
    with engine:
        for identity in history:
            engine.create(identity)
        prepare = engine._pipeline.prepare
        def fail_scores(context, tensor, shape, dtype):
            if rank == 0 and shape == (1, engine.limits.vocab_size):
                raise MemoryError("compact score receive allocation")
            return prepare(context, tensor, shape, dtype)
        with patch.object(engine._pipeline, "prepare", side_effect=fail_scores), \
                patch.object(engine._pipeline, "send", wraps=engine._pipeline.send) as sends:
            _expect_rejection(lambda: engine.generation_step(tuple(history), torch.tensor([[1], [2]]),
                              phase="decode", rows=GenerationRows((0,), (1,))), "completion")
        if rank == size - 1:
            sends.assert_not_called()
        assert engine.cache.used_pages == 0
        assert all(engine.cache.length(identity) == 0 for identity in history)
        assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())


def _scoring(rank, size):
    import torch
    from tierweave.inference import ScoreSelection

    # The leader receives three pairs of FP32 values and int64 IDs; intermediate
    # stages only forward hidden states and have no budget for score selection.
    headroom = 3 * 2 * (4 + 8) if rank == 0 else (None if rank == size - 1 else 0)
    reference, engine = _engine(rank, size, budget_headroom=headroom)
    with engine:
        names = ("a", "b")
        for name in names:
            engine.create(name)
        tokens = torch.tensor([[2, 6, 4], [1, 7, 8]])
        positions = ((1, 2), (0, 0), (0, 1))
        # Every stage must agree on the exact selection before any KV append.
        _expect_rejection(lambda: engine.score(names, tokens, selection=ScoreSelection(
            positions=positions if rank == 0 else tuple(reversed(positions)), top_k=2)), "admission")
        assert all(engine.cached_length(name) == 0 for name in names)
        assert engine.cache.used_pages == 0

        with patch.object(engine._pipeline, "send", wraps=engine._pipeline.send) as sends:
            result = engine.score(names, tokens, selection=ScoreSelection(positions, top_k=2, temperature=.8))
        if rank == size - 1:
            sent = [(tuple(call.args[1].shape), call.args[1].dtype, call.args[2]) for call in sends.call_args_list]
            assert len(sent) == 2 and set(sent) == {
                ((3, 2), torch.float32, 0), ((3, 2), torch.int64, 0)}, sent
        if rank == 0:
            with torch.no_grad():
                logits = reference(tokens)
                expected = torch.stack([logits[row, col] for row, col in positions])
                values, ids = (expected / .8).log_softmax(-1).topk(2)
            torch.testing.assert_close(result.values, values, rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(result.token_ids, ids)
        else:
            assert result is None
        assert all(engine.cached_length(name) == 3 for name in names)

        # One rejected fork must leave the tree identical on every stage.
        _expect_rejection(lambda: engine.fork("a", ("left",) if rank == 0 else ("right",)), "fork")
        engine.fork("a", ("left", "right"))
        actual = engine.decode(("left", "right"), torch.tensor([[3], [7]]))
        with torch.no_grad():
            expected = reference(torch.tensor([[2, 6, 4, 3], [2, 6, 4, 7]]))[:, -1:]
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
        engine.release("left")
        engine.release("right")

        with patch.object(engine.cache, "reserve", side_effect=AssertionError("stateless reservation")):
            full = engine.score_full(tokens, selection=ScoreSelection(positions, top_k=2, temperature=.8))
        if rank == 0:
            torch.testing.assert_close(full.values, result.values, rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(full.token_ids, result.token_ids)
        else:
            assert full is None
        assert all(engine.cached_length(name) == 3 for name in names)

        with patch.object(engine._pipeline, "send", wraps=engine._pipeline.send) as sends:
            empty = engine.score(names, tokens[:, :1], selection=ScoreSelection((), top_k=2), phase="decode")
        if rank == size - 1:
            sends.assert_not_called()
        if rank == 0:
            assert empty.values.shape == empty.token_ids.shape == (0, 2)
        else:
            assert empty is None
        assert all(engine.cached_length(name) == 4 for name in names)

    # With no headroom on the actual score-producing stage, all ranks must
    # reject the call together and remain usable with the ordinary prefill.
    reference, engine = _engine(rank, size, budget_headroom=0 if rank == size - 1 else None)
    with engine:
        engine.create("c")
        tokens = torch.tensor([[2, 6]])
        _expect_rejection(lambda: engine.score(("c",), tokens, selection=ScoreSelection(((0, 1),), top_k=2)),
                          f"admission failed on ranks [{size - 1}]")
        assert engine.cached_length("c") == engine.cache.used_pages == 0
        assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())
        with torch.no_grad():
            expected = reference(tokens)
        torch.testing.assert_close(engine.prefill(("c",), tokens), expected, rtol=3e-5, atol=3e-6)


def _serving(rank, size, store):
    import torch
    from tierweave.inference import InferenceServing, SamplingParams, run_serving_worker

    reference, engine = _engine(rank, size)
    if rank:
        run_serving_worker(engine, control_store=store)
    else:
        def generate(history, added, count):
            history.extend(added)
            generated = []
            with torch.inference_mode():
                for _ in range(count):
                    token = int(reference(torch.tensor([history]))[0, -1].argmax())
                    history.append(token)
                    generated.append(token)
            return tuple(generated)

        with InferenceServing(engine, control_store=store, prefill_chunk_size=2,
                              token_budget=6, max_pending=8, own_engine=True) as service:
            session = service.create_session("agent")
            history = []
            for added, count in (([1, 2, 3], 3), ([8, 9], 2), ([], 2)):
                handle = service.submit(added, SamplingParams(max_new_tokens=count), session_id=session)
                streamed = tuple(event.token_id for event in handle.stream(timeout=10))
                expected = generate(history, added, count)
                assert streamed == expected
                assert handle.result(10).token_ids == expected
                handle.retired.result(10)
                # Retained history coexists with an independent request.
                service.generate([4], SamplingParams(max_new_tokens=1), timeout=10)
            service.release_session(session, timeout=10)
            one = service.submit([1, 4], SamplingParams(max_new_tokens=3))
            two = service.submit([5], SamplingParams(max_new_tokens=2))
            assert one.result(10).token_ids == generate([], [1, 4], 3)
            assert two.result(10).token_ids == generate([], [5], 2)
            one.retired.result(10)
            two.retired.result(10)

            entered, release = Event(), Event()
            forward = engine.adapter.forward

            def pause(*args, **kwargs):
                entered.set()
                assert release.wait(10)
                return forward(*args, **kwargs)

            with patch.object(engine.adapter, "forward", side_effect=pause):
                handle = service.submit([2, 6], SamplingParams(max_new_tokens=8))
                try:
                    assert entered.wait(10)
                    assert handle.cancel()
                    assert not handle.retired.done()
                finally:
                    release.set()
                handle.retired.result(10)
            assert engine.cache.used_pages == 0
    assert engine._closed and engine.cache.closed
    assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())


def _worker(rank, size, rendezvous, mode):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    store = dist.FileStore(rendezvous, size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=size,
                            timeout=timedelta(seconds=20))
    try:
        if mode == "execution":
            _execution(rank, size)
        elif mode == "scoring":
            _scoring(rank, size)
        else:
            _serving(rank, size, store)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class PipelineInferenceTests(unittest.TestCase):
    def launch(self, size, mode):
        with tempfile.TemporaryDirectory(prefix="tierweave-inference-pp-") as directory:
            logs, workers = [], []
            try:
                for rank in range(size):
                    log = open(Path(directory) / f"rank{rank}.log", "w+")
                    logs.append(log)
                    workers.append(subprocess.Popen(
                        [sys.executable, "-B", "-m", "tests.test_inference_pipeline", "worker",
                         str(rank), str(size), str(Path(directory) / "rendezvous"), mode],
                        cwd=Path(__file__).resolve().parents[1],
                        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                        stdout=log, stderr=subprocess.STDOUT))
                codes = [worker.wait(timeout=60) for worker in workers]
                for log in logs:
                    log.seek(0)
                self.assertEqual(codes, [0] * size, "\n".join(log.read() for log in logs))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)
                for log in logs:
                    log.close()

    def test_two_stage_unequal_local_schemas_and_failure_rollback(self):
        self.launch(2, "execution")

    def test_three_stage_chunked_prefill_decode_and_failure_rollback(self):
        self.launch(3, "execution")

    def test_three_stage_serving_sessions_concurrency_and_cancellation(self):
        self.launch(3, "serving")

    def test_score_agreement_and_compact_transfer_to_pipeline_leader(self):
        self.launch(3, "scoring")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        unittest.main()
