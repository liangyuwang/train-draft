"""Real TP cached execution and collective admission on two local ranks.

CPU/Gloo checks cover correctness and ownership, not GPU performance. The same
equivalence workload is available as an opt-in two-device NCCL smoke test.
"""
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def _models(group, process_group, *, official=False, gated=False):
    import torch
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
    from tierweave.modeling.gpt.components.attention.softmax import (
        build_tensor_parallel_attention, build_torch_tensor_parallel_attention,
    )
    from tierweave.modeling.gpt.components.ffn.dense import (
        tensor_parallel_gelu_mlp, tensor_parallel_swiglu_mlp,
    )

    config = GPTConfig(vocab_size=23, max_seq_len=24, hidden_size=8, num_heads=4,
                       num_layers=2, intermediate_size=16, bias=True)
    torch.manual_seed(213)
    reference = build_gpt(config, GPTComponents(mlp="swiglu" if gated else "gelu")).eval()
    attention = build_torch_tensor_parallel_attention if official else build_tensor_parallel_attention
    mlp = tensor_parallel_swiglu_mlp if gated else tensor_parallel_gelu_mlp
    model = build_gpt(config, GPTComponents(
        attention=partial(attention, group=group, process_group=process_group, sequence_parallel=False),
        mlp=partial(mlp, group=group, process_group=process_group),
    )).eval()
    declarations = collect_parameter_sharding(model)
    source = dict(reference.named_parameters())
    values = {}
    for name, parameter in model.named_parameters():
        value = source[name].detach()
        declaration = declarations.get(name)
        if declaration is not None and declaration[1].axis is not None:
            shard = declaration[1]
            value = torch.cat([value.narrow(shard.axis, start, stop - start)
                               for start, stop in shard.ranges], dim=shard.axis)
        assert tuple(value.shape) == tuple(parameter.shape)
        values[name] = value.clone()
    # Deliberately different template values prove engine loading uses explicit
    # local checkpoint tensors, including replicated parameters and biases.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return reference, model, values


def _reference(model, history, count):
    import torch

    with torch.inference_mode():
        return model(torch.tensor([history], dtype=torch.long))[:, -count:]


def _expect_rejected(call):
    try:
        call()
    except (ValueError, TypeError, RuntimeError, MemoryError, KeyError):
        return
    raise AssertionError("A mismatched or failed collective call was accepted")


def _equivalence(group, process_group, device):
    import torch
    import torch.distributed as dist
    from tierweave.inference import GenerationRows, InferenceEngine, InferenceServing, ScoreSelection, WeightSource
    from tierweave.inference.adapters.gpt import gpt_adapter

    for official, gated in ((False, False), (True, False), (False, True)):
        reference, model, values = _models(group, process_group, official=official, gated=gated)
        adapter = gpt_adapter(model)
        assert adapter.parallel is not None and adapter.parallel.group == group
        assert all(spec.num_heads == reference.config.num_heads // group.size for spec in adapter.cache_specs)
        assert sum(value.numel() for value in model.parameters()) < sum(
            value.numel() for value in reference.parameters())
        # Load full canonical weights for the native gated model: the normal API
        # uses declared rank-local QKV intervals and both matrix partition axes.
        if gated:
            values = WeightSource.from_full(dict(reference.named_parameters()))
        with InferenceEngine(adapter, device=device, weight_values=values,
                             num_pages=24, page_size=2, max_batch_size=3) as engine:
            _expect_rejected(lambda: InferenceServing(engine))
            history = {"agent": [], "other": []}
            for identity in history:
                engine.create(identity)

            def append(ids, rows, *, decode=False):
                tokens = torch.tensor(rows, dtype=torch.long)
                actual = (engine.decode if decode else engine.prefill)(ids, tokens)
                expected = []
                for identity, row in zip(ids, rows):
                    history[identity].extend(row)
                    expected.append(_reference(reference, history[identity], len(row)))
                torch.testing.assert_close(actual, torch.cat(expected), rtol=3e-5, atol=3e-6)
                assert not actual.requires_grad and actual.device.type == "cpu"
                for identity in ids:
                    assert engine.cached_length(identity) == len(history[identity])
                assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())

            # First query crosses a page boundary, followed by another prefill
            # chunk and decode. The other sequence starts with a shorter prefix.
            append(("agent",), [[1, 4, 2]])
            append(("agent",), [[6, 3]])
            append(("agent",), [[7]], decode=True)
            append(("other",), [[8]])
            append(("agent", "other"), [[9], [10]], decode=True)
            # Tool-result append after decode reuses both histories, with
            # different absolute positions in the same prefill invocation.
            append(("agent", "other"), [[11, 12], [13, 14]])

            with ExitStack() as stack:
                for name in ("named_modules", "named_parameters"):
                    stack.enter_context(patch.object(model, name, side_effect=AssertionError("Warm model discovery")))
                stack.enter_context(patch.object(dist, "get_process_group_ranks",
                                                 side_effect=AssertionError("Warm group discovery")))
                stack.enter_context(patch.object(dist, "all_gather_object",
                                                 side_effect=AssertionError("Warm object collective")))
                append(("agent", "other"), [[15], [16]], decode=True)

            if not official and not gated:
                outputs = engine.generation_step(("agent", "other"), torch.tensor([[5], [2]]),
                    phase="decode", rows=GenerationRows((1,), (0,)))
                if engine.parallel.rank == 0:
                    ids, scores = outputs
                    assert ids.tolist() == [_reference(reference, history["other"] + [2], 1).argmax().item()]
                    torch.testing.assert_close(scores, _reference(reference, history["agent"] + [5], 1)[:, -1],
                                               rtol=3e-5, atol=3e-6)
                else:
                    assert outputs == (None, None)
                scored = engine.score(("agent", "other"), torch.tensor([[7, 1], [9, 3]]),
                                      selection=ScoreSelection(((1, 0), (0, 1)), token_ids=(3, 4)))
                if engine.parallel.rank == 0:
                    other = _reference(reference, history["other"] + [2, 9, 3], 2)
                    agent = _reference(reference, history["agent"] + [5, 7, 1], 2)
                    expected = torch.stack((other.log_softmax(-1)[0, 0, 3], agent.log_softmax(-1)[0, 1, 4]))
                    torch.testing.assert_close(scored.values, expected, atol=3e-6, rtol=3e-5)
                    assert scored.token_ids is None
                else:
                    assert scored is None

            engine.release("other")
            engine.create("recycled")
            history["recycled"] = []
            append(("recycled",), [[17, 18, 19]])
            engine.release("recycled")
            engine.release("agent")
            assert engine.cache.used_pages == 0
        # Functional injection never overwrites the construction template.
        assert all(torch.count_nonzero(value).item() == 0 for value in model.parameters())
        assert dist.get_rank(process_group) >= 0, "Engine retired its caller-owned group"


def _admission(group, process_group, rank):
    import torch
    from tierweave.inference import GenerationRows, InferenceEngine, WeightSource
    from tierweave.inference.adapters.gpt import gpt_adapter

    reference, model, values = _models(group, process_group)
    invalid = dict(values)
    if rank == 0:
        name = next(iter(invalid))
        invalid[name] = invalid[name].reshape(-1)[:1]
    _expect_rejected(lambda: InferenceEngine(gpt_adapter(model), weight_values=invalid))
    full = WeightSource.from_full(dict(reference.named_parameters()))
    def read(slot, offset, extent):
        if rank == 0:
            raise OSError("unavailable checkpoint shard")
        return full.read(slot, offset, extent)
    _expect_rejected(lambda: InferenceEngine(gpt_adapter(model), weight_values=WeightSource(full.layout, read)))
    _expect_rejected(lambda: InferenceEngine(gpt_adapter(model), weight_values=values,
                                             max_batch_size=0 if rank == 0 else 3))
    # Equal model dimensions do not make different physical precision recipes
    # compatible with one declared collective computation.
    mismatched = gpt_adapter(model, dtype=torch.float32 if rank == 0 else torch.bfloat16)
    _expect_rejected(lambda: InferenceEngine(mismatched, weight_values=values))
    adapter = gpt_adapter(model)
    with InferenceEngine(adapter, weight_values=values, num_pages=16, page_size=2) as engine:
        _expect_rejected(lambda: engine.create("left" if rank == 0 else "right"))
        for identity in ("left", "right"):
            try:
                engine.cache.length(identity)
            except KeyError:
                pass
            else:
                raise AssertionError("Rejected collective create changed sequence ownership")
        for identity in ("one", "two"):
            engine.create(identity)
        tokens = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(engine.prefill(("one",), tokens), _reference(reference, [1, 2, 3], 3),
                                   rtol=3e-5, atol=3e-6)
        before_pages = engine.cache.used_pages
        _expect_rejected(lambda: engine.fork("one", ("branch",) if rank == 0 else ("other-branch",)))
        # A failed all-rank fork leaves the proposed child available for a retry.
        engine.fork("one", ("branch",))
        assert engine.cached_length("branch") == 3 and engine.cache.used_pages == before_pages
        branch = engine.decode(("branch",), torch.tensor([[7]]))
        torch.testing.assert_close(branch, _reference(reference, [1, 2, 3, 7], 1), rtol=3e-5, atol=3e-6)
        engine.release("branch")

        def unchanged():
            assert engine.cache.length("one") == 3
            assert engine.cache.length("two") == 0
            assert engine.cache.used_pages == before_pages
            assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())

        _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[4 + rank]])))
        unchanged()
        _expect_rejected(lambda: engine.generation_step(("one",), torch.tensor([[4]]),
                         phase="decode", rows=GenerationRows((0,)) if rank == 0 else GenerationRows()))
        unchanged()
        operation = engine.prefill if rank == 0 else engine.decode
        _expect_rejected(lambda: operation(("one",), torch.tensor([[4]])))
        unchanged()
        _expect_rejected(lambda: engine.prefill(("one",), torch.tensor([[4]] if rank == 0 else [[4, 5]])))
        unchanged()
        _expect_rejected(lambda: engine.decode(("one" if rank == 0 else "two",), torch.tensor([[4]])))
        unchanged()
        _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[4]],
                         dtype=torch.float32 if rank == 0 else torch.long)))
        unchanged()
        _expect_rejected(lambda: engine.release("one" if rank == 0 else "two"))
        unchanged()
        _expect_rejected(lambda: engine.close() if rank == 0 else
                         engine.decode(("one",), torch.tensor([[4]])))
        unchanged()

        # A prior divergent committed length must be detected before writes.
        # Corrupt only metadata to exercise the guard, then restore it explicitly.
        if rank == 0:
            engine.cache._sequences["one"].length = 2
        try:
            _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[4]])))
        finally:
            if rank == 0:
                engine.cache._sequences["one"].length = 3
        unchanged()

        attention = model.blocks[0].attention
        for attribute, replacement in (
            ("parallel_token_layout", "sequence_sharded"),
            ("parallel_cache_global_heads", 2 * model.config.num_heads),
            ("parallel_cache_head_range", (0, model.config.num_heads)),
        ):
            original = getattr(attention, attribute)
            if rank == 0:
                setattr(attention, attribute, replacement)
            try:
                _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[4]])))
            finally:
                if rank == 0:
                    setattr(attention, attribute, original)
            unchanged()

        for owner, attribute, error in (
            (adapter, "check", ValueError("Rank-local model admission failed")),
            (engine.cache, "reserve", MemoryError("Rank-local KV admission failed")),
            (engine.weights, "acquire_weights", RuntimeError("Rank-local weight admission failed")),
        ):
            with ExitStack() as stack:
                if rank == 0:
                    stack.enter_context(patch.object(owner, attribute, side_effect=error))
                _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[4]])))
            unchanged()

        # No model collective was started by any of the failures above. The
        # same engine and committed prefix therefore remain usable.
        result = engine.decode(("one",), torch.tensor([[4]]))
        torch.testing.assert_close(result, _reference(reference, [1, 2, 3, 4], 1), rtol=3e-5, atol=3e-6)
        engine.release("one")
        engine.release("two")


def _worker(rank, rendezvous, mode):
    import torch
    import torch.distributed as dist
    from tierweave.core.communication import GroupSpec

    torch.set_num_threads(1)
    backend = "nccl" if mode == "cuda" else "gloo"
    device = f"cuda:{rank}" if mode == "cuda" else "cpu"
    if mode == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        group = GroupSpec("tp", "tensor", (0, 1))
        if mode == "admission":
            _admission(group, dist.group.WORLD, rank)
        else:
            _equivalence(group, dist.group.WORLD, device)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class InferenceTensorParallelTests(unittest.TestCase):
    def test_chunked_prefill_decode_local_weights_and_ragged_histories(self):
        self._run_workers("equivalence")

    def test_rank_disagreement_and_local_admission_failures_are_transactional(self):
        self._run_workers("admission")

    @unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_NCCL_TESTS") == "1", "Real NCCL smoke test is opt-in")
    def test_two_cuda_devices_match_full_reference(self):
        import torch
        import torch.distributed as dist

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            self.skipTest("Requires two existing CUDA devices and NCCL")
        self._run_workers("cuda")

    def _run_workers(self, mode):
        with tempfile.TemporaryDirectory(prefix="tierweave-inference-tp-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_inference_tp", "worker", str(rank), rendezvous, mode],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                results = [worker.communicate(timeout=100)[0] for worker in workers]
                self.assertTrue(all(worker.returncode == 0 for worker in workers), "\n".join(results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
