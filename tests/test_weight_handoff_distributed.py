"""Live weight handoff between disjoint training and inference process groups."""
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


_TRAINERS = (0, 2)
_INFERENCE = (1, 3)


def _round_training_head(model):
    import torch

    with torch.no_grad():
        weight = model.head.projection.weight
        weight.copy_(weight.to(torch.bfloat16))


def _advance_model(model, version):
    import torch

    generator = torch.Generator().manual_seed(809 + version)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator), alpha=0.04)
    _round_training_head(model)


def _training_endpoint(model, store, participant):
    from tierweave.core import ParameterShard
    from tierweave.runtime import Residency
    from tierweave.training import OptimizerConfig, ParameterSpec, weight_source

    shards = {}
    for name, value in model.named_parameters():
        shape = tuple(value.shape)
        value = value.detach()
        key = f"train/{store.rank}/{name}"
        if name.endswith("attention.qkv.weight"):
            # Target TP packs three separate row intervals into each local QKV.
            width = shape[1] // len(_TRAINERS)
            start = participant * width
            shard = ParameterShard(name, shape, 1, ((start, start + width),))
            value = value.narrow(1, start, width).contiguous()
            residency = Residency.STREAMED
        else:
            # Each training rank owns an independent identical compute replica.
            shard = ParameterShard(name, shape)
            residency = Residency.RESIDENT
        dtype = "bfloat16" if name == "head.projection.weight" else "float32"
        store.register(ParameterSpec(key, owner_rank=store.rank, dtype=dtype, residency=residency,
            gradient_residency="cpu", optimizer=OptimizerConfig(kind="adamw")), value)
        shards[key] = shard
    return weight_source(store, participant=participant, parameter_shards=shards), shards


def _commit_training_version(store, model, shards, version):
    """Commit ordinary source versions, leaving resident CPU mirrors at version zero."""
    import torch
    from tierweave.core import TaskContext
    from tierweave.runtime import Residency

    values = dict(model.named_parameters())
    ctx = TaskContext("update", {}, None)
    resident = {}
    for key, shard in shards.items():
        value = values[shard.key].detach()
        if shard.axis is not None:
            (start, stop), = shard.ranges
            value = value.narrow(shard.axis, start, stop - start).contiguous()
        if store.entries[key].spec.residency == Residency.STREAMED:
            store.weights.prepare_publication(key, value, version)
            store.weights.commit_local_publication(key, version)
        else:
            resident[key] = store.weights.prepare_resident_publication(
                key, version, ctx, value=value.to(store.device))
    if store.device.type == "cuda":
        torch.cuda.synchronize(store.device)
    for key, tensor in resident.items():
        store.weights.commit_resident_publication(key, version, tensor)
        assert store.weights.entries[key].backing_version == 0


def _training(link, store, dense, shards):
    from tierweave.orchestration.weight_handoff import HandoffError

    test = unittest.TestCase()
    test.assertIsNone(link.publish(version=0))
    for version in (1, 2):
        _advance_model(dense, version)
        _commit_training_version(store, dense, shards, version)
    # One malformed epoch request, followed by a remote finalization failure.
    # All participants must be able to retry version 2 over the same binding.
    proposals = ((1 if store.rank == _TRAINERS[1] else 2, "version"), (2, "finalize target"))
    for proposal, reason in proposals:
        with test.assertRaisesRegex(HandoffError, reason):
            link.publish(version=proposal)
        store.weights.require_version(2)
    test.assertIsNone(link.publish(version=2))
    store.weights.require_drained()
    if store.device.type == "cpu":
        _advance_model(dense, 3)
        _commit_training_version(store, dense, shards, 3)
        _fail_transport(link, store.rank)
        store.weights.require_version(3)


def _fail_transport(link, rank):
    from tierweave.communication.binding import BoundCommunication
    from tierweave.orchestration.weight_handoff import HandoffError

    post = BoundCommunication.batch_p2p
    def post_with_failed_wait(binding, operations):
        works = post(binding, operations)
        if not works:
            return works
        def fail_last():
            works[-1].wait()  # Every real operation completes before the injected error.
            raise RuntimeError("injected completion failure")
        return (*works[:-1], SimpleNamespace(wait=fail_last))

    call = partial(link.publish, version=3) if rank in _TRAINERS else link.receive
    injection = (patch.object(BoundCommunication, "batch_p2p", post_with_failed_wait)
                 if rank == _INFERENCE[-1] else nullcontext())
    with injection, unittest.TestCase().assertRaisesRegex(HandoffError, "payload transfer.*rank 3"):
        call()
    with unittest.TestCase().assertRaisesRegex(HandoffError, "rebind"):
        call()


def _inference(link, adapter, dense, rank, device):
    import torch
    from tierweave.inference import InferenceEngine, gpt_adapter
    from tierweave.orchestration.weight_handoff import HandoffError
    from tierweave.runtime.weights import WeightStore

    test = unittest.TestCase()
    tokens = torch.tensor([[1, 4, 2, 7]])
    with torch.no_grad():
        original = dense(tokens)
    previous = link.receive()
    test.assertEqual(previous.version, 0)
    test.assertEqual(previous.store.rank, rank)
    test.assertEqual({entry.spec.owner_rank for entry in previous.store.entries.values()}, {rank})
    previous.store.require_version(0)
    options = dict(device=device, num_pages=8, page_size=2)
    tolerance = dict(rtol=3e-5, atol=3e-6)
    with InferenceEngine(adapter, weights=previous.store, model_version=previous.version, **options) as old:
        old.create("old")
        torch.testing.assert_close(old.prefill(("old",), tokens[:, :2]), original[:, :2], **tolerance)
        with test.assertRaisesRegex(HandoffError, "version"):
            link.receive()
        # Finish fails on just one receiver after real transfer into the candidate.
        failure = (patch.object(WeightStore, "finish_received", side_effect=MemoryError("finalize target"))
                   if rank == _INFERENCE[-1] else nullcontext())
        with failure as failed_finish:
            with test.assertRaisesRegex(HandoffError, "finalize target"):
                link.receive()
            if failed_finish is not None:
                failed_finish.assert_called_once()
        previous.store.require_version(0)
        torch.testing.assert_close(old.decode(("old",), tokens[:, 2:3]), original[:, 2:3], **tolerance)
        updated = link.receive()
        test.assertEqual(updated.version, 2)
        test.assertEqual(updated.store.rank, rank)
        test.assertEqual({entry.spec.owner_rank for entry in updated.store.entries.values()}, {rank})
        test.assertIsNot(updated.store, previous.store)
        updated.store.require_version(2)
        # A request can finish in the old generation even after the next one is published.
        torch.testing.assert_close(old.decode(("old",), tokens[:, 3:]), original[:, 3:], **tolerance)
        old.release("old")

    for version in (1, 2):
        _advance_model(dense, version)
    with torch.no_grad():
        expected = dense(tokens)
    test.assertFalse(torch.allclose(original, expected))
    qkv = dense.blocks[0].attention.qkv.weight.detach()
    shard = _INFERENCE.index(rank)
    expected_qkv = torch.cat([projection.chunk(2, dim=0)[shard] for projection in qkv.chunk(3, dim=0)])
    physical_key = adapter.parameter_names["blocks.0.attention.qkv.weight"]
    torch.testing.assert_close(updated.store.entries[physical_key].gpu_weight.cpu(), expected_qkv, rtol=0, atol=0)
    fresh = gpt_adapter(adapter.module, parameter_names=adapter.parameter_names)
    with InferenceEngine(fresh, weights=updated.store, model_version=updated.version, **options) as current:
        current.create("new")
        torch.testing.assert_close(current.prefill(("new",), tokens[:, :3]), expected[:, :3], **tolerance)
        if device == "cpu":
            _fail_transport(link, rank)
        torch.testing.assert_close(current.decode(("new",), tokens[:, 3:]), expected[:, 3:], **tolerance)
        current.release("new")
    previous.store.require_version(0)
    updated.store.require_version(2)


def _worker(rank, rendezvous, backend):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec
    from tierweave.inference import gpt_adapter, weight_target
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
    from tierweave.modeling.gpt.components.attention.softmax import build_tensor_parallel_attention
    from tierweave.modeling.gpt.components.ffn.dense import tensor_parallel_gelu_mlp
    from tierweave.orchestration import weight_handoff
    from tierweave.training import ParameterStore, weight_source

    torch.set_num_threads(1)
    device = f"cuda:{rank}" if backend == "nccl" else "cpu"
    if backend == "nccl":
        torch.cuda.set_device(rank)
    timeout = timedelta(seconds=60)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=4, timeout=timeout)
    store = None
    try:
        control = (dist.new_group(backend="gloo", timeout=timeout) if backend == "nccl" else dist.group.WORLD)
        tp_group = dist.new_group(ranks=list(_INFERENCE), backend=backend, timeout=timeout)
        config = GPTConfig(vocab_size=23, max_seq_len=16, hidden_size=8, num_heads=4, num_layers=1,
                           intermediate_size=16, bias=True)
        torch.manual_seed(1503)
        dense = build_gpt(config, GPTComponents(mlp="gelu")).eval()
        _round_training_head(dense)
        if rank in _TRAINERS:
            store = ParameterStore(device, rank=rank)
            endpoint, shards = _training_endpoint(dense, store, _TRAINERS.index(rank))
        else:
            group = GroupSpec("inference-tp", "tensor", _INFERENCE)
            components = GPTComponents(
                attention=partial(build_tensor_parallel_attention, group=group, process_group=tp_group,
                                  sequence_parallel=False),
                mlp=partial(tensor_parallel_gelu_mlp, group=group, process_group=tp_group))
            template = build_gpt(config, components).eval()
            with torch.no_grad():
                for value in template.parameters():
                    value.zero_()
            names = {name: f"serve/{name}" for name, _ in template.named_parameters()}
            adapter = gpt_adapter(template, parameter_names=names)
            endpoint = weight_target(adapter, device=device, target_participant=_INFERENCE.index(rank))
        def initial_endpoint():
            if rank == _TRAINERS[-1]:
                invalid = {"missing-physical-key": next(iter(shards.values()))}
                return weight_source(store, parameter_shards=invalid)
            return endpoint

        options = dict(group=dist.group.WORLD, control_group=control, max_staging_bytes=256)
        with unittest.TestCase().assertRaisesRegex(weight_handoff.HandoffError, "rank 2:.*[Uu]nknown"):
            weight_handoff.bind(endpoint=initial_endpoint, **options)
        # Staging is smaller than a full embedding. The handoff must also handle
        # noncontiguous column and packed row intersections on the same route.
        link = weight_handoff.bind(endpoint=lambda: endpoint, **options)
        assert 0 < link.staging_bytes <= 256
        if rank in _TRAINERS:
            _training(link, store, dense, shards)
        else:
            _inference(link, adapter, dense, rank, device)
    finally:
        if store is not None:
            store.close()
        dist.destroy_process_group()


class HandoffCompletionTests(unittest.TestCase):
    def test_nonempty_p2p_without_work_quarantines_wire_before_copy(self):
        from tierweave.orchestration.weight_handoff import _transfer
        from tierweave.runtime.backends.device import IncompleteNativeCompletion

        wire, operations, target = object(), (object(),), Mock()
        data = SimpleNamespace(batch_p2p=lambda operations: ())
        with patch.object(IncompleteNativeCompletion, "retain") as retain:
            with self.assertRaises(IncompleteNativeCompletion) as caught:
                _transfer(data, wire, None, operations, ((target, wire),))
        self.assertIn("no completion", str(caught.exception.__cause__))
        target.copy_.assert_not_called()
        retain.assert_called_once_with((wire, operations, (), data))

    def test_idle_rank_and_aggregate_p2p_completion(self):
        from tierweave.orchestration.weight_handoff import _transfer

        trace, wire = [], object()
        work = SimpleNamespace(wait=lambda: trace.append("wait"))
        data = SimpleNamespace(batch_p2p=lambda operations: (work,) if operations else ())
        target = SimpleNamespace(copy_=lambda view: trace.append(view))
        _transfer(data, wire, None, (), ())
        self.assertEqual(trace, [])
        _transfer(data, wire, None, (object(), object()), ((target, wire),))
        self.assertEqual(trace, ["wait", wire])

    def test_unconfirmed_p2p_waits_for_other_transfers_without_copying_the_wire(self):
        from tierweave.orchestration.weight_handoff import _transfer
        from tierweave.runtime.backends.device import IncompleteNativeCompletion

        for first, second in ((False, True), (TimeoutError("first transfer timed out"), RuntimeError("later"))):
            with self.subTest(first=first):
                works = tuple(SimpleNamespace(wait=Mock(side_effect=[value])) for value in (first, second, None))
                data = SimpleNamespace(batch_p2p=lambda operations: works)
                wire, operations, target = object(), (object(),) * 3, Mock()
                with patch.object(IncompleteNativeCompletion, "retain") as retain:
                    with self.assertRaises(IncompleteNativeCompletion) as caught:
                        _transfer(data, wire, None, operations, ((target, wire),))
                cause = caught.exception.__cause__
                if first is False:
                    self.assertIsInstance(cause, RuntimeError)
                    self.assertIn("False", str(cause))
                else:
                    self.assertIs(cause, first)
                for work in works:
                    work.wait.assert_called_once_with()
                target.copy_.assert_not_called()
                retain.assert_called_once_with((wire, operations, works, data))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class DistributedWeightHandoffTests(unittest.TestCase):
    def test_replicated_sources_share_traffic_with_distinct_receivers(self):
        from tierweave.orchestration._transfer_plan import compile_batches
        from tierweave.resharding import Layout, Shard, Slot, TensorLayout

        shape = (1024,)
        local = Layout((TensorLayout(("weight", "w"), shape, "float32",
                                     (Shard.full(shape, (Slot(0, "w"),)),)),))
        reports = [(rank, "source" if rank in _TRAINERS else "target", local) for rank in range(4)]
        routes = []
        for rank in _TRAINERS:
            batches, _ = compile_batches(tuple(reports), rank, 256)
            chunks = [chunk for batch in batches for chunk in batch]
            self.assertEqual(sum(chunk.nbytes for chunk in chunks), 4096)
            peers = {chunk.peer for chunk in chunks}
            self.assertEqual(len(peers), 1)
            routes.extend(peers)
        self.assertCountEqual(routes, _INFERENCE)

    def _run(self, backend):
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        if backend == "nccl" and (not dist.is_nccl_available() or torch.cuda.device_count() < 4):
            self.skipTest("Four CUDA devices and NCCL are required")
        with tempfile.TemporaryDirectory(prefix="tierweave-weight-handoff-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(_worker, args=(rendezvous, backend), nprocs=4, join=True)

    def test_disjoint_groups_reshard_retry_and_finish_old_generation(self):
        self._run("gloo")

    @unittest.skipUnless(os.environ.get("TIERWEAVE_RUN_NCCL_TESTS") == "1", "Real NCCL smoke test is opt-in")
    def test_nccl_bridge_with_offloaded_training_weights_and_gloo_control(self):
        self._run("nccl")


if __name__ == "__main__":
    unittest.main()
