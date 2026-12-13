"""Read committed training shards directly into a differently partitioned inference model."""
from datetime import timedelta
import importlib.util
from pathlib import Path
import tempfile
import unittest


def _worker(rank, directory):
    import torch
    import torch.distributed as dist

    from tierweave.core import GroupSpec, ParameterShard
    from tierweave.inference import InferenceEngine, WeightSource, gpt_adapter
    from tierweave.runtime import Residency
    from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
    from tierweave.training.checkpointing import CheckpointError, CheckpointManager, ParameterStoreState
    from tests.test_inference_tp import _models, _reference

    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    store = ParameterStore("cpu", rank=rank)
    try:
        group = GroupSpec("tp", "tensor", (0, 1))
        reference, model, expected_weights = _models(group, dist.group.WORLD)
        adapter = gpt_adapter(model)
        shards = {}
        for name, parameter in reference.named_parameters():
            key = f"training.{rank}.{name}"
            value = parameter.detach()
            if name.endswith("attention.qkv.weight"):
                # Checkpoint partitions columns. The inference attention expects
                # three noncontiguous row intervals per rank in the same tensor.
                width = value.shape[1] // 2
                start = rank * width
                shards[key] = ParameterShard(name, tuple(value.shape), 1, ((start, start + width),))
                value = value.narrow(1, start, width).contiguous()
                residency = Residency.STREAMED
                storage = "cpu"
            else:
                shards[key] = ParameterShard(name, tuple(value.shape))
                residency = Residency.RESIDENT
                storage = "device"
            store.register(ParameterSpec(key, owner_rank=rank, dtype="float32", residency=residency,
                gradient_residency=storage, master_weight_residency=storage, optimizer_state_residency=storage,
                optimizer=OptimizerConfig(kind="adamw")), value)
        provider = ParameterStoreState(store, parameter_shards=shards, replica_validation="off")
        options = dict(rank=rank, world_size=2, control_group=dist.group.WORLD)
        compatibility = {"model": "small-gpt"}
        with CheckpointManager(root / "good", **options) as manager:
            path = manager.save(step=0, states={"store": provider}, compatibility=compatibility)
            opened = manager.open_weights(path, provider="store", expected_compatibility=compatibility)
            assert opened.step == 0
            source = WeightSource(opened.layout, opened.read)
            with InferenceEngine(adapter, device="cpu", weight_values=source,
                                 num_pages=8, page_size=2) as engine:
                for name, expected in expected_weights.items():
                    entry = engine.weights.entries[adapter.parameter_names[name]]
                    torch.testing.assert_close(entry.backing, expected, rtol=0, atol=0)
                engine.create("request")
                actual = engine.prefill(("request",), torch.tensor([[1, 4, 2]]))
                torch.testing.assert_close(actual, _reference(reference, [1, 4, 2], 3), rtol=3e-5, atol=3e-6)
                actual = engine.decode(("request",), torch.tensor([[7]]))
                torch.testing.assert_close(actual, _reference(reference, [1, 4, 2, 7], 1), rtol=3e-5, atol=3e-6)
                engine.release("request")

        # This separate artifact has a valid manifest and divergent replicas.
        # Opening compute weights must audit the values before returning a reader.
        snapshot = provider.state_dict()
        if rank == 1:
            snapshot["parameters"][f"training.{rank}.embedding.token.weight"]["backing"].add_(1)
        provider.load_state_dict(snapshot)
        with CheckpointManager(root / "divergent", **options) as manager:
            path = manager.save(step=0, states={"store": provider}, compatibility=compatibility)
            try:
                manager.open_weights(path, provider="store", expected_compatibility=compatibility)
            except CheckpointError as error:
                assert "replicas disagree" in str(error), str(error)
            else:
                raise AssertionError("Checkpoint reader accepted divergent replicas")
    finally:
        store.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires PyTorch distributed checkpointing and NumPy")
class DistributedCheckpointWeightsTests(unittest.TestCase):
    def test_column_partitioned_checkpoint_to_fused_qkv_tp_and_replica_audit(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with tempfile.TemporaryDirectory(prefix="tierweave-checkpoint-weights-") as directory:
            mp.spawn(_worker, args=(directory,), nprocs=2, join=True)
