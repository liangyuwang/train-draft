"""Load committed computation weights independently of training state."""
from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class CheckpointWeightTests(unittest.TestCase):
    def test_updated_logits_from_resident_and_streamed_checkpoints(self):
        import torch
        from examples.nanogpt.model import NanoGPTConfig, build_model
        from examples.nanogpt.training.config import TrainConfig
        from examples.nanogpt.training.session import causal_loss_sum, make_session
        from tierweave.inference import InferenceEngine, ModelLimits, TorchModelAdapter
        from tierweave.training import Microbatch
        from tierweave.training.checkpointing import CheckpointManager

        config = NanoGPTConfig(vocab_size=19, block_size=8, n_layer=2, n_head=2, n_embd=8)
        train = TrainConfig(batch_size=1, microbatches=1, lr_schedule="constant")
        tokens = torch.tensor([[2, 3, 5, 7, 11]])
        batch = Microbatch(tokens, torch.tensor([[3, 5, 7, 11, 13]]))
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        for residency, optimizer, reduction in (("streamed", "adamw", "cpu"), ("resident", "muon", "device")):
            recipe = replace(train, residency=residency, optimizer=optimizer, gradient_reduction_device=reduction)
            with self.subTest(recipe=recipe), TemporaryDirectory() as root, CheckpointManager(root) as manager:
                contract = {"model": "small.tied"}
                with make_session(config, recipe) as training:
                    result = training.engine.train_step([batch], causal_loss_sum, loss_scale=1 / tokens.numel())
                    manager.async_save(step=result.version, states=training.checkpoint_states, compatibility=contract)
                    reference = build_model(config).eval()
                    with torch.no_grad():
                        for name, parameter in reference.named_parameters():
                            parameter.copy_(training.store.entries[name].master)
                        expected = reference(tokens)
                    # Opening waits for async publication. Keep the old generation
                    # open across a later update and deletion of the training store.
                    saved = manager.open_weights(expected_compatibility=contract)
                    second = training.engine.train_step([batch], causal_loss_sum, loss_scale=1 / tokens.numel())
                    manager.save(step=second.version, states=training.checkpoint_states, compatibility=contract)
                self.assertEqual(saved.step, 1)
                self.assertEqual(manager.open_weights().step, 2)
                self.assertEqual({tensor.id for tensor in saved.layout.tensors},
                                 {("weight", name) for name, _ in reference.named_parameters()})
                with torch.device("meta"):
                    template = build_model(config).eval()
                adapter = TorchModelAdapter(template, limits=ModelLimits(config.vocab_size, config.block_size),
                                            cache_specs=template.cache_specs(), dtype=torch.float32)
                with InferenceEngine(adapter, weight_values=saved,
                                     num_pages=3, page_size=2) as engine:
                    engine.create("test")
                    prefill = engine.prefill(("test",), tokens[:, :4].contiguous())
                    decode = engine.decode(("test",), tokens[:, 4:].contiguous())
                    torch.testing.assert_close(torch.cat((prefill, decode), dim=1), expected, rtol=1e-5, atol=1e-6)

    def test_open_validates_identity_integrity_and_rectangles(self):
        from unittest.mock import patch
        import torch
        from torch.distributed.checkpoint import FileSystemReader
        from tierweave.core.parameter_sharding import ParameterShard
        from tierweave.resharding import Slot
        from tierweave.training import ParameterSpec, ParameterStore
        from tierweave.training.checkpointing import CheckpointManager, CheckpointError, ParameterStoreState

        store = ParameterStore(device="cpu")
        self.addCleanup(store.close)
        weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        store.register(ParameterSpec("physical", dtype="float32"), weight)
        with TemporaryDirectory() as root, CheckpointManager(root) as manager:
            states = {"model": ParameterStoreState(store, parameter_shards={"physical": ParameterShard("w", (3, 4))}),
                      "local": ParameterStoreState(store)}
            step = manager.save(step=0, states=states, compatibility={"model": "m"})
            with self.assertRaises(CheckpointError):
                manager.open_weights(provider="missing")
            with self.assertRaisesRegex(CheckpointError, "global"):
                manager.open_weights(provider="local")
            with self.assertRaisesRegex(CheckpointError, "compatibility"):
                manager.open_weights(provider="model", expected_compatibility={"model": "other"})
            with CheckpointManager(root, max_staging_bytes=8) as small:
                saved = small.open_weights(step, provider="model")
            slot = Slot(0, "physical")
            with patch.object(FileSystemReader, "read_metadata", side_effect=AssertionError("reopened catalogue")):
                torch.testing.assert_close(saved.read(slot, (1, 1), (1, 2)), weight[1:2, 1:3])
                torch.testing.assert_close(saved.read(slot, (0, 3), (2, 1)), weight[0:2, 3:4])
            with self.assertRaisesRegex(ValueError, "budget"):
                saved.read(slot, (0, 0), (1, 3))
            with self.assertRaisesRegex(ValueError, "outside"):
                saved.read(slot, (3, 0), (1, 1))
            with next((Path(step) / "data").glob("*.distcp")).open("ab") as stream:
                stream.write(b"damaged")
            with self.assertRaisesRegex(CheckpointError, "checksum"):
                manager.open_weights(step, provider="model")

    def test_weight_reader_and_resume_validate_the_fields_they_consume(self):
        from copy import deepcopy
        from unittest.mock import patch
        import torch
        from tierweave.core import ParameterShard
        from tierweave.resharding import Slot
        from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore
        from tierweave.training.checkpointing import CheckpointError, CheckpointManager, ParameterStoreState
        from tierweave.training.checkpointing import dcp_backend

        value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        store = ParameterStore(device="cpu")
        self.addCleanup(store.close)
        store.register(ParameterSpec("local", dtype="float32", optimizer=OptimizerConfig(kind="adamw")), value)
        provider = ParameterStoreState(store, parameter_shards={"local": ParameterShard("weight", (2, 3))})
        states = {"store": provider}
        write = dcp_backend.save
        for field in ("backing", "first_moment"):
            with self.subTest(field=field), TemporaryDirectory() as root, CheckpointManager(root) as manager:
                def write_malformed(directory, payload, **options):
                    payload = deepcopy(payload)
                    entry = payload["states"]["store"]["state"]["parameters"]["local"]
                    fields = entry if field == "backing" else entry["optimizer_state"]
                    fields[field] = fields[field][:1].clone()
                    return write(directory, payload, **options)

                # The stored file inventory and manifest describe this artifact
                # faithfully. Only the provider's declared tensor shape differs.
                with patch.object(dcp_backend, "save", side_effect=write_malformed):
                    step = manager.save(step=0, states=states, compatibility={})
                if field == "backing":
                    with self.assertRaisesRegex(CheckpointError, "backing.*shape"):
                        manager.open_weights(step)
                else:
                    saved = manager.open_weights(step)
                    torch.testing.assert_close(saved.read(Slot(0, "local"), (0, 0), (2, 3)), value)
                with self.assertRaisesRegex(CheckpointError, field + ".*shape"), patch.object(provider, "load_state_dict",
                        side_effect=AssertionError("Applied a malformed checkpoint")):
                    manager.load(step, states=states, expected_compatibility={}, reshard=True)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires PyTorch distributed checkpointing and NumPy")
class CheckpointPlacementResumeTests(unittest.TestCase):
    def test_all_component_placements_resume_adamw_and_match_the_next_step(self):
        self._placement_roundtrip("cpu")

    def test_cuda_component_placements_resume_adamw_and_match_the_next_step(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA for device placement and host transfers")
        self._placement_roundtrip("cuda")

    def _placement_roundtrip(self, device):
        from itertools import product
        import torch
        from torch import nn
        from tierweave.core import ParameterShard
        from tierweave.runtime import Executor, Residency, TorchBackend
        from tierweave.training import Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
        from tierweave.training.adapters.contracts import Invocation
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.checkpointing import CheckpointManager, ParameterStoreState

        placements = []
        for compute, master, state, grad in product(Residency, ("cpu", "device"), ("cpu", "device"),
                                                     ("cpu", "device")):
            if compute is Residency.STREAMED and master == "device":
                continue
            placements.append((compute, master, state, grad, None))
            if (master, state, grad) == ("cpu", "cpu", "device"):
                placements.append((compute, master, state, grad, "cpu"))
        self.assertEqual(len(set(placements)), 14)
        optimizer = OptimizerConfig(kind="adamw", lr=.01)
        inputs = (Microbatch(torch.tensor([.75], device=device), torch.tensor([.5], device=device)),)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.tables = nn.ParameterList(nn.Parameter(torch.arange(6).reshape(2, 3).float() + i + 1)
                                               for i in range(len(placements)))

            def forward(self, scale):
                return scale * sum(table.square().sum() for table in self.tables)

        def make_store(choices, prefix):
            model = Model()
            store = ParameterStore(device)
            self.addCleanup(store.close)
            shards, names = {}, {}
            for (name, value), (compute, master, state, grad, reduction) in zip(model.named_parameters(), choices):
                key = f"{prefix}/{name}"
                names[name] = key
                shards[key] = ParameterShard(name, tuple(value.shape))
                spec = ParameterSpec(key, dtype="float32", optimizer=optimizer, residency=compute,
                                     gradient_residency=grad, master_weight_residency=master,
                                     optimizer_state_residency=state, gradient_reduction_device=reduction)
                initial = value.detach() if prefix == "source" else torch.zeros_like(value)
                entry = store.register(spec, initial)
                self.assertEqual(entry.gradient.device.type, device if grad == "device" else "cpu")
                self.assertEqual(entry.master.device.type, device if master == "device" else "cpu")
                self.assertTrue(all(value.device.type == (device if state == "device" else "cpu")
                                    for value in entry.optimizer_state.values()))
                if compute is Residency.RESIDENT:
                    self.assertEqual(entry.gpu_weight.device.type, device)
                else:
                    self.assertIsNone(entry.gpu_weight)
            model.to("meta")
            block = Invocation("tables", FunctionalBlock(model, names))
            return ParameterStoreState(store, parameter_shards=shards), block

        # A permutation covers all placements as sources and as destinations. Each
        # logical parameter changes both its store key and its placement policy.
        destination = placements[7:] + placements[:7]
        source, source_block = make_store(placements, "source")
        target, target_block = make_store(destination, "target")

        def loss(output, multiplier):
            return (output * multiplier).sum()

        def compare(version, *, rtol, atol):
            # The checkpoint boundary materializes host mirrors for masters
            # whose compute weights were last published directly on the device.
            saved = source.state_dict()["parameters"]
            restored = target.state_dict()["parameters"]
            for index, choices in enumerate(zip(placements, destination)):
                with self.subTest(version=version, source=choices[0], target=choices[1]):
                    name = f"tables.{index}"
                    a, b = saved[f"source/{name}"], restored[f"target/{name}"]
                    for entry in (a, b):
                        self.assertEqual((entry["version"], entry["optimizer_step"]), (version, version))
                        self.assertEqual(set(entry["optimizer_state"]), {"first_moment", "second_moment"})
                        self.assertTrue(all(value.count_nonzero().item() == value.numel()
                                            for value in entry["optimizer_state"].values()))
                    for field in ("backing", "master"):
                        torch.testing.assert_close(a[field], b[field], rtol=rtol, atol=atol)
                    for field in a["optimizer_state"]:
                        torch.testing.assert_close(a["optimizer_state"][field], b["optimizer_state"][field],
                                                   rtol=rtol, atol=atol)

        with TemporaryDirectory() as root, CheckpointManager(root) as manager, TorchBackend(device) as backend:
            before = TrainingEngine(source.store, (source_block,), Executor(backend))
            step = before.train_step(inputs, loss)
            path = manager.save(step=step.version, states={"store": source}, compatibility={})
            manager.load(path, states={"store": target}, expected_compatibility={}, reshard=True)
            compare(1, rtol=0, atol=0)
            resumed = TrainingEngine(target.store, (target_block,), Executor(backend))
            before.train_step(inputs, loss)
            resumed.train_step(inputs, loss)
            # Different placement routes may use different float32 AdamW kernels.
            compare(2, rtol=2e-6, atol=1e-7)
