"""Stage-local GPT construction and cached computation against a complete model."""
from dataclasses import replace
from functools import partial
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, PipelineLayout, PipelinePath
from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt, build_pipeline_gpt


def layout_for(chunks):
    size = len(chunks)
    group = GroupSpec("pipeline", "pp", tuple(range(size)))
    topology = ParallelTopology(GroupRegistry(size, (group,)), (PipelinePath(group.ranks, group.name),))
    return PipelineLayout(topology, chunks=tuple((tuple(chunk),) for chunk in chunks))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class PipelineGPTTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.config = GPTConfig(vocab_size=19, hidden_size=8, num_heads=2, num_layers=3,
                                max_seq_len=16, intermediate_size=12)
        self.layout = layout_for((("embedding", "blocks.0"), ("blocks.1",), ("blocks.2", "head")))
        torch.manual_seed(65)
        self.full = build_gpt(self.config).eval()

    def stage(self, rank, **options):
        return build_gpt(self.config, model_factory=partial(
            build_pipeline_gpt, layout=self.layout, rank=rank), **options).eval()

    def adapter(self, model, **options):
        from tierweave.inference.adapters.pipeline import gpt_pipeline_adapter

        native = SimpleNamespace(local_rank=model.pipeline_stage, process_group=object())
        with patch("tierweave.inference.adapters.pipeline.bind_communication", return_value=native):
            return gpt_pipeline_adapter(model, process_group=native.process_group, **options)

    def test_stage_parameters_and_outputs_preserve_complete_model_math(self):
        torch = self.torch
        stages = [self.stage(rank) for rank in range(3)]
        reference = self.full.state_dict()
        names = []
        for rank, model in enumerate(stages):
            local = tuple(model.state_dict())
            names.extend(local)
            self.assertEqual(hasattr(model, "embedding"), rank == 0)
            self.assertEqual(hasattr(model, "head"), rank == 2)
            self.assertEqual(tuple(model.blocks), (str(rank),))
            self.assertEqual(tuple(spec.key for spec in model.cache_specs()), (f"blocks.{rank}.attention",))
            self.assertEqual(tuple(name for name, _ in model.execution_blocks()), self.layout.chunks[rank][0])
            model.load_state_dict({name: reference[name] for name in local})
        self.assertEqual(tuple(names), tuple(reference))
        self.assertEqual(len(names), len(set(names)))
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        positions = torch.tensor([[2, 3, 4, 5], [4, 5, 6, 7]])
        actual = tokens
        for model in stages:
            actual = model(actual, positions=positions)
        expected = self.full(tokens, positions=positions)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for model in stages:
            for name, value in model.named_parameters():
                torch.testing.assert_close(value.grad, dict(self.full.named_parameters())[name].grad, rtol=0, atol=0)

    def test_explicit_chunks_and_supported_composition_are_required(self):
        with self.assertRaisesRegex(ValueError, "one explicit chunk"):
            build_gpt(self.config, model_factory=partial(
                build_pipeline_gpt, layout=PipelineLayout(self.layout.topology), rank=0))
        with self.assertRaisesRegex(ValueError, "exactly in order"):
            bad = layout_for((("embedding", "blocks.1"), ("blocks.0",), ("blocks.2", "head")))
            build_gpt(self.config, model_factory=partial(build_pipeline_gpt, layout=bad, rank=0))
        with self.assertRaisesRegex(ValueError, "at least one GPT block"):
            bad = layout_for((("embedding",), ("blocks.0", "blocks.1"), ("blocks.2", "head")))
            build_gpt(self.config, model_factory=partial(build_pipeline_gpt, layout=bad, rank=0))
        with self.assertRaisesRegex(ValueError, "default transformer block"):
            self.stage(0, block_factory=lambda *args: None)
        with self.assertRaisesRegex(ValueError, "registered component names"):
            self.stage(0, components=GPTComponents(attention=lambda *args: None))

    def test_stage_admission_preserves_global_limits_and_guards_layout(self):
        model = self.stage(0)
        adapter = self.adapter(model)
        self.assertEqual(adapter.output_width, self.config.hidden_size)
        self.assertEqual(adapter.limits.vocab_size, self.config.vocab_size)
        self.assertEqual(adapter.parallel.pipeline.layout, self.layout)
        self.assertEqual(adapter.parallel.pipeline.stage, 0)
        adapter.check()
        model.pipeline_layout = replace(self.layout)
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            adapter.check()
        model.pipeline_layout = self.layout
        model.pipeline_stage = 1
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            adapter.check()
        model.pipeline_stage = 0
        adapter.check()
        with self.assertRaisesRegex(ValueError, "output width"):
            self.adapter(model, output_width=1)
        model.blocks["2"] = self.stage(2).blocks["2"]
        with self.assertRaisesRegex(ValueError, "declared pipeline chunk"):
            self.adapter(model)

    def test_output_width_requires_matching_execution_boundary(self):
        from tierweave.inference import gpt_adapter
        from tierweave.runtime.backends.device import prepare_device_operations

        adapter = gpt_adapter(self.full, output_width=self.config.hidden_size)
        with self.assertRaisesRegex(ValueError, "output width"):
            adapter.prepare(prepare_device_operations("cpu"))
        adapter.close()
        for rank in (0, 2):
            adapter = self.adapter(self.stage(rank))
            self.addCleanup(adapter.close)
            adapter.check()
            adapter.output_width += 1
            with self.assertRaisesRegex(ValueError, "output width"):
                adapter.check()

    def test_stage_cache_and_meta_weight_binding_match_chunked_dense_reference(self):
        from tierweave.inference.state.cache import PagedKVCache
        from tierweave.inference.weights import load_weights
        from tierweave.runtime.backends.device import prepare_device_operations

        torch = self.torch
        adapters, caches, stores = [], [], []
        for rank in range(3):
            model = self.stage(rank).to("meta")
            adapter = self.adapter(model)
            adapter.resolve_execution(prepare_device_operations("cpu"), num_pages=12, page_size=2, max_batch_size=1)
            adapter.prepare(prepare_device_operations("cpu"))
            self.addCleanup(adapter.close)
            values = {name: self.full.state_dict()[name] for name in adapter.parameters}
            store = load_weights(adapter, values)
            cache = PagedKVCache(adapter.cache_specs, num_pages=12, page_size=2,
                                 max_seq_len=16, dtype=adapter.cache_dtype, device="cpu")
            self.addCleanup(cache.close)
            for identifier in ("a", "b"):
                cache.create(identifier)
            adapters.append(adapter)
            stores.append(store)
            caches.append(cache)
        self.assertEqual(adapters[-1].output_width, self.config.vocab_size)
        self.assertTrue(all(adapter.parallel.schema == adapters[0].parallel.schema for adapter in adapters))
        self.assertTrue(all(adapter.parallel.signature == adapters[0].parallel.signature for adapter in adapters))
        tokens = torch.tensor([[1, 2, 3, 4, 5], [5, 6, 7, 8, 9]])
        for start, stop, phase in ((0, 2, "prefill"), (2, 4, "prefill"), (4, 5, "decode")):
            value = tokens[:, start:stop]
            reservations = []
            for adapter, cache, store in zip(adapters, caches, stores):
                reservation = cache.reserve(("a", "b"), stop - start)
                reservations.append(reservation)
                lease = store.acquire_weights(adapter.parameter_keys, 0)
                try:
                    views = reservation.views(phase)
                    adapter.check()
                    with patch.object(adapter.module, "named_parameters", side_effect=AssertionError("rediscovery")), \
                            patch.object(adapter.module, "named_modules", side_effect=AssertionError("rediscovery")):
                        value = adapter.forward(value, lease, positions=reservation.positions, cache=views)
                finally:
                    store.release_weights(lease)
            for reservation in reservations:
                reservation.commit()
            with torch.no_grad():
                expected = self.full(tokens[:, :stop])[:, start:stop]
            torch.testing.assert_close(value, expected, rtol=1e-5, atol=2e-7)
            self.assertTrue(all(cache.length("a") == stop for cache in caches))
            self.assertTrue(all(value.is_meta for adapter in adapters for value in adapter.module.parameters()))

    def test_stage_cache_backend_selection_reuses_gpt_admission(self):
        from tierweave.runtime.backends.device import prepare_device_operations

        created = []

        class Backend:
            def __init__(self, spec, dtype, operations, **options):
                self.nbytes = 0
                created.append(spec.key)
            def close(self):
                pass

        model = self.stage(1, components=GPTComponents(attention="flashinfer"))
        adapter = self.adapter(model, dtype=self.torch.float16)
        self.addCleanup(adapter.close)
        with patch("tierweave.inference.backends.flashinfer.FlashInferBackend", Backend):
            adapter.resolve_execution(prepare_device_operations("cpu"), num_pages=12, page_size=2, max_batch_size=1)
            adapter.prepare(prepare_device_operations("cpu"))
        self.assertEqual(created, ["blocks.1.attention"])
        self.assertEqual(tuple(adapter.cache_backends), ("blocks.1.attention",))


if __name__ == "__main__":
    unittest.main()
