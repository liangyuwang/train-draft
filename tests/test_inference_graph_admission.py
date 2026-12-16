"""Native-graph admission across existing inference layouts, without GPU setup.

These checks construct real GPT components and parameter/cache declarations.
Only process-group discovery is replaced; no collective or native graph runs.
Distributed mathematics and completion have separate multi-rank tests.
"""
from contextlib import ExitStack
from functools import partial
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class InferenceGraphAdmissionTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.modeling.gpt import GPTConfig

        self.torch = torch
        self.config = GPTConfig(vocab_size=32, hidden_size=8, num_heads=2,
                                num_layers=2, intermediate_size=16, max_seq_len=16,
                                bias=False)
        self.cache_options = {"decode_graph_batch_sizes": (1, 2)}
        self.enterContext(patch("tierweave.runtime.backends.graphs.prepare_cuda_graph",
                                side_effect=AssertionError("Admission must not capture a graph")))

    def adapter(self, model, **options):
        from tierweave.inference.adapters.gpt import gpt_adapter

        adapter = gpt_adapter(model, dtype=self.torch.float16, **options)
        self.addCleanup(adapter.close)
        return adapter

    def parallel_model(self, kind, *, rank=0, head="linear"):
        from tierweave.core.communication import GroupSpec
        from tierweave.modeling.gpt import GPTComponents, build_gpt
        from tierweave.modeling.gpt.components.attention.softmax import build_tensor_parallel_attention
        from tierweave.modeling.gpt.components.ffn.moe import build_replicated_expert_parallel_moe

        group, handle = GroupSpec(kind, "module", (0, 1)), object()
        owner = ("tierweave.modeling.gpt.components.attention.softmax" if kind == "tp" else
                 "tierweave.modeling.gpt.components.ffn.moe")
        communication = SimpleNamespace(signature=("test-native", group.ranks), local_rank=rank)
        with ExitStack() as stack:
            stack.enter_context(patch(f"{owner}._validate_process_group", return_value=handle))
            stack.enter_context(patch(f"{owner}.bind_communication", return_value=communication))
            stack.enter_context(patch("torch.distributed.get_rank", side_effect=AssertionError("Redundant rank query")))
            stack.enter_context(patch("torch.distributed.get_backend", return_value="gloo"))
            components = (GPTComponents(attention=partial(build_tensor_parallel_attention,
                group=group, process_group=handle, sequence_parallel=False), head=head) if kind == "tp" else
                GPTComponents(attention="flashinfer", mlp=partial(build_replicated_expert_parallel_moe,
                    group=group, process_group=handle, num_experts=4), head=head))
            return build_gpt(self.config, components).eval()

    def pipeline_model(self, rank, *, mlp="gelu"):
        from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath
        from tierweave.core.pipeline_layout import PipelineLayout
        from tierweave.modeling.gpt import GPTComponents, build_gpt, build_pipeline_gpt

        group = GroupSpec("pipeline", "pp", (0, 1))
        topology = ParallelTopology(GroupRegistry(2, (group,)), (PipelinePath(group.ranks, group.name),))
        layout = PipelineLayout(topology, chunks=((("embedding", "blocks.0"),),
                                                  (("blocks.1", "head"),)))
        return build_gpt(self.config, GPTComponents(attention="flashinfer", mlp=mlp),
                         model_factory=partial(build_pipeline_gpt, layout=layout, rank=rank)).eval()

    def pipeline_adapter(self, model, **options):
        from tierweave.inference.adapters.pipeline import gpt_pipeline_adapter

        communication = SimpleNamespace(local_rank=model.pipeline_stage, process_group=object())
        with patch("tierweave.inference.adapters.pipeline.bind_communication", return_value=communication):
            adapter = gpt_pipeline_adapter(model, dtype=self.torch.float16,
                                           process_group=communication.process_group, **options)
        self.addCleanup(adapter.close)
        return adapter

    def assert_cache_graph_declared(self, adapter):
        requirements = adapter.memory_requirements(num_pages=8, page_size=2)
        payloads = [value for key, value in requirements.items() if key.endswith("decode_graph.payload")]
        self.assertTrue(payloads)
        self.assertTrue(all(value > 0 for value in payloads))
        self.assertEqual(adapter.cache_backends, {})  # Preparation is still lazy.

    def test_independent_dp_replicas_keep_the_local_graph_admission(self):
        from tierweave.modeling.gpt import GPTComponents, build_gpt

        # DP routes to independent engines: it adds no model-level collective.
        adapters = []
        for _ in range(2):
            model = build_gpt(self.config, GPTComponents(attention="flashinfer")).eval()
            adapter = self.adapter(model, **self.cache_options)
            self.assertIsNone(adapter.parallel)
            self.assert_cache_graph_declared(adapter)
            adapters.append(adapter)
        self.assertIsNot(adapters[0].module, adapters[1].module)
        with self.assertRaisesRegex(ValueError, "component graphs"):
            self.adapter(model, head_graph_shapes=((1, 1),), **self.cache_options)

    def test_native_ep_and_basic_pp_preserve_ordinary_attention(self):
        for rank in (0, 1):
            ep = self.parallel_model("ep", rank=rank)
            pp = self.pipeline_model(rank)
            for model, adapt in ((ep, self.adapter), (pp, self.pipeline_adapter)):
                with self.assertRaisesRegex(ValueError, "local dense GPT"):
                    adapt(model, **self.cache_options)
                adapter = adapt(model)
                self.assertIsNotNone(adapter.parallel)
                memory = adapter.memory_requirements(num_pages=8, page_size=2)
                self.assertNotIn("decode_graph.payload", memory)
                self.assertIn("cache.0.workspace", memory)

    def test_custom_forward_rng_declaration_cannot_authorize_model_replay(self):
        from tierweave.core.module_effects import declare_forward_rng
        from tierweave.modeling.gpt import build_gpt

        model = build_gpt(self.config).eval()
        original = model.forward
        calls = []
        def counted(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)
        model.forward = counted
        declare_forward_rng(model, False)
        with self.assertRaisesRegex(ValueError, "unmodified local dense GPT"):
            self.adapter(model, **self.cache_options)
        self.assertFalse(calls)

    def test_hook_and_mutating_embedding_decline_whole_model_capture(self):
        from tierweave.modeling.gpt import build_gpt

        model = build_gpt(self.config).eval()
        handle = model.blocks[0].mlp.register_forward_hook(lambda *args: None)
        with self.assertRaisesRegex(ValueError, "no hooks"):
            self.adapter(model, **self.cache_options)
        handle.remove()
        model.embedding.token.max_norm = 1.
        with self.assertRaisesRegex(ValueError, "unmodified local dense GPT"):
            self.adapter(model, **self.cache_options)

    def test_custom_cache_check_preserves_python_execution(self):
        from tierweave.modeling.gpt import build_gpt

        model = build_gpt(self.config).eval()
        original = model.blocks[0]._check_cache_declaration
        calls = []
        def observed():
            calls.append(True)
            return original()
        model.blocks[0]._check_cache_declaration = observed
        with self.assertRaisesRegex(ValueError, "unmodified local dense GPT"):
            self.adapter(model, **self.cache_options)

    def test_rebound_cache_check_cannot_authorize_model_replay(self):
        from copy import deepcopy
        from tierweave.modeling.gpt import build_gpt

        model = build_gpt(self.config).eval()
        block = model.blocks[0]
        block._check_cache_declaration = deepcopy(block)._check_cache_declaration
        with self.assertRaisesRegex(ValueError, "unmodified local dense GPT"):
            self.adapter(model, **self.cache_options)

    def test_standard_tp_attention_has_no_flashinfer_cache_backend(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = self.parallel_model("tp", rank=rank)
                adapter = self.adapter(model)
                self.assertEqual(adapter.parallel.rank, rank)
                self.assertTrue(all(spec.num_heads == self.config.num_heads // 2 for spec in adapter.cache_specs))
                with self.assertRaisesRegex(ValueError, "local dense GPT"):
                    self.adapter(model, **self.cache_options)

    def test_tp_and_ep_still_reject_head_and_compute_graphs(self):
        for kind in ("tp", "ep"):
            with self.subTest(kind=kind, graph="head"):
                with self.assertRaisesRegex(ValueError, "Head graph preparation currently requires local inference"):
                    self.adapter(self.parallel_model(kind), head_graph_shapes=((1, 1),))
            with self.subTest(kind=kind, graph="compute"):
                with self.assertRaisesRegex(ValueError, "Prepared computation graphs currently require local inference"):
                    self.adapter(self.parallel_model(kind, head="flashinfer_fp8"), compute_graph_rows=(1,))

    def test_pp_still_rejects_head_and_compute_graphs_on_each_stage(self):
        for rank in (0, 1):
            with self.subTest(rank=rank, graph="head"):
                with self.assertRaisesRegex(ValueError, "Head graph preparation currently requires local inference"):
                    self.pipeline_adapter(self.pipeline_model(rank), head_graph_shapes=((1, 1),))
            with self.subTest(rank=rank, graph="compute"):
                with self.assertRaisesRegex(ValueError, "Prepared computation graphs currently require local inference"):
                    self.pipeline_adapter(self.pipeline_model(rank, mlp="flashinfer_fp8_gelu"), compute_graph_rows=(1,))


if __name__ == "__main__":
    unittest.main()
