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
        self.cache_options = {"backend_options": {"flashinfer": {"decode_graph_batch_sizes": (1, 2)}}}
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
        communication = SimpleNamespace(signature=("test-native", group.ranks))
        with ExitStack() as stack:
            stack.enter_context(patch(f"{owner}._validate_process_group", return_value=handle))
            stack.enter_context(patch(f"{owner}.bind_communication", return_value=communication))
            stack.enter_context(patch("torch.distributed.get_rank", return_value=rank))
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
            adapter = self.adapter(model, head_graph_shapes=((1, 1),), **self.cache_options)
            self.assertIsNone(adapter.parallel)
            self.assert_cache_graph_declared(adapter)
            adapters.append(adapter)
        self.assertIsNot(adapters[0].module, adapters[1].module)
        for _ in range(2):
            model = build_gpt(self.config, GPTComponents(attention="flashinfer", head="flashinfer_fp8")).eval()
            adapter = self.adapter(model, compute_graph_rows=(1, 2), **self.cache_options)
            self.assertIsNone(adapter.parallel)
            self.assert_cache_graph_declared(adapter)

    def test_native_ep_admits_local_flashinfer_attention_graph_options(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = self.parallel_model("ep", rank=rank)
                adapter = self.adapter(model, **self.cache_options)
                self.assertEqual(adapter.parallel.rank, rank)
                self.assertEqual(adapter.parallel.group.ranks, (0, 1))
                self.assertTrue(all(spec.num_heads == self.config.num_heads for spec in adapter.cache_specs))
                self.assert_cache_graph_declared(adapter)

    def test_basic_pp_admits_stage_local_flashinfer_attention_graph_options(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                adapter = self.pipeline_adapter(self.pipeline_model(rank), **self.cache_options)
                self.assertEqual(adapter.parallel.pipeline.stage, rank)
                self.assertEqual(tuple(spec.key for spec in adapter.cache_specs), (f"blocks.{rank}.attention",))
                self.assert_cache_graph_declared(adapter)

    def test_standard_tp_attention_has_no_flashinfer_cache_backend(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                model = self.parallel_model("tp", rank=rank)
                adapter = self.adapter(model)
                self.assertEqual(adapter.parallel.rank, rank)
                self.assertTrue(all(spec.num_heads == self.config.num_heads // 2 for spec in adapter.cache_specs))
                with self.assertRaisesRegex(ValueError, "backend selected by the model"):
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
