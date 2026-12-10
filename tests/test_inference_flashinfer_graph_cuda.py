"""Real FlashInfer decode replay across page growth, request reuse and reordering."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("flashinfer"),
                     "Requires existing PyTorch and FlashInfer")
class FlashInferDecodeGraphCUDA(unittest.TestCase):
    def test_default_auto_attention_prepares_and_replays_decode_graphs(self):
        import torch
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.inference.backends.flashinfer import supports_auto
        from tierweave.modeling.gpt import GPTConfig, build_gpt
        from tierweave.runtime.backends.device import prepare_device_operations
        from tierweave.runtime.backends.graphs import PreparedCUDAGraph

        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("Requires an NVIDIA GPU")
        model = build_gpt(GPTConfig(vocab_size=32, hidden_size=64, num_heads=1,
                                   num_layers=2, max_seq_len=16)).eval()
        if not supports_auto(model.cache_specs()[0], torch.float16, prepare_device_operations("cuda")):
            self.skipTest("Installed FlashInfer/device does not meet automatic selection requirements")
        weights = {name: value.detach() for name, value in model.named_parameters()}
        model.to("meta")
        expected = None
        for enabled in (False, True):
            adapter = gpt_adapter(model, dtype=torch.float16,
                                  decode_graph_batch_sizes=None if enabled else ())
            with InferenceEngine(adapter, device="cuda", num_pages=8, page_size=4,
                                 max_batch_size=2, weight_values=weights) as engine:
                engine.create("a")
                engine.prefill(("a",), torch.tensor([[1, 2]]))
                replays = []
                native = PreparedCUDAGraph.__call__
                def replay(graph, *operands, **kwargs):
                    logits = native(graph, *operands, **kwargs)
                    self.assertIsNotNone(logits)
                    replays.append(graph)
                    self.assertEqual(logits.shape, (1, 1, model.config.vocab_size))
                    return logits
                with patch.object(PreparedCUDAGraph, "__call__", replay):
                    first = engine.decode(("a",), torch.tensor([[3]]))
                    norm = model.head.norm
                    with patch.object(norm, "eps", norm.eps + 0.5):
                        with self.assertRaisesRegex(RuntimeError, "configuration"):
                            engine.decode(("a",), torch.tensor([[4]]))
                    self.assertEqual(len(replays), int(enabled))
                    self.assertEqual(engine.cached_length("a"), 3)
                    second = engine.decode(("a",), torch.tensor([[4]]))
                self.assertEqual(len(replays), 2 * int(enabled))
                output = (first, second)
                if expected is None:
                    expected = output
                else:
                    torch.testing.assert_close(output, expected, rtol=0.003, atol=0.003)

    def test_decode_replay_matches_eager_after_metadata_and_request_changes(self):
        import torch
        from tierweave.inference.adapters.gpt import gpt_adapter
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
        from tierweave.runtime.backends.graphs import PreparedCUDAGraph

        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("Requires an NVIDIA GPU")
        torch.manual_seed(570)
        config = GPTConfig(vocab_size=32, hidden_size=128, num_heads=2,
                           num_layers=2, max_seq_len=24, bias=False)
        model = build_gpt(config, GPTComponents(attention="flashinfer")).eval()
        weights = {name: value.detach() for name, value in model.named_parameters()}
        model.to("meta")
        native_call = PreparedCUDAGraph.__call__
        replays = []

        def replay(graph, *operands, **kwargs):
            result = native_call(graph, *operands, **kwargs)
            if result is not None:
                replays.append(graph)
            return result

        def run(enabled):
            adapter = gpt_adapter(model, dtype=torch.float16, decode_graph_batch_sizes=(1, 2) if enabled else ())
            outputs = []
            with InferenceEngine(adapter, device="cuda", num_pages=16, page_size=4,
                                 max_batch_size=3, weight_values=weights) as engine:
                backend = next(iter(adapter.cache_backends.values()))
                self.assertTrue(all(value.is_pinned() for value in backend._host_metadata.tensors.values()))
                engine.create("a")
                engine.create("b")
                engine.prefill(("a",), torch.tensor([[1, 2, 3]]))
                engine.prefill(("b",), torch.tensor([[3, 4, 5, 6, 7]]))
                with patch.object(PreparedCUDAGraph, "__call__", replay):
                    for values in ((8, 9), (10, 11), (12, 13)):
                        outputs.append(engine.decode(("a", "b"), torch.tensor(values)[:, None]))
                    saved = outputs[0].clone()
                    engine.prefill(("a",), torch.tensor([[14, 15]]))
                    outputs.append(engine.decode(("a",), torch.tensor([[16]])))
                    engine.release("b")
                    engine.create("b")
                    engine.prefill(("b",), torch.tensor([[17, 18]]))
                    outputs.append(engine.decode(("b", "a"), torch.tensor([[19], [20]])))
                    engine.create("c")
                    engine.prefill(("c",), torch.tensor([[21, 22, 23]]))
                    # Unprepared batch -> prepared batch, across a page boundary.
                    outputs.append(engine.decode(("a", "b", "c"), torch.tensor([[24], [25], [26]])))
                    outputs.append(engine.decode(("c",), torch.tensor([[27]])))
                torch.testing.assert_close(outputs[0], saved, rtol=0, atol=0)
                self.assertEqual((engine.cached_length("a"), engine.cached_length("b"), engine.cached_length("c")),
                                 (11, 4, 5))
                engine.release("a")
                engine.release("b")
                engine.release("c")
                self.assertEqual(engine.cache.used_pages, 0)
            return outputs

        expected = run(False)
        self.assertEqual(replays, [])
        actual = run(True)
        self.assertEqual(len(replays), 6, "Each admitted decode must replay the full model once")
        for eager, graph in zip(expected, actual):
            self.assertEqual(graph.device.type, "cpu")
            torch.testing.assert_close(graph, eager, rtol=0.003, atol=0.003)


if __name__ == "__main__":
    unittest.main()
