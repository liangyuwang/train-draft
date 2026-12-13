"""Check the wire buffer layout independently of native communication."""
import importlib.util
from math import prod
import unittest

from tierweave.orchestration._transfer_plan import compile_batches
from tierweave.resharding import Layout, Shard, Slot, TensorLayout


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class HandoffWirePlanTests(unittest.TestCase):
    def test_scalar_and_uneven_multidimensional_weights_in_an_unaligned_budget(self):
        import torch

        schema = (("code", (), "uint8"), ("proj", (3, 5, 7), "float32"), ("scale", (), "bfloat16"))
        layout = Layout(tuple(TensorLayout(("weight", name), shape, dtype,
                                          (Shard.full(shape, (Slot(0, name),)),))
                              for name, shape, dtype in schema))
        reports = [(2, "source", layout), (5, "target", layout)]
        outgoing, size = compile_batches(reports, 2, 19)
        incoming, receive_size = compile_batches(reports, 5, 19)
        self.assertEqual(size, receive_size)
        self.assertLessEqual(size, 19)
        self.assertGreater(len(outgoing), 1)
        self.assertEqual(len(outgoing), len(incoming))
        wire = torch.empty(size, dtype=torch.uint8)
        source = {name: torch.arange(prod(shape)).to(getattr(torch, dtype)).view(shape)
                  for name, shape, dtype in schema}
        target = {key: torch.empty_like(value) for key, value in source.items()}
        coverage = {key: torch.zeros_like(value, dtype=torch.int32) for key, value in source.items()}
        for sends, recvs in zip(outgoing, incoming):
            self.assertEqual(len(sends), len(recvs))
            for chunk in sends:
                wire.narrow(0, chunk.start, chunk.nbytes).view(chunk.dtype).view(chunk.shape).copy_(
                    source[chunk.key][chunk.region])
            for chunk in recvs:
                target[chunk.key][chunk.region].copy_(
                    wire.narrow(0, chunk.start, chunk.nbytes).view(chunk.dtype).view(chunk.shape))
                coverage[chunk.key][chunk.region] += 1
        for key, value in source.items():
            torch.testing.assert_close(value, target[key], atol=0, rtol=0)
            self.assertTrue(torch.all(coverage[key] == 1))
        with self.assertRaisesRegex(ValueError, "budget"):
            compile_batches(reports, 5, 3)
