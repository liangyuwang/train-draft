"""Independent rank and cotangent examples for the gather and exchange declarations."""
import importlib.util
from types import SimpleNamespace
import unittest

from tierweave import communication
from tierweave.benchmarking import get_benchmark
from tierweave.communication.collectives import all_gather, all_to_all


def _numbered_inputs(rank):
    import torch

    def tensor(sender, shape, stream=0):
        return torch.arange(shape[0], dtype=torch.float64).view(shape) + 10 * sender + 100 * stream

    return SimpleNamespace(rank=rank, size=3, tensor=tensor)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ExchangeComparisonTests(unittest.TestCase):
    def test_gather_backward_sums_the_senders_block_from_every_receiver(self):
        plan = all_gather._gather_plan(1, 1, backward=True)
        for rank, expected in enumerate((330, 333, 336)):
            for equation in (plan.reference, plan.formula):
                with self.subTest(rank=rank, equation=equation.__name__):
                    result = equation(_numbered_inputs(rank))
                    self.assertEqual(result["output"].flatten().tolist(), [0, 10, 20])
                    self.assertEqual(result["input_gradient"].item(), expected)

    def test_asymmetric_variable_exchange_with_empty_blocks_and_inverse_splits(self):
        plan = all_to_all._exchange_plan(1, 1, "variable", backward=True)
        # Per-sender row counts are (0,2,1), (1,0,2), (1,1,1).
        outputs = ([10, 20], [0, 1, 21], [2, 11, 12, 22])
        gradients = ([110, 111, 120], [100, 121, 122], [101, 112, 123])
        for rank in range(3):
            for equation in (plan.reference, plan.formula):
                with self.subTest(rank=rank, equation=equation.__name__):
                    result = equation(_numbered_inputs(rank))
                    self.assertEqual(result["output"].flatten().tolist(), outputs[rank])
                    self.assertEqual(result["input_gradient"].flatten().tolist(), gradients[rank])

    def test_skew_preserves_global_volume_and_inverts_empty_senders_and_receivers(self):
        for mode, inputs, outputs in (("skewed", [9, 9, 9], [21, 3, 3]),
                                      ("empty_source", [18, 9, 0], [9, 9, 9]),
                                      ("empty_destination", [9, 9, 9], [18, 9, 0])):
            plan = all_to_all._exchange_plan(3, 1, mode, backward=True)
            for rank in range(3):
                with self.subTest(rank=rank, mode=mode):
                    result = plan.reference(_numbered_inputs(rank))
                    expected = plan.formula(_numbered_inputs(rank))
                    self.assertEqual(len(result["input_gradient"]), inputs[rank])
                    self.assertEqual(len(result["output"]), outputs[rank])
                    for key in result:
                        self.assertEqual(result[key].tolist(), expected[key].tolist())

    def test_logical_outputs_are_independent_of_the_transport_and_need_no_group(self):
        import torch

        rng = torch.get_rng_state()
        for operation, options in (("all_gather", {}), ("all_to_all", {"split_mode": "equal"}),
                                   ("all_to_all", {"split_mode": "variable"})):
            names = [operation, "differentiable_" + operation]
            if operation == "all_gather":
                names.append("all_gather_into_tensor")
            for rank in range(4):
                with self.subTest(operation=operation, rank=rank, options=options):
                    settings = dict(size=4, rank=rank, rows=3, columns=5, dtype="bfloat16", seed=42, **options)
                    results = [get_benchmark(communication, "communication." + name).reference_outputs(**settings)
                               for name in names]
                    self.assertEqual(results[0]["output"].dtype, torch.float64)
                    self.assertTrue(all(torch.equal(result["output"], results[0]["output"]) for result in results))
                    self.assertEqual(results[1]["input_gradient"].shape, (3 if operation == "all_gather" else 12, 5))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
