"""Storage recipe fidelity is independent of the requested FP32 drift budget."""
import importlib.util
import json
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.gradient_accumulation import gradient_accumulation_case
from tierweave.benchmarking import run_benchmark
from tierweave.training.state.store import ParameterStore


class GradientCaseConfigurationTests(unittest.TestCase):
    def test_declared_change_and_warning_are_available_without_running_torch(self):
        case = gradient_accumulation_case()
        configuration = case.conditions["configuration"]
        change, = configuration["changes"]
        self.assertEqual(change["name"], case.variable)
        self.assertEqual((change["reference"], change["candidate"]), ("float32", "bfloat16"))
        effects = {e["domain"]: e["impact"] for e in change["effects"]}
        self.assertEqual(effects["numerics"], "changes")
        self.assertEqual(effects["performance"], "conditional")
        self.assertEqual(configuration["candidate"]["issues"][0]["code"], "bf16_gradient_accumulation")
        self.assertEqual(configuration["reference"]["issues"], [])

    def test_invalid_request_is_rejected_before_preparation(self):
        for options in (dict(elements=0), dict(contributions=True), dict(atol=float("inf")),
                        dict(rtol=-1), dict(device="cuda:-1"), dict(seed=-1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                gradient_accumulation_case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class GradientAccumulationTests(unittest.TestCase):
    def measure(self, **options):
        case = gradient_accumulation_case(elements=128, contributions=8, **options)
        with self.assertWarnsRegex(RuntimeWarning, "BF16 gradient storage"):
            return run_benchmark(case, ["bfloat16"], warmup=1, repeats=2)

    def test_real_storage_reset_and_reproducible_per_addition_rounding(self):
        import torch

        rng = torch.get_rng_state()
        report = self.measure()
        first, second = report.results
        self.assertEqual((first.status, second.status), ("reference", "passed"))
        self.assertEqual((first.metadata["gradient_bytes"], second.metadata["gradient_bytes"]), (512, 256))
        self.assertIsNone(second.peak_bytes)
        self.assertEqual(second.checks, self.measure().results[-1].checks)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertGreater(second.checks[-1].metrics["max_abs_error"], 0)
        json.dumps(report.to_dict(), allow_nan=False)

    def test_zero_tolerance_fails_only_the_cross_precision_check_without_losing_times(self):
        result = self.measure(atol=0).results[-1]
        self.assertEqual(result.status, "mismatch")
        self.assertEqual([c.name for c in result.checks if not c.passed], ["drift_vs_float32"])
        self.assertEqual(len(result.seconds), 2)

    def test_missing_timed_contribution_cannot_hide_behind_a_valid_snapshot(self):
        import torch

        case = gradient_accumulation_case(elements=128, contributions=8)
        original = ParameterStore.accumulate
        skipped = False

        def skip_first_candidate_addition(store, key, value):
            nonlocal skipped
            if not skipped and store.gradient(key).dtype == torch.bfloat16:
                skipped = True
                return
            return original(store, key, value)

        with patch.object(ParameterStore, "accumulate", skip_first_candidate_addition), \
                self.assertWarnsRegex(RuntimeWarning, "BF16 gradient storage"):
            report = run_benchmark(case, ["bfloat16"], warmup=0, repeats=1)
        result = report.results[-1]
        self.assertEqual(result.status, "mismatch")
        self.assertIn("Missing gradient contribution", result.reason)
        self.assertTrue(all(check.passed for check in result.checks))
        self.assertEqual(len(result.seconds), 1)
        self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_rounding_only_once_fails_even_with_a_loose_drift_budget(self):
        import torch

        original = ParameterStore.accumulate

        def round_only_once(store, key, value):
            gradient = store.gradient(key)
            if gradient.dtype != torch.bfloat16:
                return original(store, key, value)
            if not gradient.any():
                store.exact_sum = torch.zeros_like(value)
            store.exact_sum.add_(value)
            gradient.copy_(store.exact_sum)

        with patch.object(ParameterStore, "accumulate", round_only_once):
            result = self.measure(atol=10).results[-1]
        self.assertEqual(result.status, "mismatch")
        self.assertEqual([c.name for c in result.checks if not c.passed], ["bfloat16_recipe"])

    def test_exception_does_not_publish_a_result_and_retires_the_store(self):
        with patch.object(ParameterStore, "accumulate", side_effect=RuntimeError("failed addition")), \
                patch.object(ParameterStore, "close", autospec=True, side_effect=ParameterStore.close) as close:
            with self.assertRaisesRegex(RuntimeError, "failed addition"):
                run_benchmark(gradient_accumulation_case(), ["bfloat16"])
            close.assert_called_once()

    def test_cleanup_failure_preserves_the_original_failure(self):
        with patch.object(ParameterStore, "accumulate", side_effect=RuntimeError("failed addition")), \
                patch.object(ParameterStore, "close", side_effect=RuntimeError("failed retirement")):
            with self.assertRaisesRegex(RuntimeError, "failed addition") as caught:
                run_benchmark(gradient_accumulation_case(), ["bfloat16"])
        self.assertEqual(str(caught.exception.__cause__), "failed retirement")


if __name__ == "__main__":
    unittest.main()
