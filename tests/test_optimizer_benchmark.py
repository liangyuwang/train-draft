"""Local AdamW comparisons require a real update from the same nonzero moments."""
from copy import deepcopy
import importlib.util
import json
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.optimizer import adamw_case
from tierweave.benchmarking import compare_reports, run_benchmark
from tierweave.training import ParameterStore


class AdamWConfigurationTests(unittest.TestCase):
    def test_declaration_requires_no_runtime_and_rejects_invalid_settings(self):
        case = adamw_case()
        self.assertEqual((case.name, case.reference), ("optimizer.adamw", "torch_adamw"))
        self.assertEqual(case.conditions["step"], 2)
        for kwargs in (dict(matrices=True), dict(rows=0), dict(columns=2.5), dict(seed=-1),
                       dict(seed=2**63), dict(device="cuda:-1")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adamw_case(**kwargs)
        with self.assertRaisesRegex(ValueError, "Unknown AdamW"), case.prepare("muon"):
            self.fail("A different optimizer is not a candidate for AdamW")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class AdamWBenchmarkTests(unittest.TestCase):
    def measure(self, *, warmup=0, verify_timed=True):
        case = adamw_case(matrices=3, rows=5, columns=7, seed=13)
        return run_benchmark(case, ["tierweave_adamw"], warmup=warmup, repeats=2, verify_timed=verify_timed)

    def test_one_group_restores_each_matrix_gradient_master_and_moments_before_every_trial(self):
        import torch

        original = ParameterStore.apply_cpu_adamw
        starts = []

        def record(store, group, version, coefficient):
            starts.append([(entry.optimizer_step, entry.gradient.clone(), entry.master.clone(),
                            entry.optimizer_state["first_moment"].clone(),
                            entry.optimizer_state["second_moment"].clone())
                           for entry in store.entries.values()])
            return original(store, group, version, coefficient)

        rng = torch.get_rng_state()
        with patch.object(ParameterStore, "apply_cpu_adamw", record), torch.inference_mode(), torch.autocast("cpu"):
            report = self.measure(warmup=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("reference", "passed"))
        self.assertEqual(baseline.metadata["settings"], {"foreach": False, "fused": False})
        self.assertNotIn("foreach", baseline.metadata)
        self.assertNotIn("fused", baseline.metadata)
        self.assertEqual(candidate.metadata["group_elements"], 105)
        self.assertEqual([len(group) for group in starts], [3, 3, 3])
        for matrix in starts[0]:
            self.assertEqual(matrix[0], 1)
            self.assertTrue(all(value.count_nonzero() for value in matrix[1:]))
        for trial in starts[1:]:
            torch.testing.assert_close(trial, starts[0], rtol=0, atol=0)
        for check in candidate.checks:
            self.assertEqual(check.metrics["actual_shape"], [3, 5, 7])
        json.dumps(report.to_dict(), allow_nan=False)

    def test_unfused_production_fallback_obeys_the_same_checks(self):
        with patch("tierweave.training.optimizers.adamw.has_fused_cpu_adamw", return_value=False):
            report = self.measure()
        self.assertEqual(report.results[-1].status, "passed")
        self.assertFalse(report.results[-1].metadata["environment"]["fused_cpu_kernel_available"])
        self.assertNotIn("fused_cpu_kernel_available", report.results[-1].metadata)

    def test_saved_update_reports_match_legacy_settings_and_kernel_availability(self):
        current = self.measure().to_dict()
        legacy = deepcopy(current)
        for row, section in zip(legacy["results"], ("settings", "environment"), strict=True):
            metadata = row["metadata"]
            metadata.update(metadata.pop(section))
        self.assertTrue(compare_reports(legacy, current).passed)
        self.assertTrue(compare_reports(current, legacy).passed)
        for index, key in ((0, "foreach"), (0, "fused"), (1, "fused_cpu_kernel_available")):
            changed = deepcopy(legacy)
            metadata = changed["results"][index]["metadata"]
            metadata[key] = not metadata[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Incompatible environment"):
                compare_reports(legacy, changed)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Incompatible environment"):
                compare_reports(changed, current)

    def test_damaged_checkpoint_restore_cannot_enter_timing(self):
        load = ParameterStore.load_state_dict

        def lose_moment(store, checkpoint):
            load(store, checkpoint)
            store.entries["matrix_0"].optimizer_state["second_moment"].zero_()

        with patch.object(ParameterStore, "load_state_dict", lose_moment), \
                patch.object(ParameterStore, "apply_cpu_adamw") as apply:
            with self.assertRaisesRegex(RuntimeError, "starting second_moment"):
                self.measure()
            apply.assert_not_called()

    def test_bad_reference_anchor_blocks_timing_of_the_candidate(self):
        import torch

        original = torch.optim.AdamW.step
        calls = 0

        def corrupt_anchor(optimizer):
            nonlocal calls
            original(optimizer)
            calls += 1
            if calls == 1:
                optimizer.param_groups[0]["params"][0].zero_()

        with patch.object(torch.optim.AdamW, "step", corrupt_anchor):
            reference, candidate = self.measure().results
        self.assertEqual((reference.status, candidate.status), ("mismatch", "not_run"))
        self.assertIn("baseline_formula.master", reference.reason)
        self.assertEqual(candidate.seconds, ())

    def measure_corrupted_update(self, field, replacement, *, verify_timed):
        original = ParameterStore.apply_cpu_adamw
        corrupted = False

        def corrupt_once(store, *args):
            nonlocal corrupted
            version = original(store, *args)
            if not corrupted:
                entry = store.entries["matrix_1"]
                value = entry.master if field == "master" else entry.optimizer_state[field]
                value[2, 3] = replacement
                corrupted = True
            return version

        with patch.object(ParameterStore, "apply_cpu_adamw", corrupt_once):
            return self.measure(verify_timed=verify_timed)

    def test_nonfinite_timed_state_is_detected_before_the_next_reset_in_both_modes(self):
        for verify_timed in (False, True):
            for field in ("master", "first_moment", "second_moment"):
                with self.subTest(verify_timed=verify_timed, field=field):
                    report = self.measure_corrupted_update(field, float("nan"), verify_timed=verify_timed)
                    result = report.results[-1]
                    self.assertEqual(result.status, "mismatch")
                    self.assertEqual(len(result.seconds), 2)
                    self.assertIn("Timed sample 1", result.reason)
                    self.assertIn(f"Nonfinite AdamW {field} for matrix 1", result.reason)
                    self.assertNotIn("Timed sample 2", result.reason)
                    self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_one_bad_timed_matrix_retains_diagnostics_and_disables_speedup(self):
        for field in ("master", "first_moment", "second_moment"):
            with self.subTest(field=field):
                report = self.measure_corrupted_update(field, 2.0, verify_timed=True)
                result = report.results[-1]
                self.assertEqual(result.status, "mismatch")
                self.assertEqual(len(result.seconds), 2)
                self.assertEqual([check.name for check in result.checks if not check.passed],
                                 [f"formula.{field}", f"drift.{field}"])
                self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_skipped_update_and_wrong_step_are_detected_before_reset(self):
        with patch.object(ParameterStore, "apply_cpu_adamw", return_value=2):
            candidate = self.measure().results[-1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertIn("master version or step counter", candidate.reason)

    def test_update_error_propagates_after_store_retirement(self):
        with patch.object(ParameterStore, "apply_cpu_adamw", side_effect=RuntimeError("failed update")), \
                patch.object(ParameterStore, "close", autospec=True, side_effect=ParameterStore.close) as close:
            with self.assertRaisesRegex(RuntimeError, "failed update"):
                self.measure()
            close.assert_called_once()

    def test_cleanup_failure_preserves_the_update_failure(self):
        with patch.object(ParameterStore, "apply_cpu_adamw", side_effect=RuntimeError("failed update")), \
                patch.object(ParameterStore, "close", side_effect=RuntimeError("failed retirement")):
            with self.assertRaisesRegex(RuntimeError, "failed update") as caught:
                self.measure()
            self.assertEqual(str(caught.exception.__cause__), "failed retirement")


if __name__ == "__main__":
    unittest.main()
