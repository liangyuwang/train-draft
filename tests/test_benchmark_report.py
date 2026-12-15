"""Readable benchmark summaries without a tensor runtime or live measurements."""
from dataclasses import replace
import unittest

from tierweave.benchmarking import AccuracyCheck, BenchmarkReport, BenchmarkResult, format_report


def report_with(*results):
    return BenchmarkReport("step", "baseline", "configuration", {}, "through publication", 1, 3, results)


class BenchmarkReportTests(unittest.TestCase):
    def test_timed_reference_can_be_ranked_against_another_implementation(self):
        report = replace(report_with(
            BenchmarkResult("baseline", "reference", (.002,)),
            BenchmarkResult("other", "passed", (.001,)),
            BenchmarkResult("fast", "passed", (.0005,)),
        ), performance_baseline="other")
        data = report.to_dict()
        self.assertEqual(data["performance_baseline"], "other")
        self.assertIn("Performance baseline  other", format_report(report))
        self.assertEqual([row["median_speedup"] for row in data["results"]], [.5, None, 2.])

    def test_untimed_reference_never_supplies_a_speedup(self):
        report = report_with(BenchmarkResult("baseline", "reference"), BenchmarkResult("other", "passed", (.002,)))
        self.assertIsNone(report.to_dict()["performance_baseline"])
        self.assertTrue(all(row["median_speedup"] is None for row in report.to_dict()["results"]))
        self.assertIn("Performance baseline  -", format_report(report))

    def test_summary_uses_completed_times_and_preserves_scoped_zero_peaks(self):
        report = report_with(
            BenchmarkResult("baseline", "reference", (.010, .001, .005)),
            BenchmarkResult("other", "passed", (.0025, .0005, .004),
                            (AccuracyCheck("loss", True, "exact", {}),),
                            peak_bytes={"host_staging": 0, "device_staging": 128}),
        )
        before = report.to_dict()
        text = format_report(report)
        self.assertEqual(report.to_dict(), before)
        for field in ("Case  step", "Reference  baseline", "Variable  configuration",
                      "Timing scope  through publication", "Warmup  1", "Repeats  3",
                      "Median (ms)", "p95 (ms)", "Speedup", "Failed/total"):
            self.assertIn(field, text)
        rows = [line.split() for line in text.splitlines() if line.startswith(("baseline", "other"))]
        self.assertEqual(rows, [["baseline", "reference", "5", "10", "-", "-"],
                                ["other", "passed", "2.5", "4", "2.00x", "0/1"]])
        self.assertIn("Peak bytes  host_staging=0, device_staging=128", text)

    def test_failed_checks_keep_their_names_and_criteria_without_ranking_the_candidate(self):
        checks = (AccuracyCheck("window_effect", False, "different dependencies or slots", {}),
                  AccuracyCheck("drift.loss", False, "within tolerance", {}),
                  AccuracyCheck("weight", True, "exact", {}))
        text = format_report(report_with(
            BenchmarkResult("baseline", "reference", (.002,)),
            BenchmarkResult("other", "mismatch", (.001,), checks, reason="sample 1 failed\nsample 2 failed"),
        ))
        row = next(line for line in text.splitlines() if line.startswith("other"))
        self.assertEqual(row.split(), ["other", "mismatch", "1", "1", "-", "2/3"])
        self.assertIn("Failed check  window_effect  (different dependencies or slots)", text)
        self.assertIn("Failed check  drift.loss  (within tolerance)", text)
        self.assertNotIn("Failed check  weight", text)
        self.assertIn("Reason  sample 1 failed\n  Reason  sample 2 failed", text)

    def test_unavailable_reference_and_skipped_candidate_explain_missing_times(self):
        text = format_report(report_with(
            BenchmarkResult("baseline", "unavailable", reason="missing device"),
            BenchmarkResult("other", "not_run", reason="reference did not run"),
        ))
        self.assertIn("Reason  missing device", text)
        self.assertIn("Reason  reference did not run", text)
        self.assertIn(["baseline", "unavailable", "-", "-", "-", "-"], [line.split() for line in text.splitlines()])
        self.assertNotIn("Peak bytes", text)

    def test_zero_median_is_distinct_from_an_unmeasured_time(self):
        text = format_report(report_with(
            BenchmarkResult("baseline", "reference", (.001,)),
            BenchmarkResult("slow", "passed", (1.,)),
            BenchmarkResult("other", "passed", (0.,)),
        ))
        self.assertIn("0.001x", text)
        self.assertEqual(text.splitlines()[-1].split(), ["other", "passed", "0", "0", "-", "-"])
