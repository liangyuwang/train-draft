"""Saved-report comparison never needs the workload implementation or a tensor runtime."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.benchmark import main
from tierweave.benchmarking import AccuracyCheck, BenchmarkReport, BenchmarkResult
from tierweave.benchmarking.history import compare_reports


def _report(seed=42):
    device = dict(device="cpu", device_name="arm64", platform="test", torch_version="2.7", cuda_version=None,
                  float32_matmul_precision="highest", torch_num_threads=1, dependency_versions={"native": "1.0"})
    checks = (AccuracyCheck("output", True, "exact", {}),)
    report = BenchmarkReport(
        case="add", reference="full", variable="implementation",
        conditions=dict(seed=seed, device="cpu", shape=[2, 4], revision="abc", dirty=False),
        timing_scope="completed operation", warmup=1, repeats=3,
        results=(BenchmarkResult("full", "reference", (.003, .002, .004), checks, device),
                 BenchmarkResult("fast", "passed", (.0009, .001, .0012), checks, device),
                 BenchmarkResult("optional", "unavailable", reason="backend unavailable")),
    )
    legacy = report.to_dict()
    for field in ("mode", "profile", "measurement", "accuracy_requested"):
        legacy.pop(field, None)
    return legacy


def _suite():
    reports = [_report(7), _report(8)]
    for report in reports:
        report["label"] = "example"
        report["conditions"].update(label="example", workload_id="tensor.add",
                                    comparison={"baseline": "full", "candidates": ["fast", "optional"]})
    return dict(schema_version=1, passed=True, reports=reports)


def _python_report():
    report = _report()
    for row in report["results"][:2]:
        row["metadata"] = dict(device="cpu", device_name="arm64", platform="test", python_version="3.11",
                               environment={"runtime": "python"})
    return report


class BenchmarkHistoryTests(unittest.TestCase):
    def test_match_by_identity_and_gate_recomputed_raw_medians(self):
        first = _suite()
        current = deepcopy(first)
        current["reports"].reverse()
        for report in current["reports"]:
            report["conditions"].update(revision="def", dirty=True)
            report["results"].reverse()
        result = current["reports"][0]["results"][1]
        result.update(seconds=[.0011, .1, .0001], median_seconds=.000001, median_speedup=1000)
        snapshot = deepcopy(current)
        compared = compare_reports(first, current, max_regression_percent=10)
        self.assertTrue(compared.passed)
        self.assertEqual(current, snapshot)
        self.assertEqual(len(compared.rows), 4)
        self.assertEqual(len(compared.excluded), 2)
        row = compared.rows[-1]
        self.assertEqual((row["workload"], row["label"], row["seed"], row["candidate"]),
                         ("tensor.add", "example", 8, "fast"))
        self.assertEqual(row["change_percent"], 10)
        self.assertEqual(row["current_median_seconds"], .0011)
        self.assertEqual(row["baseline_median_seconds"], .001)
        strict = compare_reports(first, current, max_regression_percent=9.99)
        self.assertFalse(strict.passed)
        self.assertIn("FAIL", strict.format_text())
        self.assertEqual(json.loads(json.dumps(strict.to_dict(), allow_nan=False))["passed"], False)
        self.assertTrue(compare_reports(first, current).passed)

    def test_legacy_standalone_and_untimed_logical_reference(self):
        old = _report()
        old["results"][0]["seconds"] = []
        old["performance_baseline"] = None
        new = dict(deepcopy(old), mode="both", profile="quick")
        new["results"][1]["metadata"]["ttft_seconds"] = [.1]
        new["results"][1]["seconds"] = [.0008] * 3
        with TemporaryDirectory() as folder:
            path = Path(folder) / "old.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            compared = compare_reports(path, new, max_regression_percent=0)
        self.assertTrue(compared.passed)
        self.assertEqual(compared.rows[0]["change_percent"], -20)
        self.assertEqual(compared.excluded[0]["excluded"], "untimed_reference")

    def test_explicit_unchecked_timings_and_even_sample_count(self):
        report = dict(_report(), mode="performance", accuracy_requested=False, profile="quick", repeats=2)
        for result in report["results"][:2]:
            result.update(status="measured", checks=[], seconds=[.04, .02])
        result = compare_reports(report, report)
        self.assertIn("unchecked", result.format_text())
        self.assertEqual(result.rows[0]["baseline_median_seconds"], .03)
        report["conditions"]["comparison"] = {"baseline": "full", "candidates": ["fast"]}
        report["results"] = report["results"][:1]
        self.assertEqual(compare_reports(report, report).rows[0]["status"], "measured")
        selected = deepcopy(report)
        selected["conditions"]["comparison"]["selected"] = ["full"]
        self.assertTrue(compare_reports(report, selected).passed)
        selected["conditions"]["comparison"]["selected"] = ["fast"]
        with self.assertRaises(ValueError):
            compare_reports(selected, selected)
        with self.assertRaises(ValueError):
            compare_reports(report, dict(report, mode="accuracy"))
        with self.assertRaises(ValueError):
            compare_reports(_report(), report)

    def test_adaptive_sampling_compares_policy_and_reports_actual_counts(self):
        baseline = dict(_report(), profile="stable", measurement={"min_seconds": .0029, "rounds": 1})
        for row in baseline["results"][:2]:
            row["rounds"] = [{"samples": 3, "converged": True}]
        current = deepcopy(baseline)
        current["results"][1]["seconds"] = [.0004, .0012, .0011, .0013]
        current["results"][1]["rounds"] = [{"samples": 4, "converged": False}]
        compared = compare_reports(baseline, current, max_regression_percent=15)
        fast = compared.rows[1]
        self.assertEqual((fast["baseline_samples"], fast["current_samples"]), (3, 4))
        self.assertEqual(fast["change_percent"], 15)
        self.assertIn("warmup cap reached", compared.format_text())
        self.assertTrue(fast["warmup_warning"])
        self.assertTrue(compared.passed)
        current["measurement"]["min_seconds"] = .2
        with self.assertRaisesRegex(ValueError, "measurement"):
            compare_reports(baseline, current)
        current["measurement"]["min_seconds"] = .0029
        current["results"][1]["seconds"].clear()
        with self.assertRaisesRegex(ValueError, "timing samples"):
            compare_reports(baseline, current)

    def test_reports_must_describe_the_same_work_and_environment(self):
        first = _report()
        first["conditions"].update(backend="gloo", group_size=2, ranks=[0, 1], sample_duration="maximum")
        for field, value in (("timing_scope", "launch only"), ("profile", "stable"),
                             ("warmup", 0), ("measurement", {"policy": "other"}), ("variable", "dtype")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_reports(first, {**first, field: value})
        for key, value in (("backend", "nccl"), ("ranks", [1, 0]), ("group_size", 3), ("seed", 99),
                           ("shape", [2, 8]), ("sample_duration", "average"), ("seed", True)):
            other = deepcopy(first)
            other["conditions"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare_reports(first, other)
        for key, value in (("device", "cuda:0"), ("device_name", "x86"), ("platform", "different"),
                           ("torch_version", "next"), ("torch_num_threads", 2), ("cuda_version", "12.4"),
                           ("parallel_signature", "other"), ("cache_dtype", "float16"),
                           ("fused_cpu_kernel_available", True),
                           ("dependency_versions", {"native": "2.0"}), ("float32_matmul_precision", "high")):
            other = deepcopy(first)
            other["results"][1]["metadata"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                compare_reports(first, other)

    def test_declared_metadata_must_match_but_runtime_observations_can_change(self):
        first = _report()
        first["results"][1]["metadata"].update(
            settings={"tile": 4}, environment={"runtime": "v1"}, cache_hits=1, graph_ready=False)
        other = deepcopy(first)
        metadata = other["results"][1]["metadata"]
        metadata.update(cache_hits=8, graph_ready=True)
        self.assertTrue(compare_reports(first, other).passed)
        for section, change in (("settings", {"tile": 8}), ("environment", {"runtime": "v2"})):
            changed = deepcopy(other)
            changed["results"][1]["metadata"][section].update(change)
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, section):
                compare_reports(first, changed)

    def test_python_cpu_timings_require_matching_interpreter_and_host(self):
        first = _python_report()
        self.assertTrue(compare_reports(first, json.loads(json.dumps(first))).passed)
        with self.assertRaisesRegex(ValueError, "environment"):
            compare_reports(first, _report())
        for key in ("python_version", "device_name", "platform"):
            other = deepcopy(first)
            metadata = other["results"][1]["metadata"]
            metadata[key] = "different"
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                compare_reports(first, other)
            del metadata[key]
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, key):
                compare_reports(other, other)

    def test_python_runtime_must_be_explicit_and_cannot_mask_torch_evidence(self):
        for declaration in ({}, {"runtime": "torch"}, {"runtime": None}, []):
            report = _python_report()
            report["results"][1]["metadata"]["environment"] = declaration
            with self.subTest(environment=declaration), self.assertRaises(ValueError):
                compare_reports(report, report)
        report = _python_report()
        report["conditions"]["device"] = "cuda"
        for result in report["results"][:2]:
            result["metadata"]["device"] = "cuda:0"
        with self.assertRaises(ValueError):
            compare_reports(report, report)
        for key in ("torch_version", "torch_num_threads", "float32_matmul_precision", "cuda_version"):
            report = _python_report()
            for source in (report["conditions"], report["results"][1]["metadata"]):
                source[key] = None
                with self.subTest(field=key), self.assertRaises(ValueError):
                    compare_reports(report, report)
                del source[key]

    def test_incomplete_torch_reports_cannot_fall_back_to_python(self):
        for key in ("torch_version", "torch_num_threads", "float32_matmul_precision"):
            report = _report()
            metadata = report["results"][1]["metadata"]
            metadata["python_version"] = "3.11"
            del metadata[key]
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, key):
                compare_reports(report, report)
            metadata["environment"] = {"runtime": "python"}
            with self.subTest(conflict=key), self.assertRaises(ValueError):
                compare_reports(report, report)

    def test_legacy_flat_metadata_cannot_override_declared_fields(self):
        for section, key in (("settings", "foreach"), ("settings", "fused"),
                             ("environment", "fused_cpu_kernel_available")):
            with self.subTest(key=key):
                legacy = _report()
                legacy["results"][1]["metadata"].update({key: False, section: {"other": 1}})
                mixed = deepcopy(legacy)
                metadata = mixed["results"][1]["metadata"]
                metadata[section][key] = False
                snapshot = deepcopy(legacy)
                self.assertTrue(compare_reports(legacy, mixed).passed)
                self.assertEqual(legacy, snapshot)
                for conflicting in (True, 0):
                    metadata[key] = conflicting
                    with self.assertRaisesRegex(ValueError, f"Conflicting.*{key}"):
                        compare_reports(mixed, mixed)
                metadata[section] = []
                with self.assertRaisesRegex(ValueError, section):
                    compare_reports(mixed, mixed)

    def test_failed_missing_duplicate_and_excluded_rows_never_pass(self):
        first = _suite()
        for change in (lambda suite: suite.update(passed=False),
                       lambda suite: suite["reports"].pop(),
                       lambda suite: suite["reports"].append(suite["reports"][0]),
                       lambda suite: suite["reports"][0].update(label="other"),
                       lambda suite: suite["reports"][0]["results"].pop()):
            other = deepcopy(first)
            change(other)
            with self.assertRaises(ValueError):
                compare_reports(first, other)
        for update in ({"status": "mismatch"}, {"status": "not_run"}, {"status": "measured"},
                       {"status": "not_applicable", "seconds": []}, {"candidate": "full"},
                       {"checks": [{"passed": False}]}, {"checks": []}, {"metadata": {}},
                       {"seconds": []}, {"seconds": [.1]}, {"seconds": [.1, .2, 0]},
                       {"seconds": [.1, .2, -1]}, {"seconds": [.1, .2, True]},
                       {"seconds": [.1, .2, float("inf")]}):
            other = _report()
            other["results"][1].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                compare_reports(_report(), other)
        report = _report()
        report["results"].pop(1)
        with self.assertRaisesRegex(ValueError, "No timed candidate"):
            compare_reports(report, report)

    def test_common_fixed_work_must_match_even_when_conditions_are_identical(self):
        baseline = _report()
        actual = deepcopy(baseline)
        metric = dict(name="throughput", unit="tokens/s", definition="tokens per step", amount=256)
        actual["results"][1]["metrics"].append(metric)
        self.assertTrue(compare_reports(baseline, actual).passed)
        baseline["results"][1]["metrics"].append(dict(metric, amount=512))
        with self.assertRaisesRegex(ValueError, "declared work"):
            compare_reports(baseline, actual)

    def test_rejects_truncated_rounds_or_fixed_repeat_profiles(self):
        stable = dict(_report(), profile="stable", measurement={"rounds": 2, "min_seconds": 0})
        stable["results"][0]["rounds"] = [{"samples": 3, "converged": True}, {"samples": 3, "converged": True}]
        extra = dict(_report(), profile="stable", measurement={"rounds": 1, "min_seconds": 0})
        extra["results"][0]["rounds"] = [{"samples": 4, "converged": True}]
        extra["results"][0]["seconds"].append(.001)
        quick = dict(_report(), profile="quick", measurement={"resources": True})
        quick["results"][1]["seconds"].pop()
        for report in (stable, quick, extra):
            with self.assertRaisesRegex(ValueError, "timing samples"):
                compare_reports(report, report)

    def test_cli_exit_status_tracks_threshold_and_invalid_environment(self):
        with TemporaryDirectory() as directory:
            baseline = Path(directory) / "before.json"
            current = Path(directory) / "after.json"
            baseline.write_text(json.dumps(_report()), encoding="utf-8")
            document = _report()
            document["results"][1]["seconds"] = [.002] * 3
            current.write_text(json.dumps(document), encoding="utf-8")
            command = ["compare", str(baseline), str(current)]
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(command), 0)
            self.assertIn("+100%", output.getvalue())
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(command + ["--max-regression-percent", "5", "--format", "json"]), 1)
            self.assertFalse(json.loads(output.getvalue())["passed"])
            document["conditions"]["seed"] += 1
            current.write_text(json.dumps(document), encoding="utf-8")
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main(command), 1)
            self.assertIn("Unmatched", errors.getvalue())

    def test_untrusted_json_and_invalid_limits(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            for data in ('{"schema_version": 1, "schema_version": 1}', '{"x": NaN}', "not JSON"):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    compare_reports(str(path), _report())
        for limit in (-1, False, "1", float("nan"), float("inf")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                compare_reports(_report(), _report(), max_regression_percent=limit)
