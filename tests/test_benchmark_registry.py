"""Exercise a caller-owned benchmark suite with only the public API and stdlib."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkRegistry, PreparedBenchmark, run_manifest,
)


NAMED = {
    "name": "order", "workload": "integer.sum", "parameters": {"count": 5, "step": 2},
    "baseline": "serial", "candidates": "registered",
}
SWEEP = {
    "name": "blocks", "workload": "integer.sum", "parameters": NAMED["parameters"],
    "baseline": {"size": 1}, "fixed": {"offset": 3}, "variable": {"size": [4, 1, 2]},
}


def sum_case(point, *, seed, device):
    params = point.definition.parameters
    values = [seed + i * params["step"] for i in range(params["count"])]

    @contextmanager
    def prepare(name):
        def run():
            if name == "reverse":
                return sum(reversed(values))
            if name == "wrong":
                return sum(values) + 1
            if point.definition.variable:
                baseline, candidate = point.settings()
                settings = baseline if name == "serial" else candidate
                size = settings["size"]
                return settings["offset"] + sum(
                    sum(values[i:i + size]) for i in range(0, len(values), size))
            return sum(values)

        def validate(value):
            if type(value) is not int:
                raise ValueError("Expected an integer sum")

        yield PreparedBenchmark(run, validate_sample=validate)

    def compare(expected, actual):
        return [AccuracyCheck("sum", expected == actual, "exact", {"actual": actual})]

    return BenchmarkCase("sum", "serial", "blocked", {"backend": device}, "integer sum",
                         prepare, compare, compare_reference=compare)


class BenchmarkRegistryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "benchmark.json"
        self.path.write_text(json.dumps({"schema_version": 1, "benchmarks": [NAMED, SWEEP]}),
                             encoding="utf-8")
        self.registry = BenchmarkRegistry()
        self.registry.register("integer.sum", sum_case, candidates=["serial", "reverse"])

    def test_named_and_sweep_reports_in_seed_order(self):
        suite = run_manifest(self.path, registry=self.registry, seeds=iter([2, 7]),
                             device="host", warmup=0, repeats=2, verify_timed=True)
        data = json.loads(json.dumps(suite.to_dict(), allow_nan=False))
        self.assertTrue(data["passed"])
        self.assertIn("order  seed 7", suite.format_text())
        reports = data["reports"]
        self.assertEqual(len(reports), 6)
        for seed, group in ((2, reports[:3]), (7, reports[3:])):
            for report, size in zip(group, (None, 4, 2)):
                info = report["conditions"]
                self.assertEqual((info["seed"], info["backend"]), (seed, "host"))
                self.assertTrue(info["verify_timed"])
                ref, candidate = report["results"]
                self.assertEqual((ref["status"], candidate["status"]), ("reference", "passed"))
                self.assertEqual(len(candidate["seconds"]), 2)
                actual = candidate["checks"][0]["metrics"]["actual"]
                self.assertEqual(actual, seed * 5 + 20 + (3 if size else 0))
                if size:
                    self.assertEqual(info["comparison"], {
                        "variable": "size", "reference": {"offset": 3, "size": 1},
                        "candidate": {"offset": 3, "size": size}})
                else:
                    self.assertEqual(candidate["candidate"], "reverse")

    def test_named_overrides_merge_existing_settings_for_one_run(self):
        suite = run_manifest(self.path, registry=self.registry, name="blocks", seeds=[3],
                             overrides={"parameters": {"count": 2}, "variable": {"size": [1, 3]}})
        report, = suite.reports
        self.assertEqual(report.conditions["parameters"], {"count": 2, "step": 2})
        self.assertEqual(report.results[1].checks[0].metrics["actual"], 11)
        points = self.registry.resolve(self.path, name="blocks")
        self.assertEqual([p.value for p in points], [4, 2])
        self.assertEqual(points[0].definition.parameters, NAMED["parameters"])

    def test_override_rejects_ambiguous_or_unknown_fields(self):
        for patch in ({"name": "new"}, {"workload": "new"}, {"extra": 1},
                      {"parameters": {"count": True}}, {"fixed": {"offset": "3"}},
                      {"parameters": {"typo": 2}}, {"variable": {"width": [1, 2]}},
                      '{"parameters": {"step": 1, "step": 2}}', '{"fixed": {"offset": 1, "offset": 2}}'):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.registry.resolve(self.path, name="blocks", overrides=patch)
        with self.assertRaisesRegex(ValueError, "name"):
            self.registry.resolve(self.path, overrides={"parameters": {"count": 2}})

    def test_registries_are_isolated_and_failures_remain_in_reports(self):
        other = BenchmarkRegistry()
        with self.assertRaisesRegex(ValueError, "Unknown workload.*integer.sum"):
            run_manifest(self.path, registry=other)
        other.register("integer.sum", sum_case, candidates=["wrong", "reverse"])
        with self.assertRaisesRegex(ValueError, "Duplicate workload"):
            other.register("integer.sum", sum_case)
        suite = run_manifest(self.path, registry=other, name="order", repeats=2)
        self.assertFalse(suite.passed)
        ref, wrong, good = suite.to_dict()["reports"][0]["results"]
        self.assertEqual([r["status"] for r in (ref, wrong, good)], ["reference", "mismatch", "passed"])
        self.assertEqual(len(wrong["seconds"]), 2)
        self.assertIsNone(wrong["median_speedup"])
        self.assertIn("Failed check  sum", suite.format_text())
        with self.assertRaisesRegex(ValueError, "candidates"):
            self.registry.resolve(self.path, name="order", overrides={"candidates": ["wrong"]})

    def test_validate_all_points_before_building_even_when_filtered(self):
        def factory(point, *, seed, device):
            self.fail(f"Built {point.label} before completing validation")

        def validate(point):
            if point.value == 2:
                raise ValueError("unsupported size")

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, validate=validate, candidates=["reverse"])
        with self.assertRaisesRegex(ValueError, "blocks.*unsupported size"):
            run_manifest(self.path, registry=registry, name="order")

    def test_a_sweep_cannot_silently_drop_the_candidate(self):
        def factory(point, *, seed, device):
            return replace(sum_case(point, seed=seed, device=device), variable="serial")

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, candidates=["reverse"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            run_manifest(self.path, registry=registry, name="blocks")

    def test_factory_releases_resources_on_success_and_baseline_error(self):
        closed = []

        @contextmanager
        def factory(point, *, seed, device):
            try:
                yield sum_case(point, seed=seed, device=device)
            finally:
                closed.append(seed)

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, candidates=["reverse"])
        run_manifest(self.path, registry=registry, name="order", seeds=[1, 2])
        with self.assertRaisesRegex(ValueError, "baseline.*serial"):
            run_manifest(self.path, registry=registry, name="order", seeds=[3],
                         overrides='{"baseline": "other"}')
        self.assertEqual(closed, [1, 2, 3])
