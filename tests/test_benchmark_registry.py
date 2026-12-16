"""Exercise a caller-owned benchmark suite with only the public API and stdlib."""
from contextlib import contextmanager, suppress
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkNotApplicable, BenchmarkRegistry, BenchmarkUnavailable,
    PreparedBenchmark, run_manifest,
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

    def test_optional_overrides_are_scoped_to_the_declaring_workload(self):
        entry = dict(NAMED, parameters={"dtype": "float32"})
        other = dict(entry, name="other", workload="other.sum")
        manifest = {"schema_version": 1, "benchmarks": [entry, other]}
        optional = {"reference_dtype": str, "performance_baseline": str}
        self.registry.register("other.sum", sum_case, candidates=["reverse"], optional_parameters=optional)
        for key, value in (("reference_dtype", "float64"), ("performance_baseline", "reverse")):
            patch = {"parameters": {key: value}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "existing settings"):
                self.registry.resolve(manifest, name="order", overrides=patch)
            point, = self.registry.resolve(manifest, name="other", overrides=patch)
            self.assertEqual(point.definition.parameters[key], value)
            with self.assertRaisesRegex(ValueError, "preserve the types"):
                self.registry.resolve(manifest, name="other", overrides={"parameters": {key: True}})
        self.assertEqual(entry["parameters"], {"dtype": "float32"})

    def test_named_overrides_merge_existing_settings_for_one_run(self):
        suite = run_manifest(self.path, registry=self.registry, name="blocks", seeds=[3],
                             overrides={"parameters": {"count": 2}, "variable": {"size": [1, 3]}})
        report, = suite.reports
        self.assertEqual(report.conditions["parameters"], {"count": 2, "step": 2})
        self.assertEqual(report.results[1].checks[0].metrics["actual"], 11)
        points = self.registry.resolve(self.path, name="blocks")
        self.assertEqual([p.value for p in points], [4, 2])
        self.assertEqual(points[0].definition.parameters, NAMED["parameters"])

    def test_memory_manifest_uses_the_same_schema_and_isolated_settings_as_a_file(self):
        document = json.loads(self.path.read_text(encoding="utf-8"))
        points = self.registry.resolve(document)
        self.assertEqual(points, self.registry.resolve(self.path))
        report, = run_manifest(document, registry=self.registry, name="blocks", verify_timed=True,
                               overrides={"parameters": {"count": 2}, "variable": {"size": [1, 3]}}).reports
        self.assertEqual(report.conditions["parameters"], {"count": 2, "step": 2})
        self.assertEqual(document["benchmarks"], [NAMED, SWEEP])
        document["benchmarks"][0]["parameters"]["step"] = 8
        document["benchmarks"][1]["fixed"]["offset"] = 9
        self.assertEqual(points[0].definition.parameters["step"], 2)
        self.assertEqual(points[1].definition.fixed["offset"], 3)

    def test_invalid_memory_manifest_rejects_every_entry_before_selection(self):
        for item in (NAMED, {**SWEEP, "unexpected": False}, {**SWEEP, "parameters": {"count": 3.0}},
                     {**SWEEP, "variable": {"size": (1, 2)}}, {**SWEEP, "workload": "unknown"}):
            document = {"schema_version": 1, "benchmarks": [NAMED, item]}
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.registry.resolve(document, name="order")

    def test_workload_filter_keeps_sweep_order_and_only_builds_selected_points_once(self):
        sweep = {**SWEEP, "workload": "integer.blocks"}
        self.path.write_text(json.dumps({"schema_version": 1, "benchmarks": [NAMED, sweep]}), encoding="utf-8")
        registry = BenchmarkRegistry()
        registry.register("integer.sum", lambda *args, **kw: self.fail("Built excluded case"), candidates=["reverse"])
        registry.register("integer.blocks", sum_case)
        suite = run_manifest(self.path, registry=registry, workloads=iter(["integer.blocks"] * 2), seeds=[2, 7])
        self.assertEqual([(r.conditions["seed"], r.conditions["comparison"]["candidate"]["size"])
                          for r in suite.reports], [(2, 4), (2, 2), (7, 4), (7, 2)])
        with self.assertRaisesRegex(ValueError, "No matching workloads.*order"):
            registry.resolve(self.path, name="order", workloads=["integer.blocks"])

    def test_invalid_or_unmatched_workload_filter_does_not_run_the_full_suite(self):
        self.registry.register("integer.other", sum_case)
        for workloads, error, message in (("integer.sum", TypeError, "iterable"),
                                          ([], ValueError, "nonempty"),
                                          ([1], ValueError, "identifier"),
                                          (["integer.sum", "missing"], ValueError, "Unknown workloads.*missing"),
                                          (["integer.other"], ValueError, "No matching workloads")):
            with self.subTest(workloads=workloads), self.assertRaisesRegex(error, message):
                run_manifest(self.path, registry=self.registry, workloads=workloads)

    def test_factory_exclusions_preserve_other_points_and_declared_comparisons(self):
        def factory(point, *, seed, device):
            if seed == 2 and point.value is None:
                raise BenchmarkUnavailable("no backend")

            @contextmanager
            def open_case():
                if seed == 7 and point.value == 4:
                    raise BenchmarkNotApplicable("unsupported block size")
                yield sum_case(point, seed=seed, device=device)

            return open_case()

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, candidates=["serial", "reverse"])
        suite = run_manifest(self.path, registry=registry, seeds=[2, 7], device="host",
                             warmup=0, repeats=1, verify_timed=True)
        data = json.loads(json.dumps(suite.to_dict(), allow_nan=False))
        self.assertFalse(data["passed"])
        rows = data["reports"]
        self.assertEqual([(r["conditions"]["seed"], r["label"]) for r in rows],
                         [(seed, p.label) for seed in (2, 7) for p in registry.resolve(self.path)])
        self.assertEqual([r["results"][0]["status"] for r in rows],
                         ["unavailable", "reference", "reference", "reference", "not_applicable", "reference"])
        for row, completed, reason in ((rows[0], rows[3], "no backend"),
                                       (rows[4], rows[1], "unsupported block size")):
            info = row["conditions"]
            self.assertEqual((info["device"], info["parameters"]), ("host", NAMED["parameters"]))
            self.assertTrue(info["verify_timed"])
            self.assertEqual(info["comparison"], completed["conditions"]["comparison"])
            self.assertEqual(completed["results"][1]["status"], "passed")
            ref, candidate = row["results"]
            self.assertEqual(ref["reason"], reason)
            self.assertIn(reason, suite.format_text())
            self.assertEqual(candidate["status"], "not_run")
            for result in (ref, candidate):
                self.assertEqual(result["seconds"], [])
                self.assertIsNone(result["median_speedup"])

    def test_factory_exclusions_require_valid_trials_and_a_reason(self):
        def factory(point, *, seed, device):
            raise BenchmarkUnavailable(" ")

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, candidates=["reverse"])
        for options, error, message in (({"warmup": -1}, ValueError, "warmup"),
                                        ({"repeats": 0}, ValueError, "repeats"),
                                        ({"verify_timed": 1}, TypeError, "verify_timed"),
                                        ({}, ValueError, "exclusion reason")):
            with self.subTest(options=options), self.assertRaisesRegex(error, message):
                run_manifest(self.path, registry=registry, name="order", **options)

    def test_workload_execution_and_cleanup_exclusions_propagate(self):
        def compare(expected, actual):
            raise BenchmarkUnavailable("comparison")

        @contextmanager
        def factory(point, *, seed, device):
            case = sum_case(point, seed=seed, device=device)
            if seed == 1:
                yield replace(case, compare=compare)
            elif seed == 2:
                yield case
                raise BenchmarkNotApplicable("cleanup")
            else:
                with suppress(BenchmarkUnavailable):
                    yield replace(case, compare=compare)

        registry = BenchmarkRegistry()
        registry.register("integer.sum", factory, candidates=["reverse"])
        for seed, error, message in ((1, BenchmarkUnavailable, "comparison"),
                                     (2, BenchmarkNotApplicable, "cleanup"),
                                     (3, RuntimeError, "suppressed an execution error")):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                run_manifest(self.path, registry=registry, seeds=[seed], name="order")

    def test_rejects_duplicate_seeds_before_building_the_suite(self):
        with self.assertRaisesRegex(ValueError, "unique benchmark seeds"):
            run_manifest(self.path, registry=self.registry, seeds=iter([0, 2, 0]))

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
        registry.register("other", factory, candidates=["reverse"])
        self.path.write_text(json.dumps({"schema_version": 1, "benchmarks": [{**NAMED, "workload": "other"}, SWEEP]}),
                             encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "blocks.*unsupported size"):
            run_manifest(self.path, registry=registry, workloads=["other"])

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
