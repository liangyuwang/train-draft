"""Profile aggregation/persistence invariants with explicit synthetic test data."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from tierweave.core import Lane, Task, TaskGraph, TaskValue
from tierweave.benchmarking import (
    MeasurementSource,
    ProfileBinding,
    ProfileDatabase,
    ProfileKey,
    TensorSignature,
)
from tierweave.runtime import Executor, ThreadBackend


class ProfileDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.key = ProfileKey("block.forward", (TensorSignature((2, 8, 16), "bfloat16"),),
                              (("device", "test-device"), ("mode", "recompute")))

    def database(self) -> ProfileDatabase:
        database = ProfileDatabase(ewma_alpha=.5)
        database.record(self.key, seconds=2, source=MeasurementSource.CUDA_EVENT, peak_bytes=10)
        database.record(self.key, seconds=4, source=MeasurementSource.CUDA_EVENT, peak_bytes=30)
        return database

    def test_ewma_mean_range_and_peak_aggregation(self) -> None:
        database = self.database()
        stats = database.record(self.key, seconds=8, source=MeasurementSource.CUDA_EVENT,
                                peak_bytes=20)
        self.assertEqual(stats.samples, 3)
        self.assertEqual(stats.ewma_seconds, 5.5)
        self.assertAlmostEqual(stats.mean_seconds, 14 / 3)
        self.assertEqual((stats.min_seconds, stats.max_seconds), (2, 8))
        self.assertEqual(stats.peak_bytes_max, 30)
        self.assertEqual(stats.peak_samples, 3)

    def test_shape_dtype_and_attributes_distinguish_profiles(self) -> None:
        database = self.database()
        keys = [
            ProfileKey("block.forward", (TensorSignature((2, 8, 32), "bfloat16"),)),
            ProfileKey("block.forward", (TensorSignature((2, 8, 16), "float32"),)),
            ProfileKey("block.backward", self.key.inputs, self.key.attributes),
        ]
        for key in keys:
            with self.assertRaises(KeyError):
                database.estimate(key, source=MeasurementSource.CUDA_EVENT)
        reordered = ProfileKey(self.key.operation, self.key.inputs, tuple(reversed(self.key.attributes)))
        self.assertEqual(database.estimate(reordered, source=MeasurementSource.CUDA_EVENT).samples, 2)

    def test_sources_do_not_mix(self) -> None:
        database = self.database()
        database.record(self.key, seconds=100, source=MeasurementSource.HOST_OBSERVED)
        self.assertEqual(len(database), 2)
        self.assertEqual(database.estimate(self.key, source=MeasurementSource.CUDA_EVENT).ewma_seconds, 3)
        self.assertEqual(database.estimate(self.key, source=MeasurementSource.HOST_OBSERVED).ewma_seconds,
                         100)

    def test_missing_memory_is_not_zero_and_peak_is_conservative(self) -> None:
        database = ProfileDatabase()
        stats = database.record(self.key, seconds=0, source=MeasurementSource.CPU_WALL)
        self.assertIsNone(stats.peak_bytes_max)
        self.assertEqual(stats.peak_samples, 0)
        database.record(self.key, seconds=1, source=MeasurementSource.CPU_WALL, peak_bytes=12)
        stats = database.record(self.key, seconds=2, source=MeasurementSource.CPU_WALL)
        self.assertEqual(stats.peak_bytes_max, 12)
        self.assertEqual(stats.peak_samples, 1)

    def test_invalid_measurements_do_not_modify_database(self) -> None:
        database = self.database()
        original = database.to_dict()
        for seconds in (-1, float("nan"), float("inf"), True, "1"):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                database.record(self.key, seconds=seconds, source=MeasurementSource.CUDA_EVENT)
        for peak in (-1, .5, True):
            with self.subTest(peak=peak), self.assertRaises(ValueError):
                database.record(self.key, seconds=1, source=MeasurementSource.CUDA_EVENT,
                                peak_bytes=peak)
        self.assertEqual(database.to_dict(), original)

    def test_invalid_signature_and_alpha(self) -> None:
        for alpha in (0, 2, float("nan"), True):
            with self.assertRaises(ValueError):
                ProfileDatabase(ewma_alpha=alpha)
        with self.assertRaises(ValueError):
            TensorSignature((-1, 2), "float32")
        with self.assertRaises(ValueError):
            TensorSignature((True,), "float32")
        with self.assertRaises(ValueError):
            ProfileKey("x", attributes=(("same", "a"), ("same", "b")))
        with self.assertRaises(ValueError):
            ProfileKey("")
        self.assertEqual(TensorSignature((), "float32").shape, ())

    def test_attach_estimates_returns_new_graph_without_changing_contract(self) -> None:
        graph = TaskGraph()
        action = lambda context: None
        original = Task("work", Lane.COMPUTE, action, priority=4, estimated_seconds=9,
                        resources={"workspace": 16})
        graph.add(original)
        graph.add(Task("consumer", Lane.CPU, action, ("work",), estimated_seconds=2))
        database = self.database()
        updated = database.attach_estimates(graph, {"work": self.key}, source=MeasurementSource.CUDA_EVENT)
        self.assertIsNot(updated, graph)
        self.assertEqual(updated.tasks["work"].estimated_seconds, 3)
        self.assertEqual(graph.tasks["work"].estimated_seconds, 9)
        self.assertIs(updated.tasks["work"].action, action)
        self.assertEqual(updated.tasks["work"].resources, original.resources)
        self.assertEqual(updated.tasks["work"].priority, original.priority)
        self.assertIs(updated.tasks["consumer"], graph.tasks["consumer"])
        self.assertEqual(updated.critical_paths()["work"], 5)

    def test_attach_estimates_preserves_execution_bindings_and_task_values(self) -> None:
        graph = TaskGraph()
        graph.add(Task("source", Lane.CPU, lambda ctx: ctx.bindings))
        graph.add(Task("batch", Lane.CPU, TaskValue("source", item=0), ("source",)))
        batch = object()
        bound = graph.bind((batch,))
        database = ProfileDatabase()
        database.record(self.key, seconds=0.25, source=MeasurementSource.CPU_WALL)

        updated = database.attach_estimates(bound, {"source": self.key}, source=MeasurementSource.CPU_WALL)

        self.assertIs(updated.execution_bindings, bound.execution_bindings)
        with self.assertRaisesRegex(ValueError, "already bound"):
            updated.bind((object(),))
        self.assertIn("batch", updated.execution_plan().task_values)
        self.assertEqual(updated.critical_paths()["source"], 0.25)
        self.assertEqual(bound.critical_paths()["source"], 0)
        with ThreadBackend() as backend:
            result = Executor(backend).run(updated, outputs=("batch",))
        self.assertIs(result.outputs["batch"], batch)

    def test_attach_estimates_preserves_negotiated_serial_communication(self) -> None:
        graph = TaskGraph(communication_concurrency=False)
        for ordinal, queue in enumerate(("left", "right")):
            graph.add(Task(queue, Lane.COMM, lambda context: None,
                           communication_order=ordinal, communication_queue=queue))
        graph.fused_certificate = graph.execution_signature()
        updated = self.database().attach_estimates(
            graph, {"left": self.key}, source=MeasurementSource.CUDA_EVENT)
        self.assertFalse(updated.communication_concurrency)
        self.assertEqual(updated.tasks["right"].communication_queue, "right")
        self.assertIn("left", updated.effective_dependencies()["right"])
        self.assertIsNone(updated.fused_certificate)

    def test_attach_requires_an_existing_explicit_source_and_task(self) -> None:
        graph = TaskGraph()
        graph.add(Task("work", Lane.CPU, lambda context: None))
        database = self.database()
        with self.assertRaisesRegex(ValueError, "explicit measurement source"):
            database.attach_estimates(graph, {"work": self.key})
        with self.assertRaisesRegex(ValueError, "unknown tasks"):
            database.attach_estimates(graph, {"missing": self.key}, source=MeasurementSource.CUDA_EVENT)
        with self.assertRaises(KeyError):
            database.attach_estimates(graph, {"work": self.key}, source=MeasurementSource.CPU_WALL)
        binding = ProfileBinding(self.key, MeasurementSource.CUDA_EVENT)
        updated = database.attach_estimates(graph, {"work": binding})
        self.assertEqual(updated.tasks["work"].estimated_seconds, 3)

    def test_host_spans_need_deliberate_opt_in(self) -> None:
        graph = TaskGraph()
        graph.add(Task("work", Lane.COMPUTE, lambda context: None))
        database = self.database()
        database.record(self.key, seconds=100, source=MeasurementSource.HOST_OBSERVED)
        with self.assertRaisesRegex(ValueError, "not device service times"):
            database.attach_estimates(graph, {"work": self.key}, source=MeasurementSource.HOST_OBSERVED)
        updated = database.attach_estimates(graph, {"work": self.key},
                                            source=MeasurementSource.HOST_OBSERVED,
                                            allow_host_observed=True)
        self.assertEqual(updated.tasks["work"].estimated_seconds, 100)

    def test_json_roundtrip_retains_statistics_and_sources(self) -> None:
        database = self.database()
        database.record(self.key, seconds=7, source=MeasurementSource.CPU_WALL)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            database.save(path)
            restored = ProfileDatabase.load(path)
            self.assertEqual(restored.to_dict(), database.to_dict())
            restored.record(self.key, seconds=8, source=MeasurementSource.CUDA_EVENT)
            self.assertEqual(restored.estimate(self.key, source=MeasurementSource.CUDA_EVENT).ewma_seconds,
                             5.5)
            restored.save(path)
            self.assertEqual(len(list(Path(directory).iterdir())), 1)

    def test_strict_schema_rejects_unknown_duplicate_and_inconsistent_fields(self) -> None:
        valid = self.database().to_dict()
        mutations = []
        unknown = copy.deepcopy(valid)
        unknown["surprise"] = True
        mutations.append(unknown)
        version = copy.deepcopy(valid)
        version["schema_version"] = 999
        mutations.append(version)
        duplicate = copy.deepcopy(valid)
        duplicate["profiles"].append(copy.deepcopy(duplicate["profiles"][0]))
        mutations.append(duplicate)
        wrong_source = copy.deepcopy(valid)
        wrong_source["profiles"][0]["source"] = "guess"
        mutations.append(wrong_source)
        bad_range = copy.deepcopy(valid)
        bad_range["profiles"][0]["seconds"]["mean"] = 100
        mutations.append(bad_range)
        bad_count = copy.deepcopy(valid)
        bad_count["profiles"][0]["samples"] = True
        mutations.append(bad_count)
        bad_peak = copy.deepcopy(valid)
        bad_peak["profiles"][0]["peak_bytes"]["samples"] = 0
        mutations.append(bad_peak)
        nan = copy.deepcopy(valid)
        nan["profiles"][0]["seconds"]["min"] = float("nan")
        mutations.append(nan)
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                ProfileDatabase.from_dict(mutation)

    def test_load_rejects_duplicate_json_fields_and_nonfinite_constants(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
                ProfileDatabase.load(path)
            path.write_text('{"ewma_alpha":NaN}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonfinite JSON constant"):
                ProfileDatabase.load(path)


if __name__ == "__main__":
    unittest.main()
