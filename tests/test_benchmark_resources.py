"""Separate resource observations record scoped bytes without timing or a reference snapshot."""
from contextlib import contextmanager
from functools import partial
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkUnavailable, Measurement, PreparedBenchmark, format_report, get_benchmark,
    run_benchmark,
)
from tierweave.benchmarking.resources import measure_resources


def _cuda_torch(current=3):
    def device(kind, index):
        target = MagicMock(type=kind, index=index)
        target.__str__.return_value = f"{kind}:{index}"
        return target

    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 4
    cuda.current_device.return_value = current
    return SimpleNamespace(cuda=cuda, device=Mock(side_effect=device))


class ResourceTests(unittest.TestCase):
    def test_resource_pass_uses_the_same_factory_as_timing(self):
        @contextmanager
        def prepare(name, *, pool=1024):
            yield PreparedBenchmark(lambda: 1, validate_sample=lambda value: None, metadata={"pool_bytes": pool},
                                    resource_bytes=lambda: {"declared": {"pool": pool}})

        def compare(left, right):
            return [AccuracyCheck("output", left == right, "exact", {})]

        for mode, verify in (("both", True), ("both", False), ("performance", False)):
            for timing in (None, partial(prepare, pool=64)):
                with self.subTest(mode=mode, verify=verify, separate=timing is not None):
                    case = BenchmarkCase("case", "base", "impl", {}, "step", prepare, compare, compare,
                                         prepare_timing=timing)
                    report = run_benchmark(case, ["a"], mode=mode, verify_timed=verify, warmup=0, repeats=1,
                                           measurement=Measurement(resources=True))
                    self.assertTrue(report.passed)
                    expected = 64 if timing and not verify else 1024
                    for row in report.results:
                        self.assertEqual(row.metadata["pool_bytes"], expected)
                        self.assertEqual(row.resources["declared"]["pool"], expected)

    def test_resource_pass_rejects_changed_settings_but_allows_new_observations(self):
        def measure(tile):
            records = iter([{"settings": {"tile": 4}, "cache_hits": 0},
                            {"settings": {"tile": tile}, "cache_hits": 3}])

            @contextmanager
            def prepare(name):
                yield PreparedBenchmark(lambda: 1, metadata=next(records),
                                        resource_bytes=lambda: {"observed": {"output": 4}})

            case = BenchmarkCase("case", "base", "impl", {}, "step", prepare, self.fail)
            return run_benchmark(case, ["a"], mode="performance", warmup=0, repeats=1,
                                 measurement=Measurement(resources=True))

        row, = measure(4).results
        self.assertEqual(row.metadata["cache_hits"], 0)
        self.assertEqual(row.resources["observed"], {"output": 4})
        with self.assertRaisesRegex(ValueError, "conditions changed"):
            measure(8)

    def test_probes_require_opt_in_and_follow_all_timing_rounds(self):
        visits = []

        @contextmanager
        def prepare(name):
            def sizes():
                visits.append("observe " + name)
                return {"observed": {"output": 16}}

            visits.append("open " + name)
            yield PreparedBenchmark(lambda: 1, resource_bytes=sizes, snapshot=Mock(side_effect=AssertionError))

        case = BenchmarkCase("case", "base", "impl", {}, "step", prepare, self.fail)
        run_benchmark(case, ["a"], mode="performance")
        self.assertEqual(visits, ["open a"])
        visits.clear()
        report = run_benchmark(case, ["a", "b"], mode="performance", repeats=1,
                               measurement=Measurement(resources=True))
        self.assertEqual(visits, ["open a", "open b", "open a", "observe a", "open b", "observe b"])
        self.assertIn("Observed bytes  output=16", format_report(report))
        self.assertTrue(all(len(row.seconds) == 1 for row in report.results))
        with self.assertRaises(ValueError):
            run_benchmark(case, ["a"], mode="accuracy", measurement=Measurement(resources=True))

    def test_cpu_validates_one_sample_without_loading_torch_or_running_a_snapshot(self):
        events = []
        prepared = PreparedBenchmark(
            before_each=lambda: events.append("reset"), synchronize=lambda: events.append("sync"),
            run=lambda: events.append("run") or 7, validate_sample=lambda value: events.append(value),
            snapshot=Mock(side_effect=AssertionError), measure_peak_bytes=lambda: {"staging": 24},
            metadata={"tensor_bytes": {"parameters": 48}},
        )
        with patch.dict(sys.modules, {"torch": None}):
            report = measure_resources(prepared, device="cpu", metadata={"tensor_bytes": {"output": 12}})
        self.assertEqual(events, ["reset", "sync", "run", "sync", 7])
        self.assertEqual(report, {"unit": "bytes", "device": "cpu", "declared": {}, "estimated": {},
                                  "observed": {"owner_peak.staging": 24, "tensor.parameters": 48, "tensor.output": 12}})

    def test_owners_cannot_supply_ambiguous_or_invalid_counts(self):
        for invalid in ({"total": {}}, {"observed": {"owner_peak.storage": 1}},
                        {"estimated": {"x": True}}, {"declared": {"x": -1}},
                        {"observed": {" ": 2}}, {"observed": {"x": 1.5}}, {"declared": []}):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                prepared = PreparedBenchmark(lambda: None, resource_bytes=lambda: invalid)
                measure_resources(prepared, device="cpu", peak_bytes={"storage": 2})

    def test_cuda_delta_excludes_reset_validation_and_accounting(self):
        torch = _cuda_torch(current=0)
        cuda = torch.cuda
        cuda.get_allocator_backend.return_value = "native"
        cuda.memory_allocated.return_value, cuda.memory_reserved.return_value = 101, 240
        cuda.max_memory_allocated.return_value, cuda.max_memory_reserved.return_value = 209, 240
        cuda.validate.return_value = None
        prepared = PreparedBenchmark(run=cuda.run, before_each=cuda.reset, synchronize=cuda.wait,
                                     metadata={"device": "cuda:3"},
                                     validate_sample=cuda.validate, resource_bytes=lambda: {"declared": {"pool": 80}})
        with patch.dict(sys.modules, {"torch": torch}):
            report = measure_resources(prepared, device="cuda")
        self.assertEqual(report["device"], "cuda:3")
        self.assertEqual([name for name, _, _ in cuda.method_calls], [
            "reset", "wait", "is_available", "device_count", "get_allocator_backend", "synchronize",
            "memory_allocated", "memory_reserved", "reset_peak_memory_stats", "run", "wait", "synchronize",
            "max_memory_allocated", "max_memory_reserved", "validate"])
        torch.device.assert_called_once_with("cuda", 3)
        target = cuda.memory_allocated.call_args.args[0]
        self.assertEqual(target.index, 3)
        cuda.reset_peak_memory_stats.assert_called_once_with(target)
        cuda.max_memory_allocated.assert_called_once_with(target)
        self.assertEqual(report["observed"], {"cuda.allocated_baseline": 101, "cuda.reserved_baseline": 240,
                                              "cuda.allocated_peak_delta": 108, "cuda.reserved_peak_delta": 0})
        self.assertEqual(report["declared"], {"pool": 80})

    def test_device_must_match_request_and_timing_before_resetting_cuda_peaks(self):
        for device, timed in (("cuda:0", None), ("cuda", {"device": "cuda:0"})):
            torch = _cuda_torch(current=0)
            torch.cuda.get_allocator_backend.return_value = "native"
            prepared = PreparedBenchmark(lambda: self.fail("Unexpected resource call"), metadata={"device": "cuda:1"})
            with self.subTest(device=device), patch.dict(sys.modules, {"torch": torch}):
                with self.assertRaises(ValueError):
                    measure_resources(prepared, device=device, metadata=timed)
                torch.cuda.reset_peak_memory_stats.assert_not_called()

    def test_unknown_allocator_omits_peaks_and_leaves_counters_alone(self):
        torch = _cuda_torch()
        cuda = torch.cuda
        cuda.get_allocator_backend.return_value = "cudaMallocAsync"
        with patch.dict(sys.modules, {"torch": torch}):
            report = measure_resources(PreparedBenchmark(lambda: None), device="cuda")
        cuda.current_device.assert_called_once_with()
        cuda.reset_peak_memory_stats.assert_not_called()
        self.assertEqual(report["device"], "cuda:3")
        self.assertEqual(report["observed"], {})
        self.assertIn("cudaMallocAsync", report["cuda_peak_scope"])

    def test_out_of_range_cuda_ordinal_cannot_reset_another_devices_peaks(self):
        torch = _cuda_torch()
        with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(BenchmarkUnavailable, "256"):
            measure_resources(PreparedBenchmark(self.fail), device="cuda:256")
        torch.device.assert_not_called()
        torch.cuda.get_allocator_backend.assert_not_called()
        torch.cuda.reset_peak_memory_stats.assert_not_called()

    def test_rank_local_counter_failure_votes_after_transport_but_not_on_transport_error(self):
        events = []

        @contextmanager
        def local_step(stage):
            events.append(stage)
            yield

        with patch("tierweave.benchmarking.resources.prepare_cuda_peaks", side_effect=RuntimeError("counter error")):
            prepared = PreparedBenchmark(lambda: events.append("run"))
            with self.assertRaisesRegex(RuntimeError, "counter error"):
                measure_resources(prepared, device="cuda", local_step=local_step)
        self.assertEqual(events, ["run", "Resource observation"])
        events.clear()
        with self.assertRaisesRegex(RuntimeError, "transport"):
            prepared = PreparedBenchmark(Mock(side_effect=RuntimeError("transport")))
            measure_resources(prepared, device="cpu", local_step=local_step)
        self.assertFalse(events)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class ResourceOwnerTests(unittest.TestCase):
    @staticmethod
    def measure(case, name):
        with (case.prepare_timing or case.prepare)(name) as prepared:
            return measure_resources(prepared, device="cpu")

    def test_module_parameters_and_injected_paged_cache(self):
        from tierweave.inference import prepare_attention_cache
        from tierweave.modeling import gpt

        case = get_benchmark(gpt, "norm.rms").case(shape=(2, 3, 16), dtype="float32")
        self.assertEqual(self.measure(case, "rms_norm")["observed"]["tensor.parameters"], 16 * 4)
        for mode in ("performance", "both"):
            report = run_benchmark(case, ["torch_rms_norm"], warmup=0, repeats=1,
                                   mode=mode, measurement=Measurement(resources=True))
            sizes = report.results[-1].resources["observed"]
            self.assertEqual(sizes["tensor.output"], 2 * 3 * 16 * 4)
            self.assertEqual(sizes["tensor.input_gradient"], sizes["tensor.output"])
        case = get_benchmark(gpt, "attention.causal.inference").case(
            batch_size=2, hidden_size=16, num_heads=2, mode="decode", cache=True, sequence_length=1,
            history_length=4, page_size=3, resources=prepare_attention_cache)
        observed = self.measure(case, "eager")["observed"]
        self.assertEqual(observed["persistent.kv_pool"], 2 * 2 * 2 * 3 * 16 * 4)
        self.assertGreater(observed["tensor.parameters"], 0)

    def test_adamw_inputs_and_outputs_preserve_their_own_storage_dtypes(self):
        from tierweave.training import optimizers

        case = get_benchmark(optimizers, "optimizer.adamw.apply").case(matrices=1, rows=3, columns=2, dtype="bfloat16")
        observed = self.measure(case, "unfused")["observed"]
        self.assertEqual(observed["tensor.input.gradient"], 12)
        self.assertEqual(observed["tensor.output.master"], 24)
        self.assertEqual(observed["tensor.output.second_moment"], 24)

    def test_training_arenas_and_staging_peaks_do_not_require_adamw_reference(self):
        from examples.benchmarking.workloads import training_step

        case = training_step.training_step_case(workload="gpt", width=8, microbatches=1, batch_size=1)
        with patch.object(training_step, "adamw_reference", side_effect=AssertionError):
            observed = self.measure(case, "baseline")["observed"]
        self.assertGreater(observed["tensor.master"], 0)
        self.assertEqual(observed["tensor.master"], observed["tensor.first_moment"])
        self.assertGreaterEqual(observed["arena.cpu"], observed["tensor.master"])
        self.assertIn("owner_peak.host_staging", observed)

    def test_inference_plan_keeps_bounds_separate_and_omits_unknown_workspace(self):
        from examples.benchmarking.workloads.inference import _inference_bytes
        from examples.benchmarking.workloads.inference_stages import prefill_case

        case = prefill_case(batch_size=1, prompt_length=4, chunk_size=2, page_size=4)
        report = self.measure(case, "chunked")
        self.assertGreater(report["observed"]["persistent.kv_pool"], 0)
        self.assertGreater(report["declared"]["persistent.compute_weights"], 0)
        self.assertTrue(report["estimated"])
        plan = SimpleNamespace(persistent_bytes=(("workspace", 9), ("opaque", None)), host_persistent_bytes=(),
                               host_backing_bytes=0, call_payload_bytes=())
        declared = _inference_bytes(SimpleNamespace(cache=None, plan=plan))["declared"]
        self.assertEqual(declared, {"persistent.workspace": 9, "persistent.host_backing": 0})

    def test_communication_counts_only_named_logical_results(self):
        import torch
        from tierweave.communication.group_inputs import _Inputs

        inputs = _Inputs("functional", None, torch.device("cpu"), 0, 2, None, 42, "float32", False, None)
        inputs.tensor(0, (0, 4))
        inputs.tensor(1, (2, 4))
        padded = inputs.output((8, 4))
        observed = inputs.resource_bytes({"output": padded[:1]})["observed"]
        self.assertEqual(observed, {"communication.prepared_inputs": 32, "communication.logical_results": 16})
