"""A borrowed group agrees schedules, completion times and per-rank evidence."""
from datetime import timedelta
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.benchmarking import BenchmarkNotApplicable, BenchmarkUnavailable, run_benchmark
from tierweave.benchmarking.groups import group_case, logical_group_outputs


def _case(prepare, **options):
    settings = dict(operation="group_test.v1", baseline="functional", candidates=("other", "missing", "bad"),
                    seed=42, device="cpu", reference_dtype="float64", performance_baseline=None,
                    process_group=None, conditions={"rows": 2}, timing_scope="completed group call")
    return group_case(**{**settings, **options}, prepare=prepare)


def _trial(run, **options):
    settings = dict(run=run, observe=lambda sample: sample, reset=lambda: None, close=lambda: None,
                    start=lambda: None, formula=run, metadata={})
    return SimpleNamespace(**{**settings, **options})


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    test = unittest.TestCase()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        started, closed = [], []

        def prepare(name, group, device, index, size, precision, seed):
            test.assertEqual((group, index, size, seed), (dist.group.WORLD, rank, 2, 42))
            test.assertFalse(torch.is_inference_mode_enabled())
            test.assertEqual(torch.is_grad_enabled(), name != "reference")
            if rank == 1 and name == "missing":
                return "missing on one participant"

            def sample():
                if rank == 0:
                    return {}
                value = 2 if name == "bad" else 1
                return {"output": torch.tensor([value], device=device, dtype=getattr(torch, precision or "float32"))}

            return _trial(sample, start=lambda: started.append(name), close=lambda: closed.append(name))

        # Only rank 1 rejects the borrowed backend. Neither rank may start the trial.
        restricted = _case(prepare, backends=("nccl",) if rank == 1 else ("gloo", "nccl"))
        excluded, = run_benchmark(restricted, ["other"], mode="performance", warmup=0, repeats=1).results
        test.assertEqual(excluded.status, "not_applicable")
        test.assertIn("rank 1", excluded.reason)
        test.assertFalse(started)

        # A peer can skip an excluded trial only if every prepared owner retired it.
        released = []

        def broken_cleanup(name, *args):
            if rank == 1 and name == "missing":
                return "excluded during preparation"

            def start():
                if rank == 1:
                    raise ImportError("excluded during setup")

            def close():
                released.append(name)
                if rank == 0:
                    raise RuntimeError("release failed")

            return _trial(test.fail, start=start, close=close)

        for name in ("missing", "bad"):
            with test.assertRaisesRegex(RuntimeError, "Cleanup .*rank 1: excluded .*failed on rank 0: release failed"):
                run_benchmark(_case(broken_cleanup), [name], mode="performance", warmup=0, repeats=1)
        test.assertEqual(released, ["missing", "bad"] if rank == 0 else ["bad"])

        case = _case(prepare, performance_baseline="other")
        # Alternate the slowest rank across samples. A maximum of local medians
        # differs from the median of per-sample maxima.
        ticks = [0., 4., 4., 5.] if rank == 0 else [0., 1., 1., 4.]
        with (torch.inference_mode(), torch.autocast("cpu"),
              patch("tierweave.benchmarking.runner.perf_counter", side_effect=ticks * 2),
              patch.object(dist, "all_gather_object", side_effect=AssertionError)):
            report = run_benchmark(case, ["missing", "bad", "other"], warmup=1, repeats=2, verify_timed=True)
        reference, missing, bad, other = report.results
        test.assertEqual((reference.status, missing.status, bad.status, other.status),
                         ("reference", "not_applicable", "mismatch", "passed"))
        test.assertIn("rank 1", missing.reason)
        test.assertNotIn("missing", started)
        test.assertEqual("missing" in closed, rank == 0)
        test.assertEqual(other.seconds, (4., 3.))
        test.assertEqual(bad.metadata["failed_ranks"], [1])
        test.assertEqual(bad.checks[0].metrics["max_abs_error"], 1.)
        test.assertIsNone(report.to_dict()["results"][2]["median_speedup"])
        test.assertEqual(other.metadata["checked_rank"], 1)
        test.assertEqual(other.checks[0].name, "output")
        test.assertEqual(report.conditions["ranks"], [0, 1])

        # Only rank 1 has a payload. A failed candidate copy cannot interrupt the
        # other rank's samples or the summary shared by both ranks.
        from tierweave.benchmarking import groups

        copy = groups._snapshot

        def fail_copy(values):
            if values and values["output"].dtype == torch.float32:
                raise RuntimeError("copy on peer")
            return copy(values)

        with patch.object(groups, "_snapshot", fail_copy):
            failed = run_benchmark(case, ["other"], warmup=0, repeats=2, verify_timed=True).results[-1]
        test.assertEqual((failed.status, len(failed.seconds)), ("mismatch", 2))
        test.assertEqual(failed.metadata["failed_ranks"], [1])
        test.assertIn("copy on peer", failed.checks[0].metrics["error"])

        # Unverified timed samples carry no numerical evidence of their own.
        unchecked = run_benchmark(case, ["bad", "other"], warmup=0, repeats=1, mode="both")
        _, bad, other = unchecked.results
        test.assertEqual(bad.status, "mismatch")
        test.assertEqual(bad.metadata["failed_ranks"], [1])
        test.assertEqual(other.metadata["checked_rank"], 1)
        test.assertEqual(other.checks[0].name, "output")

        # Local settings may vary by rank, but a change on just one rank
        # must disqualify the timed candidate on every participant.
        def switch_on_peer(name, *args):
            trial = prepare(name, *args)
            changed = name == "other" and rank == 0 and "other" in started
            trial.metadata = {"settings": {"rank": rank, "switched": changed}}
            return trial

        started.clear()
        switched = run_benchmark(_case(switch_on_peer), ["other"], warmup=0, repeats=1, mode="both")
        test.assertFalse(switched.passed)
        other = switched.results[-1]
        test.assertEqual(other.status, "mismatch")
        test.assertIn("conditions changed", other.reason)
        test.assertEqual(other.seconds, ())
        test.assertEqual(other.metadata["failed_ranks"], [0])
        test.assertEqual(other.metadata["checked_rank"], 1)
        test.assertEqual(other.checks[0].name, "output")
        test.assertEqual(other.metadata["settings"], {"rank": rank, "switched": False})

        # Rank 1 fails preflight, then rank 0 produces an invalid timed sample.
        def fail_on_timing(name, *args):
            trial = prepare(name, *args)
            if name == "bad" and rank == 0 and "bad" in started:
                trial.observe = lambda _: {"output": torch.tensor([float("nan")])}
            return trial

        started.clear()
        mixed = run_benchmark(_case(fail_on_timing), ["bad"], warmup=0, repeats=1, mode="both")
        test.assertEqual(mixed.results[-1].metadata["failed_ranks"], [0, 1])
        test.assertEqual(mixed.results[-1].metadata["checked_rank"], 1)

        from tierweave.benchmarking import Measurement

        # Every rank must take the same number of warmups and timed samples
        # even when its local clock would stop at a different iteration.
        times = iter(value for _ in range(20) for value in (0, rank + 1))
        with patch("tierweave.benchmarking.runner.perf_counter", side_effect=times):
            stable = run_benchmark(case, ["other"], mode="performance", repeats=1,
                                   measurement=Measurement("stable", rounds=2, min_seconds=10, resources=True))
        test.assertEqual(set(stable.results[0].resources["by_rank"]), {"0", "1"})
        test.assertEqual(stable.results[0].seconds, (2,) * 6)
        test.assertEqual([r["samples"] for r in stable.results[0].rounds], [3, 3])

        def many_checks(name, *args):
            def start():
                if name == "missing" and rank == 1:
                    raise ImportError("optional dependency")

            def sample():
                value = torch.ones(1, dtype=torch.float64)
                return {f"expert.{i}.weight": value for i in range(256)} if rank else {}

            return _trial(sample, start=start)

        report = run_benchmark(_case(many_checks), ["missing", "other"], warmup=0, repeats=1)
        test.assertEqual([r.status for r in report.results], ["reference", "unavailable", "passed"])
        test.assertEqual(len(report.results[-1].checks), 256)
        test.assertEqual(report.results[-1].checks[-1].name, "expert.255.weight")

        def incompatible(name, *args):
            metadata = {}

            def start():
                if name == "other":
                    metadata["parallel_signature"] = f"buffer-{rank}"

            return _trial(test.fail if name == "other" else dict, start=start, metadata=metadata)

        with test.assertRaisesRegex(ValueError, "Prepared protocols"):
            run_benchmark(_case(incompatible), ["other"], warmup=0, repeats=1)

        def broken(name, *args):
            def fail(*args):
                raise TypeError("fault on peer")

            if name == "reference" and fault == "reference" and rank == 1:
                return _trial(lambda: {}, formula=lambda: {"missing": torch.ones(1, dtype=torch.float64)})
            if name == "reference" and fault == "blank" and rank == 1:
                return _trial(lambda: {" ": torch.ones(1, dtype=torch.float64)})
            if name == "bad" and rank == 1:
                if fault == "observation":
                    return _trial(lambda: {"output": torch.tensor([float("nan")])})
                if fault in ("observe", "close"):
                    return _trial(lambda: {}, **{fault: fail})
                return _trial(test.fail, **{fault: fail})
            return _trial(lambda: {})

        for fault in ("reference", "blank"):
            result = run_benchmark(_case(broken), ["bad"], warmup=0, repeats=1, verify_timed=True)
            test.assertEqual([item.status for item in result.results], ["mismatch", "not_run"])
            test.assertEqual(result.results[0].metadata["failed_ranks"], [1])
        fault = "observe"
        result = run_benchmark(_case(broken), ["bad", "other"], warmup=0, repeats=2, verify_timed=True)
        test.assertEqual([item.status for item in result.results], ["reference", "mismatch", "passed"])
        test.assertEqual(result.results[1].metadata["failed_ranks"], [1])
        test.assertIn("Timed sample 2 failed validation", result.results[1].reason)
        test.assertIn("TypeError: fault on peer", result.results[1].reason)
        for fault in ("start", "reset", "observation", "close"):
            with test.assertRaisesRegex(RuntimeError, "rank 1"):
                run_benchmark(_case(broken), ["bad"], warmup=0, repeats=1)

        def native_error(name, *args):
            def fail():
                gather.side_effect = AssertionError("Unexpected collective after native failure")
                raise ValueError("native execution failed")

            return _trial(fail if name == "bad" else lambda: {}, close=lambda: closed.append(name))

        closed.clear()
        with (patch.object(dist, "all_gather", wraps=dist.all_gather) as gather,
              test.assertRaisesRegex(ValueError, "native execution failed")):
            run_benchmark(_case(native_error), ["bad"], warmup=0, repeats=1)
        test.assertEqual(closed, ["reference", "bad"])

        order = ["other", "bad"] if rank == 0 else ["bad", "other"]
        for settings, flags in (({"seed": rank}, {}), ({"signatures": {"other": ("provider", rank)}}, {}),
                                ({"performance_baseline": "bad" if rank else "other"}, {}),
                                ({}, {"warmup": rank}), ({}, {"repeats": rank + 1}),
                                ({}, {"verify_timed": bool(rank)}), ({}, {"candidates": order})):
            with test.assertRaisesRegex(ValueError, "disagree"):
                run_benchmark(_case(test.fail, **settings), **{"candidates": ["other"], **flags})
        dist.barrier()
        test.assertTrue(dist.is_initialized())
    finally:
        dist.destroy_process_group()


class GroupBenchmarkTests(unittest.TestCase):
    def test_missing_runtime_excludes_group_without_calling_preparation(self):
        with patch.dict(sys.modules, {"torch": None}):
            report = run_benchmark(_case(self.fail), ["other"])
        self.assertEqual([r.status for r in report.results], ["unavailable", "not_run"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_control_device_uses_the_borrowed_group_without_changing_cuda_placement(self):
        import torch
        from tierweave.benchmarking.backends.torch_distributed import TorchGroup, control_device

        group = SimpleNamespace(bound_device_id=torch.device("cuda:0"))
        with patch.object(torch, "cuda", SimpleNamespace(is_available=self.fail, current_device=self.fail)):
            for request in ("cpu", "cuda:0"):
                self.assertEqual(control_device(torch, "gloo", group, request), torch.device("cpu"))

        cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 3, current_device=lambda: 2,
                               set_device=self.fail)
        with patch.object(torch, "cuda", cuda):
            explicit = TorchGroup(None, "cuda:1")
            explicit.control = control_device(torch, "nccl", group, explicit.device)
            self.assertEqual(explicit.control, torch.device("cuda:0"))
            with self.assertRaises(BenchmarkNotApplicable):
                explicit.measurement_target()
            group.bound_device_id = None
            explicit.control = control_device(torch, "nccl", group, explicit.device)
            self.assertEqual(explicit.measurement_target(), torch.device("cuda:1"))
            # The current device can carry the exclusion vote for an invalid request.
            invalid = TorchGroup(None, "cuda:255")
            invalid.control = control_device(torch, "nccl", group, invalid.device)
            self.assertEqual(invalid.control, torch.device("cuda:2"))
            with self.assertRaises(BenchmarkUnavailable):
                invalid.measurement_target()
            cuda.is_available = lambda: False
            with self.assertRaises(RuntimeError):
                control_device(torch, "nccl", group, invalid.device)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_reference_checks_integer_payloads_without_float_rounding(self):
        import torch

        tensor = torch.tensor([2**60], dtype=torch.int64)
        shared = tensor.clone()
        trial = _trial(lambda: {"payload": shared}, formula=lambda: {"payload": shared.add_(1)})
        with self.assertRaisesRegex(ValueError, "payload"):
            logical_group_outputs(trial, "float64")
        actual = logical_group_outputs(_trial(lambda: {"payload": tensor}), "float64")
        actual["payload"].zero_()
        self.assertEqual(tensor.item(), 2**60)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_performance_checks_finiteness_without_copying_payloads_or_reading_scalars(self):
        import torch

        values = {"first": torch.ones(3), "index": torch.tensor([2**60]), "last": torch.ones(2)}
        case = _case(lambda *args: _trial(lambda: values), distributed=False)
        with (patch.object(torch.Tensor, "to", side_effect=AssertionError("Copied a payload")),
              patch.object(torch.Tensor, "item", side_effect=AssertionError("Read a scalar"))):
            result, = run_benchmark(case, ["other"], mode="performance", warmup=0, repeats=2).results
            self.assertEqual(result.status, "measured")
            values["last"][1] = float("inf")
            failed, = run_benchmark(case, ["other"], mode="performance", warmup=0, repeats=1).results
            self.assertEqual(failed.status, "mismatch")
            self.assertIn("Nonfinite group result 'last'", failed.reason)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_requested_snapshots_and_resource_observations_own_their_cpu_results(self):
        import torch
        from tierweave.benchmarking import Measurement

        value = torch.ones(2, requires_grad=True)

        def sizes(observed):
            output = observed["output"]
            self.assertEqual(output.device.type, "cpu")
            self.assertFalse(output.requires_grad)
            output.zero_()
            return {"observed": {"output": output.nbytes}}

        case = _case(lambda *args: _trial(lambda: {"output": value}, resource_bytes=sizes), distributed=False)
        report = run_benchmark(case, ["other"], mode="performance", warmup=0, repeats=1,
                               measurement=Measurement(resources=True))
        self.assertEqual(report.results[0].resources["observed"], {"output": value.nbytes})
        with case.prepare("other") as prepared:
            sample = prepared.run()
            prepared.validate_sample(sample)
            prepared.snapshot(sample)["output"].zero_()
        torch.testing.assert_close(value, torch.ones(2))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_two_rank_agreement_timing_faults_and_cleanup(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "rendezvous").as_uri(),), nprocs=2)
