"""Complete steps start independently and expose faults beyond cross-policy drift."""
from dataclasses import replace
import importlib.util
import json
import unittest
import warnings
from unittest.mock import patch

from examples.benchmarking.workloads.training_step import training_step_case
from tierweave.benchmarking import run_benchmark
from tierweave.training.engine.engine import TrainingEngine
from tierweave.training.policy.offload import OffloadPolicy
from tierweave.training.state.store import ParameterStore


class TrainingStepCaseConfigurationTests(unittest.TestCase):
    def test_registered_changes_are_available_without_execution(self):
        for option in ("offload.weight", "offload.grad", "precision.grad_storage_dtype"):
            with self.subTest(option=option):
                case = training_step_case(option=option)
                change, = case.conditions["configuration"]["changes"]
                self.assertEqual((case.reference, case.variable), ("baseline", option))
                self.assertEqual(change["name"], option)
                expected = ("float32", "bfloat16") if option.startswith("precision.") else (False, True)
                self.assertEqual((change["reference"], change["candidate"]), expected)
                self.assertTrue(change["effects"])

    def test_invalid_request_is_rejected_before_preparation(self):
        invalid = (dict(option="offload.optim_state"), dict(microbatches=0), dict(batch_size=-1),
                   dict(width=True), dict(width=1.5), dict(seed=-1), dict(device="cuda:-1"),
                   dict(rtol=-1), dict(atol=float("nan")))
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                training_step_case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class TrainingStepBenchmarkTests(unittest.TestCase):
    def measure(self, option="offload.weight", *, warmup=1, repeats=2, **options):
        case = training_step_case(option=option, microbatches=2, batch_size=2, width=4, **options)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="BF16 gradient storage|Block 'model' stores gradients in BF16"
                                    "|CPU gradient offload", category=RuntimeWarning)
            return run_benchmark(case, [case.variable], warmup=warmup, repeats=repeats)

    def test_real_steps_resources_reproducibility_and_rng(self):
        import torch

        rng = torch.get_rng_state().clone()
        for option in ("offload.weight", "offload.grad", "precision.grad_storage_dtype"):
            with self.subTest(option=option):
                report = self.measure(option)
                baseline, candidate = report.results
                self.assertEqual((baseline.status, candidate.status), ("reference", "passed"))
                self.assertEqual(len(candidate.seconds), 2)
                self.assertTrue(candidate.checks)
                for result in report.results:
                    sizes = result.metadata["tensor_bytes"]
                    for name in ("master", "first_moment", "second_moment", "backing"):
                        self.assertEqual(sizes[name], 80, name)  # Twenty FP32 parameters.
                    for name in ("host_staging", "device_staging"):
                        self.assertIs(type(result.peak_bytes[name]), int)
                        self.assertGreaterEqual(result.peak_bytes[name], 0)
                self.assertEqual(baseline.metadata["tensor_bytes"]["gradient"], 80)
                self.assertEqual(candidate.metadata["tensor_bytes"]["gradient"],
                                 40 if option.startswith("precision.") else 80)
                self.assertEqual(candidate.metadata["tensor_bytes"]["resident"],
                                 0 if option == "offload.weight" else 80)
                self.assertEqual(candidate.metadata["tensor_devices"]["weight"]["gradient"], "cpu")
                self.assertEqual(candidate.metadata["weight_stages"], 4 if option == "offload.weight" else 0)
                self.assertEqual(candidate.metadata["cpu_gradient_batches"], 2 if option == "offload.grad" else 0)
                self.assertEqual(candidate.checks, self.measure(option).results[-1].checks)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                json.dumps(report.to_dict(), allow_nan=False)

    def test_every_trial_restarts_before_its_warmed_second_step(self):
        versions = []
        original = TrainingEngine.train_step

        def record(engine, *args, **kwargs):
            result = original(engine, *args, **kwargs)
            versions.append(result.version)
            return result

        with patch.object(TrainingEngine, "train_step", record):
            self.measure(warmup=2, repeats=3)
        self.assertEqual(versions, [1, 2] * (2 * (2 + 3 + 1)))

    def test_equivalent_results_cannot_hide_skipped_offload(self):
        for option, missing in (("offload.weight", "weight_stages"), ("offload.grad", "cpu_gradient_batches")):
            with self.subTest(option=option), patch("examples.benchmarking.workloads.training_step.OffloadPolicy",
                                                     return_value=OffloadPolicy()):
                report = self.measure(option, warmup=0, repeats=1)
                candidate = report.results[-1]
                self.assertEqual(candidate.status, "mismatch")
                self.assertIn(missing, candidate.reason)
                self.assertEqual([check.name for check in candidate.checks if not check.passed],
                                 [f"{option}.{missing}"])

    def test_only_the_timed_step_is_skipped_or_incomplete(self):
        original = TrainingEngine.train_step
        for fault, diagnostic in (("skip", "Missing training step result"),
                                  ("stale", "version"), ("trace", "Incomplete training step trace"),
                                  ("count", "update_counts")):
            with self.subTest(fault=fault):
                injected = False

                def faulty_step(engine, *args, **kwargs):
                    nonlocal injected
                    entry = engine.store.entries["weight"]
                    if injected or engine.version != 1 or entry.gpu_weight is not None:
                        return original(engine, *args, **kwargs)
                    # With no warmup this is the candidate's only timed update.
                    injected = True
                    if fault == "skip":
                        return None
                    result = original(engine, *args, **kwargs)
                    if fault == "stale":
                        return replace(result, version=1)
                    if fault == "trace":
                        return replace(result, execution=replace(result.execution, spans=result.execution.spans[:-1]))
                    entry.optimizer_step -= 1
                    return result

                with patch.object(TrainingEngine, "train_step", faulty_step):
                    report = self.measure(warmup=0, repeats=1)
                candidate = report.results[-1]
                self.assertTrue(injected)
                self.assertEqual(candidate.status, "mismatch")
                self.assertIn(diagnostic, candidate.reason)
                self.assertEqual(len(candidate.seconds), 1)
                self.assertTrue(all(check.passed for check in candidate.checks))
                self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_zero_drift_budget_does_not_invalidate_recipe_checks(self):
        report = self.measure("precision.grad_storage_dtype", warmup=0, repeats=1, atol=0, rtol=0)
        failed = {check.name for check in report.results[-1].checks if not check.passed}
        self.assertIn("drift.weight.gradient", failed)
        self.assertTrue(all(name.startswith("drift.") for name in failed))

    def test_different_starting_momentum_invalidates_a_comparison(self):
        import torch

        original = TrainingEngine.train_step

        def perturb_start(engine, *args, **kwargs):
            result = original(engine, *args, **kwargs)
            entry = engine.store.entries["weight"]
            if result.version == 1 and entry.gpu_weight is None:
                moment = entry.optimizer_state["first_moment"]
                moment.copy_(torch.nextafter(moment, torch.ones_like(moment)))
            return result

        with patch.object(TrainingEngine, "train_step", perturb_start):
            report = self.measure(warmup=0, repeats=1, rtol=1, atol=1)
        candidate = report.results[-1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertIn("drift.start.weight.first_moment", {c.name for c in candidate.checks if not c.passed})

    def test_each_timed_baseline_must_match_the_untimed_start_exactly(self):
        import torch

        original = TrainingEngine.train_step
        starts = 0

        def perturb_start(engine, *args, **kwargs):
            nonlocal starts
            result = original(engine, *args, **kwargs)
            if result.version == 1:
                starts += 1
                if starts == 3:  # Untimed baseline, then two timed samples.
                    entry = engine.store.entries["weight"]
                    for state in (entry.master, *entry.optimizer_state.values()):
                        state.copy_(torch.nextafter(state, torch.ones_like(state)))
            return result

        case = training_step_case(microbatches=2, batch_size=2, width=4, rtol=1, atol=1)
        with patch.object(TrainingEngine, "train_step", perturb_start):
            report = run_benchmark(case, [case.variable], warmup=0, repeats=2, verify_timed=True)
        baseline, candidate = report.results
        self.assertEqual((baseline.status, candidate.status), ("mismatch", "not_run"))
        self.assertEqual(len(baseline.seconds), 2)
        self.assertIn("Timed sample 2", baseline.reason)
        failed = {check.name for check in baseline.checks if not check.passed}
        self.assertEqual(failed, {"drift.start.weight.master", "drift.start.weight.first_moment",
                                  "drift.start.weight.second_moment"})

    def test_matching_corruption_cannot_pass_with_a_loose_drift_budget(self):
        original = TrainingEngine.train_step
        for field in ("first_moment", "gpu_weight", "gradient"):
            with self.subTest(field=field):
                def corrupt(engine, *args, **kwargs):
                    result = original(engine, *args, **kwargs)
                    if result.version == 2:
                        entry = engine.store.entries["weight"]
                        value = entry.optimizer_state[field] if field == "first_moment" else getattr(entry, field)
                        value.add_(1)
                    return result

                with patch.object(TrainingEngine, "train_step", corrupt):
                    report = self.measure("offload.grad", warmup=0, rtol=1e6, atol=1e6)
                candidate = report.results[-1]
                self.assertEqual(candidate.status, "mismatch")
                self.assertEqual(len(candidate.seconds), 2)
                self.assertTrue(any(not check.passed for check in candidate.checks))
                self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])

    def test_failed_measured_step_retires_every_created_store(self):
        created, closed = [], []
        initialize, close, step = ParameterStore.__init__, ParameterStore.close, TrainingEngine.train_step

        def track(store, *args, **kwargs):
            initialize(store, *args, **kwargs)
            created.append(store)

        def retire(store):
            close(store)
            closed.append(store)

        def fail(engine, *args, **kwargs):
            result = step(engine, *args, **kwargs)
            if result.version == 2:
                raise RuntimeError("failed measured step")
            return result

        with patch.object(ParameterStore, "__init__", track), patch.object(ParameterStore, "close", retire), \
                patch.object(TrainingEngine, "train_step", fail):
            with self.assertRaisesRegex(RuntimeError, "failed measured step"):
                self.measure(warmup=0)
        self.assertTrue(created)
        self.assertEqual({id(store) for store in created}, {id(store) for store in closed})


if __name__ == "__main__":
    unittest.main()
