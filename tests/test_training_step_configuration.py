"""Composed policies and multi-block GPT steps retain independent reference checks."""
import importlib.util
import json
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads.training_step import training_step_case
from examples.benchmarking.catalog import DEFAULTS, build_registry
from tierweave.benchmarking import run_benchmark, run_manifest
from tierweave.training.engine.engine import TrainingEngine


class TrainingStepConfigurationTests(unittest.TestCase):
    def test_each_side_uses_its_own_defaults_and_namespaced_changes(self):
        reference = {"offload.weight": True, "engine.prefetch_depth": 1}
        candidate = {"offload.grad": True, "engine.optimizer_window": 1, "engine.grad_transfer_window": 1}
        for left, right in ((reference, json.dumps(candidate)), (json.dumps(reference), candidate)):
            with self.subTest(reference=type(left).__name__):
                case = training_step_case(reference=left, candidate=right)
                self.assertEqual((case.reference, case.variable), ("baseline", "configuration"))
                changes = {item["name"]: (item["reference"], item["candidate"])
                           for item in case.conditions["configuration"]["changes"]}
                self.assertEqual(changes, {"offload.weight": (True, False), "offload.grad": (False, True),
                    "engine.prefetch_depth": (1, 2), "engine.optimizer_window": (2, 1),
                    "engine.grad_transfer_window": (2, 1)})
        precision = training_step_case(candidate={"offload.weight": True, "precision.grad_storage_dtype": "bfloat16"})
        self.assertEqual({item["name"] for item in precision.conditions["configuration"]["changes"]},
                         {"offload.weight", "precision.grad_storage_dtype"})

    def test_ambiguous_invalid_and_unsupported_comparisons_are_rejected(self):
        invalid = (
            dict(option="offload.weight", candidate={"offload.grad": True}),
            dict(reference={"offload.weight": True}), dict(candidate={}),
            dict(candidate={"precision.grad_storage_dtype": "float32"}),
            dict(candidate={"engine.grad_transfer_window": 3}),
            dict(workload="gpt", width=7, candidate={"offload.grad": True}),
            dict(reference={"offload.grad": True}, candidate={"offload.grad": True}),
            dict(candidate='{"offload.weight":true,"offload.weight":false}'),
            dict(candidate="{"), dict(candidate="[]"), dict(candidate={"unknown": 1}),
            dict(candidate={"engine.check_finite": False}), dict(candidate={"offload.master_weight": False}),
            dict(candidate={"precision.weight_dtype": "float16"}), dict(candidate={"engine.prefetch_depth": 0}),
            dict(candidate={"offload.grad": True, "precision.grad_storage_dtype": "bfloat16"}),
            dict(workload="gpt", candidate={"precision.weight_dtype": "float16"}),
            dict(workload="gpt", candidate={"precision.weight_dtype": "float32"}),
            dict(workload="gpt", candidate={"offload.weight": True, "offload.master_weight": False}),
            dict(workload="gpt", candidate={"offload.grad": True, "precision.grad_storage_dtype": "bfloat16"}),
            dict(workload="unknown", candidate={"offload.weight": True}),
            dict(workload="gpt", num_layers=0), dict(workload="gpt", num_layers=True),
            dict(workload="gpt", num_layers=1.5), dict(workload="linear", num_layers=3),
        )
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                training_step_case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class GPTStepConfigurationTests(unittest.TestCase):
    def test_heterogeneous_manifest_exercises_real_updates_and_dtype_casts(self):
        import torch

        before = torch.get_rng_state()
        with self.assertWarnsRegex(RuntimeWarning, "BF16"):
            suite = run_manifest(DEFAULTS.with_name("heterogeneous.json"), registry=build_registry(),
                                 warmup=0, repeats=1, verify_timed=True)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        cases = {report.conditions["experiment"]: report for report in suite.reports}
        self.assertEqual(set(cases), {"gpt_master_placement", "gpt_moment_placement", "gpt_streamed_adamw",
                                      "gpt_bf16_streaming", "gpt_gradient_storage"})
        for name, report in cases.items():
            with self.subTest(name=name):
                left, right = report.results
                self.assertEqual((left.status, right.status), ("reference", "passed"))
                zero = name in ("gpt_streamed_adamw", "gpt_gradient_storage")
                self.assertEqual(report.conditions["priming_loss"] == "zero gradient", zero)
                for result in report.results:
                    data = result.metadata
                    settings, sizes = data["settings"], data["tensor_bytes"]
                    cpu = settings["offload.master_weight"] and settings["offload.optim_state"]
                    self.assertEqual(data["component_updates"], 0 if cpu else data["buckets"])
                    for field, option in (("gradient", "precision.grad_storage_dtype"),
                                          ("backing", "precision.weight_dtype")):
                        ratio = 2 if settings[option] == "bfloat16" else 1
                        self.assertEqual(sizes[field] * ratio, sizes["master"])
                    self.assertEqual(sizes["resident"], 0 if settings["offload.weight"] else sizes["backing"])
                    self.assertEqual(sizes["first_moment"], sizes["master"])
                    self.assertEqual(sizes["second_moment"], sizes["master"])

    def test_cross_precision_drift_is_separate_from_per_policy_correctness(self):
        case = training_step_case(workload="gpt", candidate={"precision.weight_dtype": "bfloat16"},
                                  width=8, microbatches=2, batch_size=1, rtol=0, atol=0)
        report = run_benchmark(case, [case.variable], warmup=0, repeats=1, verify_timed=True)
        candidate = report.results[-1]
        self.assertEqual(candidate.status, "mismatch")
        failed = [check.name for check in candidate.checks if not check.passed]
        self.assertTrue(failed)
        self.assertTrue(all(name.startswith("drift.") and not name.startswith("drift.start.") for name in failed))

    def test_bf16_publication_is_checked_against_the_cast_master_even_with_loose_drift(self):
        case = training_step_case(workload="gpt", width=8, microbatches=1, batch_size=1,
                                  candidate={"precision.weight_dtype": "bfloat16"}, rtol=1e6, atol=1e6)
        original = TrainingEngine.train_step

        def corrupt(engine, *args, **kwargs):
            result = original(engine, *args, **kwargs)
            entry = next(iter(engine.store.entries.values()))
            if entry.spec.dtype == "bfloat16" and result.version == 2:
                entry.gpu_weight.zero_()
            return result

        with patch.object(TrainingEngine, "train_step", corrupt):
            report = run_benchmark(case, [case.variable], warmup=0, repeats=1, verify_timed=True)
        candidate = report.results[-1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertTrue(any(c.name.endswith(".published") and not c.passed for c in candidate.checks))

    def test_ignored_master_placement_cannot_hide_behind_shared_cpu_tensors(self):
        from tierweave.training import OffloadPolicy

        case = training_step_case(workload="gpt", width=8, microbatches=1, batch_size=1,
                                  reference={"offload.optim_state": False},
                                  candidate={"offload.optim_state": False, "offload.master_weight": False})
        with patch("examples.benchmarking.workloads.training_step.OffloadPolicy",
                   return_value=OffloadPolicy(optim_state=False)):
            report = run_benchmark(case, [case.variable], warmup=0, repeats=1)
        self.assertEqual(report.results[-1].status, "mismatch")
        self.assertIn("offload.master_weight", report.results[-1].reason)

    def test_activation_policy_changes_readers_and_preserves_complete_updates(self):
        for offload in (False, True):
            with self.subTest(offload=offload):
                case = training_step_case(
                    workload="gpt", width=8, batch_size=2, microbatches=2,
                    reference={"offload.weight": offload, "block.activation_policy": "retain"},
                    candidate={"offload.weight": offload, "block.activation_policy": "recompute"})
                self.assertEqual(case.conditions["configuration"]["effective_changes"], ["block.activation_policy"])
                self.assertEqual(case.conditions["activation_policy"],
                                 {"baseline": "retain", "configuration": "recompute"})
                report = run_benchmark(case, [case.variable], warmup=0, repeats=2, verify_timed=True)
                left, right = report.results
                self.assertEqual((left.status, right.status), ("reference", "passed"))
                count = 2 * len(right.metadata["blocks"])
                self.assertEqual([r.metadata["backward_weight_loads"] for r in report.results], [0, count])
                self.assertEqual([r.metadata["retained_weight_stages"] for r in report.results], [int(offload), 0])
                self.assertEqual([r.metadata["weight_stages"] for r in report.results],
                                 [0, 2 * count if offload else 0])

    def test_identical_results_cannot_hide_an_ignored_activation_policy(self):
        from tierweave.training.adapters import gpt_invocations

        case = training_step_case(workload="gpt", width=8, batch_size=1, microbatches=1,
                                  candidate={"block.activation_policy": "retain"})
        with patch("examples.benchmarking.workloads.training_step.gpt_invocations",
                   side_effect=lambda model, **options: gpt_invocations(model, activation_policy="recompute")):
            report = run_benchmark(case, [case.variable], warmup=0, repeats=1, verify_timed=True)
        self.assertEqual(report.results[1].status, "mismatch")
        self.assertIn("backward_weight_loads", report.results[1].reason)
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_layer_count_changes_the_model_and_real_workload(self):
        case = training_step_case(workload="gpt", num_layers=3, width=8, batch_size=1, microbatches=1)
        self.assertEqual(case.conditions["model"]["num_layers"], 3)
        report = run_benchmark(case, [case.variable], warmup=0, repeats=1)
        self.assertEqual(report.results[-1].status, "passed")
        for result in report.results:
            self.assertIn("blocks.2", result.metadata["blocks"])
            self.assertTrue(any(name.startswith("blocks.2.") for name in result.metadata["update_counts"]))

    def test_gpt_requires_fp32_initialization_without_changing_process_defaults(self):
        import torch

        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with self.assertRaisesRegex(ValueError, "float32 as the default dtype"):
                self.measure()
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(previous)

    def measure(self, **options):
        case = training_step_case(workload="gpt", width=16, batch_size=2, microbatches=2,
            reference={"offload.weight": True, "engine.prefetch_depth": 1},
            candidate={"offload.weight": True, "engine.prefetch_depth": 2}, **options)
        return run_benchmark(case, [case.variable], warmup=0, repeats=1)

    def test_streamed_gpt_windows_update_all_parameters_and_preserve_rng(self):
        import torch

        rng = torch.get_rng_state().clone()
        report = self.measure()
        self.assertEqual([result.status for result in report.results], ["reference", "passed"])
        for result in report.results:
            metadata = result.metadata
            counts = metadata["update_counts"]
            self.assertTrue(metadata["plan_reused"])
            self.assertGreater(metadata["buckets"], 1)
            self.assertEqual(metadata["arena_bytes"]["cpu"], sum(metadata["tensor_bytes"].values()))
            for prefix in ("blocks.0.", "blocks.1."):
                self.assertTrue(any(prefix in name for name in counts))
            self.assertEqual(metadata["version"], 2)
            self.assertTrue(all(value == {"version": 2, "master_version": 2, "optimizer_step": 2}
                                for value in counts.values()))
            self.assertGreater(metadata["weight_stages"], 4)
            self.assertEqual(metadata["cpu_gradient_batches"], 0)
            self.assertEqual(metadata["tensor_bytes"]["resident"], 0)
            self.assertGreater(metadata["tensor_bytes"]["master"], 4 * 16 * 16)
            self.assertEqual(len(result.seconds), 1)
        self.assertEqual([r.metadata["staging_slots"]["host.weights"]["count"] for r in report.results], [1, 2])
        effect = next(c for c in report.results[1].checks if c.name == "window_effect")
        self.assertTrue(effect.metrics["dependencies_changed"])
        self.assertTrue(effect.metrics["staging_slots_changed"])
        self.assertEqual(report.results[-1].checks, self.measure().results[-1].checks)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        json.dumps(report.to_dict(), allow_nan=False)

    def test_window_without_active_slots_or_edges_cannot_claim_speedup(self):
        case = training_step_case(microbatches=1, reference={"engine.prefetch_depth": 4},
                                  candidate={"engine.prefetch_depth": 8})
        report = run_benchmark(case, [case.variable], warmup=0, repeats=1)
        result = report.results[1]
        self.assertNotIn("host.weights", result.metadata["staging_slots"])
        self.assertEqual(result.status, "mismatch")
        self.assertEqual([c.name for c in result.checks if not c.passed], ["window_effect"])
        self.assertEqual(len(result.seconds), 1)
        self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_gradient_transfer_window_applies_to_every_block(self):
        case = training_step_case(workload="gpt", microbatches=2, batch_size=2,
                                  reference={"offload.grad": True, "engine.grad_transfer_window": 1},
                                  candidate={"offload.grad": True, "engine.grad_transfer_window": 2})
        report = run_benchmark(case, [case.variable], warmup=0, repeats=1)
        self.assertEqual(report.results[1].status, "passed")
        for count, result in enumerate(report.results, 1):
            self.assertEqual(result.metadata["staging_slots"]["host.gradients"]["count"], count)
            self.assertEqual(result.metadata["cpu_gradient_batches"], 2 * len(result.metadata["blocks"]))

    def test_one_bucket_may_change_capacity_without_schedule_changes(self):
        case = training_step_case(candidate={"engine.optimizer_window": 1})
        report = run_benchmark(case, [case.variable], warmup=0, repeats=1)
        result = report.results[1]
        self.assertEqual(result.status, "passed")
        effect = next(c for c in result.checks if c.name == "window_effect")
        self.assertTrue(effect.metrics["staging_slots_changed"])
        self.assertFalse(effect.metrics["dependencies_changed"])

    def test_shared_gpt_parameter_faults_cannot_hide_behind_cross_policy_agreement(self):
        original = TrainingEngine.train_step
        for field in ("first_moment", "gradient"):
            with self.subTest(field=field):
                def corrupt(engine, *args, **kwargs):
                    result = original(engine, *args, **kwargs)
                    if result.version == 2:
                        key = next(name for name in engine.store.entries if "blocks." in name)
                        entry = engine.store.entries[key]
                        tensor = entry.gradient if field == "gradient" else entry.optimizer_state[field]
                        tensor.add_(1)
                    return result

                with patch.object(TrainingEngine, "train_step", corrupt):
                    report = self.measure(rtol=1e6, atol=1e6)
                result = report.results[-1]
                self.assertEqual(result.status, "mismatch")
                self.assertTrue(any(not check.passed for check in result.checks))
                self.assertEqual(len(result.seconds), 1)
                self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])


if __name__ == "__main__":
    unittest.main()
