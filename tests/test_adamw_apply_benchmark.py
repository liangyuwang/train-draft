"""Local AdamW application compares actual writes to independent master and state buffers."""
from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.training import optimizers
from tierweave.training.optimizers import adamw


class AdamWApplyDeclarationTests(unittest.TestCase):
    def test_invalid_input_settings_fail_before_preparation(self):
        item = get_benchmark(optimizers, "optimizer.adamw.apply")
        for options in ({"matrices": 0}, {"rows": -1}, {"columns": True}, {"step": False}, {"step": 0},
                        {"step": 1.5}, {"dtype": "float16"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                item.case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class AdamWApplyTests(unittest.TestCase):
    def setUp(self):
        self.item = get_benchmark(optimizers, "optimizer.adamw.apply")

    def test_first_update_promotes_the_measured_gradient_before_clipping(self):
        import torch

        settings = dict(matrices=1, rows=1, columns=1, dtype="bfloat16", step=1)
        controls = self.item.case(**settings).conditions
        gradient = torch.tensor([[[1.0078125]]], dtype=torch.bfloat16)
        master = torch.tensor([[[0.5]]])
        values = {"master": master, "gradient": gradient, "first_moment": torch.zeros_like(master),
                  "second_moment": torch.zeros_like(master)}
        result = self.item.reference_outputs(values, **settings)
        scaled = gradient.double() * controls["coefficient"]
        direction = scaled / (scaled.abs() + controls["eps"])
        expected = master.double() * (1 - controls["lr"] * controls["weight_decay"]) - controls["lr"] * direction
        torch.testing.assert_close(result, {"master": expected, "first_moment": (1 - controls["beta1"]) * scaled,
                                            "second_moment": (1 - controls["beta2"]) * scaled.square()})

    def test_each_sample_starts_from_the_same_master_and_moments(self):
        import torch

        apply = adamw.apply_cpu_adamw_
        starts = []

        def record(requests, *args, **kwargs):
            starts.append([(master.clone(), gradient.clone(), state["first_moment"].clone(),
                            state["second_moment"].clone()) for master, gradient, state, _, _ in requests])
            return apply(requests, *args, **kwargs)

        for step, dtype in ((1, "float32"), (17, "bfloat16")):
            with self.subTest(step=step, dtype=dtype), patch.object(adamw, "apply_cpu_adamw_", record):
                starts.clear()
                case = self.item.case(matrices=3, rows=5, columns=7, dtype=dtype, step=step)
                report = run_benchmark(case, ["functional", "unfused"], warmup=1, repeats=2, verify_timed=True)
                self.assertEqual([item.status for item in report.results], ["reference", "passed", "passed"])
                self.assertEqual([len(group) for group in starts], [3, 3, 3])
                for _, gradient, first, second in starts[0]:
                    self.assertEqual(gradient.dtype, getattr(torch, dtype))
                    self.assertEqual(bool(first.count_nonzero()), step > 1)
                    self.assertEqual(bool(second.count_nonzero()), step > 1)
                for current in starts[1:]:
                    torch.testing.assert_close(current, starts[0], rtol=0, atol=0)
                self.assertEqual({c.name for c in report.results[-1].checks},
                                 {"master", "first_moment", "second_moment"})

    def test_gradient_binding_changes_are_rejected_before_validation_and_reset(self):
        def inputs(**settings):
            setup = self.item.declaration.inputs(**settings)

            def capture(name, values):
                nonlocal operands
                operands = values
                return setup["prepare"](name, values)

            return {**setup, "prepare": capture}

        operands = None
        item = replace(self.item, declaration=replace(self.item.declaration, inputs=inputs))
        case = item.case(matrices=1, rows=2, columns=2, dtype="bfloat16")
        for fault in ("identity", "dtype", "storage", "stride"):
            with self.subTest(fault=fault), case.prepare("unfused") as prepared:
                prepared.before_each()
                sample = prepared.run()
                gradient = operands["gradient"]
                if fault == "identity":
                    operands["gradient"] = gradient.detach()
                elif fault == "dtype":
                    gradient.data = gradient.float()
                elif fault == "storage":
                    gradient.set_(gradient.clone())
                else:
                    gradient.transpose_(-2, -1)
                with self.assertRaisesRegex(ValueError, "binding or layout for gradient"):
                    prepared.validate_sample(sample)
                with self.assertRaisesRegex(ValueError, "binding or layout for gradient"):
                    prepared.before_each()

    def test_fused_requires_an_eligible_step_kernel_and_registered_calculation(self):
        def check_excluded(step):
            case = self.item.case(step=step)
            with patch.object(adamw, "apply_cpu_adamw_", side_effect=AssertionError):
                report = run_benchmark(case, ["fused"], warmup=0, repeats=1, verify_timed=True)
            reference, excluded = report.results
            self.assertEqual((reference.status, excluded.status), ("reference", "not_applicable"))
            self.assertEqual(excluded.seconds, ())

        with patch.object(adamw, "has_fused_cpu_adamw", return_value=False):
            check_excluded(2)
        with patch.object(adamw, "has_fused_cpu_adamw", return_value=True):
            check_excluded(2**24 + 1)
            with patch.object(adamw.AdamWOptimizer, "execute_phase", side_effect=AssertionError):
                check_excluded(2)

    def test_loss_of_kernel_after_preparation_cannot_time_an_unfused_update(self):
        case = self.item.case()
        with (patch.object(adamw, "has_fused_cpu_adamw", side_effect=[True, False]),
              self.assertRaisesRegex(RuntimeError, "no longer eligible")):
            run_benchmark(case, ["fused"], warmup=0, repeats=1, verify_timed=True)

    def test_fused_measurement_calls_the_native_kernel(self):
        import torch

        if not adamw.has_fused_cpu_adamw():
            self.skipTest("No fused AdamW CPU kernel")
        case = self.item.case(dtype="bfloat16", step=2**24)
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as kernel:
            report = run_benchmark(case, ["fused"], warmup=0, repeats=2, verify_timed=True)
        self.assertEqual(kernel.call_count, 2)
        self.assertEqual(report.results[-1].status, "passed")

    def test_one_bad_update_cannot_be_hidden_by_the_next_reset(self):
        apply = adamw.apply_cpu_adamw_
        damaged = False

        def corrupt(requests, *args, **kwargs):
            nonlocal damaged
            apply(requests, *args, **kwargs)
            if not damaged:
                requests[1][2]["second_moment"][0, 0] += 1
                damaged = True

        case = self.item.case(performance_baseline="functional")
        with patch.object(adamw, "apply_cpu_adamw_", corrupt):
            report = run_benchmark(case, ["functional", "unfused"], warmup=0, repeats=2, verify_timed=True)
        candidate = report.results[-1]
        self.assertEqual(candidate.status, "mismatch")
        self.assertEqual([check.name for check in candidate.checks if not check.passed], ["second_moment"])
        self.assertIn("Timed sample 1", candidate.reason)
        self.assertNotIn("Timed sample 2", candidate.reason)
        self.assertIsNone(report.to_dict()["results"][-1]["median_speedup"])
