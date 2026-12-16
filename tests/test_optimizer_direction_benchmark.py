"""Exercise immutable optimizer inputs, update units and real execution alternatives."""
from dataclasses import replace
import importlib.util
import json
import unittest
from unittest.mock import patch

from tierweave.benchmarking import (
    BenchmarkRegistry, get_benchmark, list_benchmarks, register_benchmarks, run_benchmark, run_manifest,
)
from tierweave.training import optimizers
from tierweave.training.optimizers import catalog, eager, muon


ADAMW = "optimizer.adamw.direction"
MUON = "optimizer.muon.direction"


class OptimizerDeclarationTests(unittest.TestCase):
    def test_only_explicit_algorithm_declarations_join_discovery(self):
        with patch.dict(catalog._algorithms):
            class DifferentMuon(optimizers.MuonOptimizer):
                kind = "test_muon"

            before = [item.workload for item in list_benchmarks(optimizers)]
            optimizers.register_optimizer(DifferentMuon())
            self.assertEqual(before, [item.workload for item in list_benchmarks(optimizers)])

            class DeclaredMuon(DifferentMuon):
                kind = "declared_muon"
                recipe = "test.declared_muon.v1"
                benchmarks = (replace(muon.MuonOptimizer.benchmarks[0], name="test_direction",
                                      workload="optimizer.test.direction", operation="test_direction.v1",
                                      candidates=("eager",)),)

            optimizers.register_optimizer(DeclaredMuon())
            item = get_benchmark(optimizers, "optimizer.test.direction")
            self.assertEqual(item.default_experiment()["name"], "test_direction")
            self.assertEqual(item.candidates, ("eager",))
            self.assertEqual(item.case().conditions["recipe"], DeclaredMuon.recipe)
            with self.assertRaises(TypeError):
                item.declaration.defaults["dtype"] = "float16"
            if importlib.util.find_spec("torch"):
                report = run_benchmark(item.case(), item.candidates, warmup=0, repeats=1, verify_timed=True)
                self.assertEqual(report.results[-1].status, "passed")
        self.assertEqual(before, [item.workload for item in list_benchmarks(optimizers)])

    def test_manifest_overrides_are_closed_and_do_not_load_a_backend(self):
        registry = BenchmarkRegistry()
        items = register_benchmarks(registry, optimizers)
        manifest = {"schema_version": 1, "benchmarks": [item.default_experiment() for item in items]}
        self.assertEqual(len(registry.resolve(manifest)), len(items))
        for params in ({"matrices": 0}, {"columns": True}, {"ns_steps": 0}, {"dtype": "float16"},
                       {"compile_backend": "user.module"}, {"matrix_batch_bytes": -1},
                       {"reference_dtype": "bfloat16"}, {"coefficient": 1}, {"performance_baseline": "fused"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                registry.resolve(manifest, name="muon_direction", overrides={"parameters": params})
        for options in ({"step": True}, {"epsilon": 0.1}, {"coefficient": float("nan")}, {"momentum": False},
                        {"unit_shape": (7,)}, {"reference_dtype": "float16"}, {"seed": -1}, {"device": "cuda:-1"}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                get_benchmark(optimizers, MUON).case(**options)

    def test_direction_options_belong_to_the_declaring_algorithm(self):
        for workload, options in ((ADAMW, {"matrix_batch_bytes": 128}), (ADAMW, {"reference_exclusion": "skip"}),
                                  (MUON, {"beta1": 0.9}), (MUON, {"reference_exclusion": "skip"})):
            with self.subTest(workload=workload, options=options), self.assertRaises(TypeError):
                get_benchmark(optimizers, workload).case(**options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class OptimizerDirectionTests(unittest.TestCase):
    def test_phase_device_restriction_excludes_only_the_registered_calculation(self):
        class DeviceScoped(optimizers.AdamWOptimizer):
            kind = "device_scoped"
            recipe = "test.device_scoped.v1"
            benchmarks = (replace(optimizers.AdamWOptimizer.benchmarks[0], name="device_scoped",
                                  workload="optimizer.device_scoped", operation="device_scoped.v1",
                                  candidates=("eager",)),)

            def phases(self, config):
                return tuple(replace(phase, supported_devices=("cuda",)) for phase in super().phases(config))

        with patch.dict(catalog._algorithms):
            optimizers.register_optimizer(DeviceScoped())
            item = get_benchmark(optimizers, "optimizer.device_scoped")
            for mode in ("accuracy", "performance", "both"):
                with self.subTest(mode=mode):
                    report = run_benchmark(item.case(), ["functional", "eager"], mode=mode, warmup=0, repeats=1)
                    self.assertTrue(report.passed)
                    result = report.results[-1]
                    self.assertEqual((result.status, result.seconds), ("not_applicable", ()))
                    self.assertIn("does not support 'cpu'", result.reason)

    def test_complete_units_and_candidate_states_share_one_anchor(self):
        import torch

        rng = torch.random.get_rng_state()
        for workload, shapes in ((ADAMW, ((), (7,), (2, 3))), (MUON, ((2, 7), (7, 2), (3, 7, 2)))):
            item = get_benchmark(optimizers, workload)
            names = ["functional", "eager"]
            if workload == MUON:
                names.extend(("split", "matrix_batch"))
            for shape in shapes:
                with self.subTest(workload=workload, shape=shape), torch.inference_mode(), torch.autocast("cpu"):
                    case = item.case(unit_shape=shape, dtype="bfloat16", coefficient=0.625, step=11,
                                     performance_baseline="eager")
                    report = run_benchmark(case, names, warmup=1, repeats=2, verify_timed=True)
                    self.assertEqual([r.status for r in report.results], ["reference", *(["passed"] * len(names))])
                    self.assertFalse(report.results[0].seconds)
                    for result in report.results[1:]:
                        expected = {"momentum"} if workload == MUON else {"first_moment", "second_moment"}
                        self.assertEqual({c.name for c in result.checks}, {"direction", *expected})
                        for check in result.checks:
                            self.assertEqual(check.metrics["actual_shape"], [4, *shape])
                            self.assertEqual(check.metrics["reference_dtype"], "torch.float64")
                    rows = report.to_dict()["results"]
                    self.assertIsNone(rows[0]["median_speedup"])
                    self.assertIsNone(rows[2]["median_speedup"])
                    self.assertGreater(rows[1]["median_speedup"], 0)
                    json.dumps(report.to_dict(), allow_nan=False)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_reference_uses_actual_gradient_and_state_without_mutating_the_caller(self):
        import torch

        item = get_benchmark(optimizers, ADAMW)
        gradient = torch.tensor([1.25, -0.875], dtype=torch.bfloat16)
        inputs = {"gradient": gradient, "first_moment": torch.tensor([0.25, 0.5], requires_grad=True),
                  "second_moment": torch.tensor([0.125, 0.25])}
        saved = {k: value.detach().clone() for k, value in inputs.items()}
        settings = dict(matrices=2, unit_shape=(), dtype="bfloat16", step=3, beta1=0.75, beta2=0.5,
                        eps=0.125, coefficient=0.625)
        output = item.reference_outputs(inputs, **settings)
        grad = gradient.double() * 0.625
        first = 0.75 * saved["first_moment"].double() + 0.25 * grad
        second = 0.5 * saved["second_moment"].double() + 0.5 * grad.square()
        direction = first / (1 - 0.75 ** 3) / ((second / (1 - 0.5 ** 3)).sqrt() + 0.125)
        torch.testing.assert_close(output, {"direction": direction, "first_moment": first, "second_moment": second})
        output["first_moment"].zero_()
        torch.testing.assert_close(inputs, saved)
        for bad in (dict(inputs, gradient=gradient.long()), dict(inputs, extra=gradient),
                    dict(inputs, second_moment=first[:1]), dict(inputs, first_moment=first.float() * float("nan"))):
            with self.assertRaises(ValueError):
                item.reference_outputs(bad, **settings)

    def test_muon_cancellation_stays_zero_through_normalization(self):
        import torch

        item = get_benchmark(optimizers, MUON)
        for nesterov, previous in ((False, -9.0), (True, -99.0)):
            with self.subTest(nesterov=nesterov):
                gradient = torch.ones(2, 1, 1)
                state = torch.tensor([previous, previous + 1]).reshape_as(gradient)
                output = item.reference_outputs({"gradient": gradient, "momentum": state}, matrices=2,
                                                rows=1, columns=1, momentum=0.1, nesterov=nesterov)
                self.assertEqual(output["direction"][0].item(), 0.0)
                self.assertGreater(output["direction"][1].item(), 0.0)

    def test_low_precision_cannot_weaken_reference_verification(self):
        original = muon._benchmark_reference

        def inaccurate(*args):
            direction, state = original(*args)
            return direction + 0.01, state

        with patch.object(muon, "_benchmark_reference", inaccurate):
            case = get_benchmark(optimizers, MUON).case(orthogonal_dtype="bfloat16")
            report = run_benchmark(case, ["eager"], warmup=0, repeats=1)
        self.assertEqual([r.status for r in report.results], ["mismatch", "not_run"])
        self.assertIn("formula.direction", report.results[0].reason)

    def test_mutation_or_mixed_output_precision_cannot_be_hidden_by_stacking(self):
        import torch

        original = eager.eager_optimizer_math
        case = get_benchmark(optimizers, MUON).case()

        def damaged(requests, *args):
            for index, (direction, state) in enumerate(original(requests, *args)):
                if index == 1:
                    if fault == "mutation":
                        requests[index][0].zero_()
                    elif fault == "precision":
                        direction = direction.bfloat16()
                    else:
                        state["momentum"] = state["momentum"] + 1
                yield direction, state

        for fault in ("mutation", "precision", "state"):
            with self.subTest(fault=fault), patch.object(eager, "eager_optimizer_math", damaged):
                report = run_benchmark(case, ["eager"], warmup=0, repeats=1, verify_timed=True)
                self.assertEqual(report.results[1].status, "mismatch")
                self.assertIsNone(report.to_dict()["results"][1]["median_speedup"])

    def test_batch_admission_requires_actual_packing_and_keeps_the_tail(self):
        item = get_benchmark(optimizers, MUON)
        with patch.object(eager, "_write_batch", wraps=eager._write_batch) as write:
            case = item.case(matrices=5, rows=3, columns=7, matrix_batch_bytes=2 * 3 * 7 * 64)
            report = run_benchmark(case, ["matrix_batch"], warmup=0, repeats=1, verify_timed=True)
            self.assertEqual(report.results[1].status, "passed")
            self.assertEqual(write.call_count, 2)
        for kwargs in ({"matrices": 1}, {"matrix_batch_bytes": 1}, {"orthogonal_dtype": "bfloat16"}):
            with self.subTest(kwargs=kwargs):
                case = item.case(**kwargs)
                result = run_benchmark(case, ["matrix_batch"], warmup=0, repeats=1).results[-1]
                self.assertEqual((result.status, result.seconds), ("not_applicable", ()))

    def test_compiled_candidates_require_representable_steps_and_phase_support(self):
        import torch

        item = get_benchmark(optimizers, MUON)
        names = ["eager", "compiled", "compiled_matrix_batch"]
        for step, guard, reason in (
            (2**63, patch.object(torch, "compile", side_effect=AssertionError, create=True), "int64"),
            (2, patch.object(optimizers.MuonOptimizer, "compile_dynamic_fields", return_value=None), "opted"),
            (2, patch.object(torch, "compile", None, create=True), "torch.compile"),
        ):
            with self.subTest(reason=reason), guard:
                case = item.case(compile_backend="eager", step=step)
                results = run_benchmark(case, names, warmup=0, repeats=1, verify_timed=True).results
                self.assertEqual(results[1].status, "passed")
                for result in results[2:]:
                    self.assertEqual((result.status, result.seconds), ("not_applicable", ()))
                    self.assertIn(reason, result.reason)

    def test_loss_of_batch_admission_cannot_time_individual_updates(self):
        from tierweave.training.optimizers import matrix_batch

        case = get_benchmark(optimizers, MUON).case()
        with (patch.object(matrix_batch, "_ordinary_dispatch", side_effect=[True, False]),
              self.assertRaisesRegex(RuntimeError, "no longer eligible")):
            run_benchmark(case, ["matrix_batch"], warmup=0, repeats=1, verify_timed=True)

    def test_compile_requires_opt_in_and_uses_the_grouped_calculation(self):
        import torch

        if not callable(getattr(torch, "compile", None)):
            self.skipTest("torch.compile unavailable")
        registry = BenchmarkRegistry()
        items = register_benchmarks(registry, optimizers)
        for item in items:
            if "compiled" not in item.candidates:
                continue
            entry = item.default_experiment()
            entry["candidates"] = [name for name in item.candidates if name.startswith("compiled")]
            document = {"schema_version": 1, "benchmarks": [entry]}
            default = run_manifest(document, registry=registry, warmup=0, repeats=1, verify_timed=True)
            self.assertFalse(default.passed)
            self.assertTrue(all(r.status == "not_applicable" for r in default.reports[0].results[2:]))
            settings = {"compile_backend": "eager", "matrices": 2, "rows": 3, "columns": 5}
            with (self.subTest(workload=item.workload),
                  patch.object(torch, "compile", wraps=torch.compile) as compile_fn):
                suite = run_manifest(document, registry=registry, name=entry["name"],
                                     overrides={"parameters": settings}, warmup=0, repeats=1, verify_timed=True)
                self.assertTrue(suite.passed)
                self.assertTrue(compile_fn.called)
                self.assertTrue(all(r.status == "passed" for r in suite.reports[0].results[1:]))
