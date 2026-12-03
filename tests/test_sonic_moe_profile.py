"""Profiler contracts tested on CPU; actual Sonic/CUDA timing needs SM90/SM100."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from examples import profile_sonic_moe as profile


class ProfileCLITests(unittest.TestCase):
    def test_help_does_not_import_optional_dependencies(self):
        source = """
import sys
class ForbiddenImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'sonicmoe', 'triton', 'quack', 'cutlass'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, ForbiddenImports())
from examples.profile_sonic_moe import main
main(['--help'])
"""
        result = subprocess.run([sys.executable, "-B", "-c", source],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--trace-dir", result.stdout)
        self.assertIn("--intermediate-size", result.stdout)

    def test_invalid_arguments_fail_before_loading_backend(self):
        for arguments in (("--device", "cpu"), ("--device", "cuda"),
                          ("--tokens", "0"), ("--warmup", "0"),
                          ("--iterations", "0"), ("--hidden-size", "17"),
                          ("--intermediate-size", "17"), ("--num-experts", "32769"),
                          ("--num-experts", "2", "--top-k", "3"),
                          ("--tokens", str(2 ** 30), "--top-k", "2")):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                profile.parse_args(arguments)
            self.assertEqual(raised.exception.code, 2)

    def test_report_is_json_and_backend_logs_are_on_stderr(self):
        def run(args):
            print("autotuning")
            return {"parameters": {"bias": args.bias, "dtype": args.dtype},
                    "phase_timings_ms": {"native_prepacked": {"forward": profile.summarize([
                        {"cuda_ms": 1.0, "host_submit_ms": 2.0, "wall_ms": 3.0},
                        {"cuda_ms": 3.0, "host_submit_ms": 4.0, "wall_ms": 5.0}])}}}

        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(profile, "run", side_effect=run), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(profile.main(["--bias", "--dtype", "fp16"]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["parameters"], {"bias": True, "dtype": "fp16"})
        self.assertEqual(report["phase_timings_ms"]["native_prepacked"]["forward"]["cuda_ms"]["median"], 2)
        self.assertEqual(stderr.getvalue(), "autotuning\n")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ProfileGradientTests(unittest.TestCase):
    def make_cases(self, bias):
        import torch
        from torch import nn
        from torch.nn import functional as functional

        torch.manual_seed(18)
        hidden_size, intermediate, experts, top_k = 4, 6, 3, 2

        class Expert(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(hidden_size, intermediate, bias=bias)
                self.up = nn.Linear(hidden_size, intermediate, bias=bias)
                self.down = nn.Linear(intermediate, hidden_size, bias=bias)

            def forward(self, hidden):
                return self.down(functional.silu(self.gate(hidden)) * self.up(hidden))

        class MoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.router = nn.Linear(hidden_size, experts, bias=False)
                self.experts = nn.ModuleDict({str(i): Expert() for i in range(experts)})

            def forward(self, hidden):
                selected, indices = self.router(hidden).topk(top_k, -1)
                scores = selected.softmax(-1)
                return sum(expert(hidden) * (scores * (indices == index)).sum(-1, keepdim=True)
                           for index, expert in enumerate(self.experts.values()))

        def kernel(hidden, router, w1, b1, w2, b2, k, stream, **kwargs):
            self.assertEqual(stream, 0)
            self.assertTrue(kwargs["concat_layout"])
            self.assertFalse(kwargs["is_inference_mode_enabled"])
            self.assertEqual(w1.stride(), (hidden_size, 1, 2 * intermediate * hidden_size))
            self.assertEqual(w2.stride(), (intermediate, 1, hidden_size * intermediate))
            selected, indices = functional.linear(hidden, router).topk(k, -1)
            scores = selected.softmax(-1)
            output = torch.zeros_like(hidden)
            for index in range(experts):
                gate, up = functional.linear(hidden, w1[:, :, index],
                                              None if b1 is None else b1[index]).chunk(2, -1)
                value = functional.linear(functional.silu(gate) * up, w2[:, :, index],
                                          None if b2 is None else b2[index])
                output = output + value * (scores * (indices == index)).sum(-1, keepdim=True)
            return output, None, None

        module = MoE().double()
        hidden = torch.randn(5, hidden_size, dtype=torch.float64, requires_grad=True)
        wrapper = profile.Case("tierweave_module", hidden, dict(module.named_parameters()),
                               lambda: module(hidden))
        native = profile.native_case(module, hidden.detach().clone().requires_grad_(), top_k, kernel, 0)
        return module, wrapper, native, torch.randn_like(hidden)

    def test_packed_leaf_mapping_matches_all_expert_gradients(self):
        import torch

        for bias in (False, True):
            with self.subTest(bias=bias):
                module, wrapper, native, dy = self.make_cases(bias)
                result = profile.check_correctness(wrapper, native, dy, rtol=1e-10, atol=1e-10)
                self.assertTrue(result["passed"])
                self.assertEqual(result["gradient_tensors_compared"], 2 + 3 * (6 if bias else 3))
                self.assertTrue(all(target.is_leaf for target in native.targets))
                self.assertEqual(len(native.targets), 6 if bias else 4)
                self.assertTrue(all(target.grad is None for target in (*wrapper.targets, *native.targets)))
                snapshot = native.parameters["w1"].detach().clone()
                with torch.no_grad():
                    module.experts["0"].gate.weight.add_(1)
                torch.testing.assert_close(native.parameters["w1"], snapshot)

    def test_benchmark_uses_fresh_graphs_without_accumulating_gradients(self):
        import torch

        _, wrapper, native, dy = self.make_cases(True)
        for case in (wrapper, native):
            case.forward = mock.Mock(wraps=case.forward)

        def timed(operation, device, events):
            return operation(), {"cuda_ms": 1.0, "host_submit_ms": 2.0, "wall_ms": 3.0}

        with mock.patch("torch.cuda.synchronize"), mock.patch("torch.cuda.Event"), \
                mock.patch.object(profile, "time_phase", side_effect=timed):
            result = profile.benchmark((wrapper, native), dy, torch.device("cpu"), warmup=2, iterations=3)
        for case in (wrapper, native):
            self.assertEqual(case.forward.call_count, 5)
            self.assertEqual(set(result[case.name]), {"forward", "backward"})
            self.assertEqual(result[case.name]["backward"]["cuda_ms"]["mean"], 1)
            self.assertTrue(all(target.grad is None for target in case.targets))

    def test_planned_retain_and_recompute_use_real_store_and_gradient_sink(self):
        import torch
        from tierweave.core.parameter_layout import ParameterPack, get_parameter_view

        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(4, 4, bias=False)
                self.up = torch.nn.Linear(4, 4, bias=False)

            def parameter_layouts(self):
                return (ParameterPack.from_shapes("pair", (("gate.weight", (4, 4)),
                                                            ("up.weight", (4, 4))), (2, 4, 4)),)

            def forward(self, hidden):
                packed = get_parameter_view(self, "pair")
                if packed is None:
                    packed = torch.stack((self.gate.weight, self.up.weight))
                gate, up = torch.nn.functional.linear(hidden, packed.reshape(8, 4)).chunk(2, -1)
                return torch.nn.functional.silu(gate) * up

        module = Projection()
        hidden = torch.randn(3, 4, requires_grad=True)
        dy = torch.randn_like(hidden)
        wrapper = profile.Case("tierweave_module", hidden, dict(module.named_parameters()), lambda: module(hidden))
        cases = profile.planned_cases(module, hidden, ("retain", "recompute"))
        try:
            checks = profile.check_planned_correctness(wrapper, cases, dy, rtol=1e-5, atol=1e-6)
            self.assertEqual(set(checks), {"planned_retain", "planned_recompute"})
            self.assertTrue(all(result["passed"] for result in checks.values()))
            self.assertTrue(all(case.lease.parameter_layouts for case in cases))

            def timed(operation, device, events):
                return operation(), {"cuda_ms": 1.0, "host_submit_ms": 2.0, "wall_ms": 3.0}

            with mock.patch("torch.cuda.synchronize"), mock.patch("torch.cuda.Event"), \
                    mock.patch.object(profile, "time_phase", side_effect=timed), \
                    mock.patch("torch.stack", side_effect=AssertionError("planned path must not pack")):
                result = profile.benchmark(cases, dy, torch.device("cpu"), warmup=2, iterations=3)
            self.assertEqual(set(result), set(checks))
            self.assertEqual(cases[0].store.entries["gate.weight"].active_leases, 1)
        finally:
            profile.close_planned(cases)
        self.assertTrue(cases[0].lease.released)


if __name__ == "__main__":
    unittest.main()
