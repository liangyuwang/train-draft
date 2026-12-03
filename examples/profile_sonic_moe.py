"""Compare direct TierWeave SonicMoE with SonicMoE's prepacked public API.

Run in an existing CUDA/SonicMoE environment (nothing is installed)::

    python -m examples.profile_sonic_moe --device cuda:0 --dtype bf16 \
        --tokens 2048 --hidden-size 1024 --intermediate-size 2048 \
        --num-experts 8 --top-k 2 --trace-dir /tmp/sonic-traces

Contents: CLI validation; native leaves; planned functional cases; correctness;
forward/backward timing; optional traces; JSON report. Direct/native cases use
eager autograd. Planned cases additionally include the actual FunctionalBlock
and packed gradient sink, with retain/recompute reported separately. This is
one component, not a full TrainingEngine, optimizer, or distributed MoE run.
Path differences must not be interpreted as isolated packing costs.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import statistics
import sys
import time
from typing import Any, Callable, Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0", help="Explicit CUDA device, e.g. cuda:0")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--intermediate-size", type=int, default=512)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--planned", choices=("none", "retain", "recompute", "both"), default="both",
                        help="Also measure planned FunctionalBlock plus packed gradient accumulation")
    parser.add_argument("--trace-dir", type=Path, help="Export one Chrome trace per path after timing")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("--device must specify a CUDA index, e.g. cuda:0")
    for field in ("tokens", "hidden_size", "intermediate_size", "num_experts", "top_k",
                  "warmup", "iterations"):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.hidden_size % 16 or args.intermediate_size % 16:
        parser.error("hidden and intermediate sizes must be divisible by 16")
    if args.num_experts > 32768 or args.top_k > args.num_experts:
        parser.error("require top-k <= num-experts <= 32768")
    if args.tokens * args.top_k >= 2 ** 31:
        parser.error("tokens * top-k must fit SonicMoE's int32 routed-token metadata")
    return args


@dataclass
class Case:
    name: str
    hidden: Any
    parameters: dict[str, Any]
    forward: Callable[[], Any]
    packed: bool = False

    @property
    def targets(self) -> tuple[Any, ...]:
        return (self.hidden, *self.parameters.values())


@dataclass
class PlannedCase:
    name: str
    block: Any
    store: Any
    lease: Any
    hidden: Any

    def forward(self):
        return self.block.forward(self.hidden, self.lease, 0)

    def backward(self, record, dy):
        return self.block.backward(record, dy, self.lease, self.store)


def planned_cases(module: Any, hidden: Any, policies: Sequence[str]) -> tuple[PlannedCase, ...]:
    """Use authoritative resident plan storage, shared by both activation cases."""
    if not policies:
        return ()
    from tierweave.core import GroupSpec, TaskContext
    from tierweave.training import OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    names = {name: name for name, _ in module.named_parameters()}
    blocks = [FunctionalBlock(module, names, activation_policy=policy) for policy in policies]
    initial = {name: parameter.detach().cpu().clone() for name, parameter in module.named_parameters()}
    dtype = str(hidden.dtype).removeprefix("torch.")
    optimizer = OptimizerConfig(kind="adamw")
    algorithm = get_optimizer(optimizer)
    declarations = tuple(ParameterLayoutSpec(
        name, tuple(value.shape), 0, "local", dtype=dtype,
        state_names=algorithm.plan(tuple(value.shape), optimizer).state_names,
    ) for name, value in initial.items())
    plan = plan_bucket_layout(declarations, (GroupSpec("local", "dp", (0,)),),
                              rank_stages={0: 0}, bucket_target_bytes=64 << 20,
                              parameter_layouts=blocks[0].parameter_layouts)
    specs = {name: ParameterSpec(name, dtype=dtype, optimizer=optimizer) for name in initial}
    store = ParameterStore.from_plan(plan, specs, initial, device=hidden.device)
    try:
        store.begin_step(0)
        staging = store.stage_weights(names, 0)
        try:
            lease = store.load_weights(staging, TaskContext("profile_layout", {}, None))
        finally:
            staging.release()  # Resident initialization has no asynchronous staging payload.
        return tuple(PlannedCase(f"planned_{policy}", block, store, lease,
                                 hidden.detach().clone()) for policy, block in zip(policies, blocks))
    except BaseException:
        store.close()
        raise


def close_planned(cases: Sequence[PlannedCase]) -> None:
    if cases:
        cases[0].store.release_weights(cases[0].lease)
        cases[0].store.close()


def native_case(module: Any, hidden: Any, top_k: int, kernel: Callable[..., Any],
                stream_id: int) -> Case:
    """Allocate independent packed leaves once, outside all timed phases.

    This deliberately does not reuse the wrapper's pack helper, so comparison
    also checks the wrapper's layout and its gradient connections.
    """
    import torch

    experts = tuple(module.experts.values())
    parameters = {
        "router.weight": module.router.weight.detach().clone().requires_grad_(),
        "w1": torch.stack([torch.cat((expert.gate.weight, expert.up.weight), dim=0)
                           for expert in experts]).permute(1, 2, 0).detach().requires_grad_(),
        "w2": torch.stack([expert.down.weight for expert in experts])
        .permute(1, 2, 0).detach().requires_grad_(),
    }
    if experts[0].gate.bias is not None:
        parameters["b1"] = torch.stack([torch.cat((expert.gate.bias, expert.up.bias))
                                        for expert in experts]).detach().requires_grad_()
        parameters["b2"] = torch.stack([expert.down.bias for expert in experts]).detach().requires_grad_()

    def forward():
        output, _, _ = kernel(
            hidden, parameters["router.weight"], parameters["w1"], parameters.get("b1"),
            parameters["w2"], parameters.get("b2"), top_k, stream_id,
            activation_type="swiglu", is_inference_mode_enabled=False,
            is_softmax_over_topk=True, norm_topk_probs=False, concat_layout=True,
        )
        return output

    return Case("native_prepacked", hidden, parameters, forward, packed=True)


def canonical_gradients(case: Case, gradients: Sequence[Any]) -> dict[str, Any]:
    """Map native packed gradients back to the public per-expert matrix schema."""
    named = dict(zip(("input", *case.parameters), gradients, strict=True))
    if not case.packed:
        return named
    mapped = {"input": named["input"], "router.weight": named["router.weight"]}
    intermediate = named["w1"].shape[0] // 2
    for index in range(named["w1"].shape[2]):
        prefix = f"experts.{index}."
        mapped[prefix + "gate.weight"] = named["w1"][:intermediate, :, index]
        mapped[prefix + "up.weight"] = named["w1"][intermediate:, :, index]
        mapped[prefix + "down.weight"] = named["w2"][:, :, index]
        if "b1" in named:
            mapped[prefix + "gate.bias"] = named["b1"][index, :intermediate]
            mapped[prefix + "up.bias"] = named["b1"][index, intermediate:]
            mapped[prefix + "down.bias"] = named["b2"][index]
    return mapped


def check_correctness(wrapper: Case, native: Case, dy: Any, *, rtol: float,
                      atol: float) -> dict[str, Any]:
    import torch

    outputs, gradients = [], []
    for case in (wrapper, native):
        output = case.forward()
        gradients.append(canonical_gradients(case, torch.autograd.grad(output, case.targets, dy)))
        outputs.append(output.detach())
    torch.testing.assert_close(outputs[0], outputs[1], rtol=rtol, atol=atol)
    if gradients[0].keys() != gradients[1].keys():
        raise AssertionError("Native and wrapper gradient parameter names differ")
    maximum = 0.0
    for name, actual in gradients[0].items():
        expected = gradients[1][name]
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol,
                                   msg=lambda message, name=name: f"Gradient {name}: {message}")
        maximum = max(maximum, float((actual.float() - expected.float()).abs().max().item()))
    return {"passed": True, "rtol": rtol, "atol": atol,
            "gradient_tensors_compared": len(gradients[0]),
            "output_max_abs_error": float((outputs[0].float() - outputs[1].float()).abs().max().item()),
            "gradient_max_abs_error": maximum}


def check_planned_correctness(wrapper: Case, cases: Sequence[PlannedCase], dy: Any, *,
                              rtol: float, atol: float) -> dict[str, Any]:
    import torch

    if not cases:
        return {}
    expected = wrapper.forward()
    gradients = canonical_gradients(wrapper, torch.autograd.grad(expected, wrapper.targets, dy))
    reports = {}
    for case in cases:
        _prepare(case)
        record = case.forward()
        actual_input = case.backward(record, dy)
        try:
            torch.testing.assert_close(record.output, expected, rtol=rtol, atol=atol)
            torch.testing.assert_close(actual_input, gradients["input"], rtol=rtol, atol=atol)
            maximum = float((actual_input.float() - gradients["input"].float()).abs().max().item())
            for name in wrapper.parameters:
                actual = case.store.gradient(name)
                torch.testing.assert_close(actual, gradients[name], rtol=rtol, atol=atol, check_dtype=False,
                                           msg=lambda message, name=name: f"Gradient {name}: {message}")
                maximum = max(maximum, float((actual.float() - gradients[name].float()).abs().max().item()))
            reports[case.name] = {"passed": True, "rtol": rtol, "atol": atol,
                                  "gradient_tensors_compared": len(gradients),
                                  "gradient_max_abs_error": maximum,
                                  "output_max_abs_error": float((record.output.float() - expected.float()).abs().max().item())}
        finally:
            record.release()
    return reports


def summarize(samples: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {metric: {"median": statistics.median(values), "mean": statistics.mean(values),
                     "min": min(values), "max": max(values)}
            for metric in samples[0]
            for values in ([sample[metric] for sample in samples],)}


def time_phase(operation: Callable[[], Any], device: Any,
               events: tuple[Any, Any]) -> tuple[Any, dict[str, float]]:
    import torch

    torch.cuda.synchronize(device)
    start, end = events
    wall_start = time.perf_counter()
    start.record()
    result = operation()
    end.record()
    submitted = time.perf_counter()
    end.synchronize()
    finished = time.perf_counter()
    return result, {"cuda_ms": start.elapsed_time(end),
                    "host_submit_ms": (submitted - wall_start) * 1000,
                    "wall_ms": (finished - wall_start) * 1000}


def _prepare(case: Case | PlannedCase) -> None:
    if isinstance(case, PlannedCase):
        # Repeated isolated samples share a pinned weight lease/version. Reset
        # only gradient storage here; an engine step boundary requires no readers.
        for bucket in case.store.bucket_order:
            case.store.bucket_gradient(bucket).zero_()


def _backward(case: Case | PlannedCase, output: Any, dy: Any, targets: Any) -> Any:
    if isinstance(case, PlannedCase):
        return case.backward(output, dy)
    import torch

    return torch.autograd.grad(output, targets, dy)


def _release(case: Case | PlannedCase, output: Any) -> None:
    if isinstance(case, PlannedCase):
        output.release()


def benchmark(cases: Sequence[Case | PlannedCase], dy: Any, device: Any, *, warmup: int,
              iterations: int) -> dict[str, Any]:
    import torch

    # Every path warms up both directions before any timed sample is collected.
    for case in cases:
        for _ in range(warmup):
            _prepare(case)
            output = case.forward()
            gradients = _backward(case, output, dy, case.targets if isinstance(case, Case) else None)
            _release(case, output)
            del output, gradients
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    for event in events:
        event.record()  # Initialize event resources outside measured phases.
    torch.cuda.synchronize(device)
    samples = {case.name: {"forward": [], "backward": []} for case in cases}
    for iteration in range(iterations):
        # Alternate ordering to reduce temperature/clock bias between paths.
        for case in (cases if iteration % 2 == 0 else tuple(reversed(cases))):
            _prepare(case)
            targets = case.targets if isinstance(case, Case) else None
            output, forward = time_phase(case.forward, device, events)
            gradients, backward = time_phase(lambda: _backward(case, output, dy, targets), device, events)
            samples[case.name]["forward"].append(forward)
            samples[case.name]["backward"].append(backward)
            _release(case, output)
            del output, gradients
    return {name: {phase: summarize(values) for phase, values in phases.items()}
            for name, phases in samples.items()}


def export_traces(cases: Sequence[Case | PlannedCase], dy: Any, device: Any, directory: Path) -> dict[str, str]:
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for case in cases:
        _prepare(case)
        targets = case.targets if isinstance(case, Case) else None
        torch.cuda.synchronize(device)
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True) as profile:
            with torch.profiler.record_function(f"{case.name}.forward"):
                output = case.forward()
            with torch.profiler.record_function(f"{case.name}.backward"):
                gradients = _backward(case, output, dy, targets)
            torch.cuda.synchronize(device)
        path = directory / f"{case.name}.json"
        profile.export_chrome_trace(str(path))
        paths[case.name] = str(path.resolve())
        _release(case, output)
        del output, gradients
    return paths


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components.ffn.moe import build_sonicmoe

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA; CPU timings do not represent SonicMoE")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((9, 0), (10, 0)):
        raise RuntimeError("The SonicMoE adapter supports SM90/SM100 (including GB200)")
    torch.manual_seed(args.seed)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    module = build_sonicmoe(GPTConfig(vocab_size=1, hidden_size=args.hidden_size, num_heads=1,
                                    intermediate_size=args.intermediate_size, bias=args.bias),
                            num_experts=args.num_experts, top_k=args.top_k).to(device=device, dtype=dtype)
    from sonicmoe.functional import moe_TC_softmax_topk_layer

    hidden = torch.randn(args.tokens, args.hidden_size, device=device, dtype=dtype, requires_grad=True)
    wrapper = Case("tierweave_module", hidden, dict(module.named_parameters()), lambda: module(hidden))
    native = native_case(module, hidden.detach().clone().requires_grad_(), args.top_k,
                         moe_TC_softmax_topk_layer, torch.cuda.current_stream(device).cuda_stream)
    dy = torch.randn_like(hidden) * 0.1
    tolerance = {"bf16": {"rtol": 1e-2, "atol": 1e-2}, "fp16": {"rtol": 1e-3, "atol": 1e-3}}
    correctness = check_correctness(wrapper, native, dy, **tolerance[args.dtype])
    policies = ("retain", "recompute") if args.planned == "both" else (() if args.planned == "none" else (args.planned,))
    planned = planned_cases(module, hidden, policies)
    cases = (wrapper, native, *planned)
    try:
        planned_correctness = check_planned_correctness(wrapper, planned, dy, **tolerance[args.dtype])
        timings = benchmark(cases, dy, device, warmup=args.warmup, iterations=args.iterations)
        traces = export_traces(cases, dy, device, args.trace_dir) if args.trace_dir else {}
        layouts = [layout.to_dict() for layout in planned[0].block.parameter_layouts] if planned else []
    finally:
        torch.cuda.synchronize(device)
        close_planned(planned)
    properties = torch.cuda.get_device_properties(device)
    return {
        "benchmark": "sonic_moe_direct_native_and_planned_functional",
        "parameters": {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "sonic-moe": package_version("sonic-moe"),
                     "quack-kernels": package_version("quack-kernels"),
                     "triton": package_version("triton")},
        "device": {"index": device.index, "name": properties.name,
                   "capability": list(torch.cuda.get_device_capability(device)),
                   "total_memory_bytes": properties.total_memory},
        "correctness": correctness,
        "planned_correctness": planned_correctness,
        "parameter_layouts": layouts,
        "gradient_leaf_counts": {case.name: len(case.targets) for case in (wrapper, native)},
        "phase_timings_ms": {case.name: timings[case.name] for case in (wrapper, native)},
        "planned_phase_timings_ms": {case.name: timings[case.name] for case in planned},
        "chrome_traces": traces,
        "measurement": {
            "autograd": "eager torch.autograd.grad; fresh forward graph per iteration",
            "native_weights": "Independent packed leaves, prepared once outside timing",
            "wrapper_weights": "Canonical expert matrix leaves, packed on each forward",
            "planned_weights": "ParameterStore.from_plan resident physical packs; FunctionalBlock injects physical leaves",
            "planned_backward": "Includes FunctionalBlock checks and packed FP32 gradient accumulation; recompute also reruns forward",
            "planned_excluded": ["weight initialization/loading", "gradient zeroing", "record release"],
            "warmup": "Correctness and both forward/backward warmups precede all timed samples",
            "timing": "Per-phase synchronization; CUDA events, host submission, and completion wall time",
            "cuda_ms": "Stream elapsed time includes GPU idle gaps caused by host submission",
            "excluded": ["dy creation", "gradient zeroing", "trace collection", "TrainingEngine scheduling",
                         "optimizer", "communication", "offload transfers"],
            "direct_baselines_excluded": ["FunctionalBlock", "recomputation", "gradient accumulation"],
            "interpretation": "Path differences include validation, graph/leaf count, and the reported adapter work. "
                              "They are not isolated packing costs or a full-model overlapped training throughput result",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Keep compiler/autotuner messages off stdout so the report can be redirected.
    with redirect_stdout(sys.stderr):
        report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
