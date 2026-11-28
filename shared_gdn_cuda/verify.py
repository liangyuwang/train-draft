#!/usr/bin/env python3
"""Dependency-free native GDN regression tests using identical weights/inputs.

The oracle is the independently written Python mathematical reference and the
checked-in upstream-source fixture. CPU execution exercises the shared CUDA
arithmetic functions, but does not validate CUDA compilation or device code.
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from shared_gdn.core import Config, LayerState, make_parameters
from shared_gdn.runtime import Cache, new_cache
from shared_gdn import official_reference as reference


PARAMETER_ORDER = (
    "in_norm", "out_norm", "q", "k", "v", "gate", "out", "dt_proj",
    "beta", "beta_bias", "A_log", "D", "dt_bias", "conv_q", "conv_k", "conv_v",
)


def flatten(value):
    if isinstance(value, (list, tuple)):
        return [number for child in value for number in flatten(child)]
    return [float(value)]


def parameter_vector(params):
    return [float(number) for name in PARAMETER_ORDER for number in params[name]]


def state_size(cfg):
    return cfg.heads * cfg.key_dim * cfg.value_dim + (cfg.conv_size-1) * cfg.heads * (2*cfg.key_dim+cfg.value_dim)


def state_vector(state, cfg):
    result = flatten(state.state)
    for history, width in ((state.conv_q, cfg.heads*cfg.key_dim),
                           (state.conv_k, cfg.heads*cfg.key_dim),
                           (state.conv_v, cfg.heads*cfg.value_dim)):
        result += [0.0]*((cfg.conv_size-1-len(history))*width)
        result += flatten(history)
    assert len(result) == state_size(cfg)
    return result


def cache_vector(layers, cfg):
    return [number for state in layers for number in state_vector(state, cfg)]


def state_mask(state, cfg):
    """Padding is storage, not an original differentiable cache argument."""
    result = [True]*(cfg.heads*cfg.key_dim*cfg.value_dim)
    for history, width in ((state.conv_q, cfg.heads*cfg.key_dim),
                           (state.conv_k, cfg.heads*cfg.key_dim),
                           (state.conv_v, cfg.heads*cfg.value_dim)):
        result += [False]*((cfg.conv_size-1-len(history))*width)
        result += [True]*(len(history)*width)
    return result


def cache_from_vector(vector, cfg, position, history_length=None):
    if len(vector) != cfg.loops*state_size(cfg):
        raise AssertionError("native cache size mismatch")
    history_length = min(cfg.conv_size-1, position) if history_length is None else history_length
    offset = 0
    layers = []
    for _ in range(cfg.loops):
        state = []
        for _ in range(cfg.heads):
            head = []
            for _ in range(cfg.key_dim):
                head.append(vector[offset:offset+cfg.value_dim])
                offset += cfg.value_dim
            state.append(head)
        histories = []
        for width in (cfg.heads*cfg.key_dim, cfg.heads*cfg.key_dim, cfg.heads*cfg.value_dim):
            rows = []
            for _ in range(cfg.conv_size-1):
                rows.append(vector[offset:offset+width])
                offset += width
            histories.append(rows[-history_length:] if history_length else [])
        layers.append(LayerState(state, *histories))
    return Cache(position, layers)


def seeded_state(state, rng, scale=0.2):
    def populate(tree):
        return [populate(x) for x in tree] if isinstance(tree, list) else rng.uniform(-scale, scale)
    return LayerState(*(populate(getattr(state, name)) for name in ("state", "conv_q", "conv_k", "conv_v")))


def random_cache(cfg, rng, history_length):
    layers = []
    for _ in range(cfg.loops):
        state = [[[rng.uniform(-0.15, 0.15) for _ in range(cfg.value_dim)]
                  for _ in range(cfg.key_dim)] for _ in range(cfg.heads)]
        histories = [[[rng.uniform(-0.3, 0.3) for _ in range(width)] for _ in range(history_length)]
                     for width in (cfg.heads*cfg.key_dim, cfg.heads*cfg.key_dim, cfg.heads*cfg.value_dim)]
        layers.append(LayerState(state, *histories))
    return Cache(history_length, layers)


@dataclass
class Case:
    name: str
    cfg: Config
    params: dict
    inputs: list
    initial: Cache
    dy: list
    final_seeds: list
    expected: object
    gradient: object = None
    frozen: dict = None


def random_case(name, cfg, length, seed, history_length=0, train=True, seed_cache=True):
    rng = random.Random(seed)
    params = make_parameters(cfg, seed=seed+1)
    params["in_norm"] = [rng.uniform(0.7, 1.3) for _ in range(cfg.dim)]
    params["out_norm"] = [rng.uniform(0.7, 1.3) for _ in range(cfg.value_dim)]
    # A disabled D skip must stay disabled even with arbitrary registered D.
    params["D"] = [rng.uniform(2.0, 5.0) for _ in range(cfg.heads)]
    inputs = [[rng.uniform(-0.8, 0.8) for _ in range(cfg.dim)] for _ in range(length)]
    initial = random_cache(cfg, rng, history_length)
    dy = [[rng.uniform(-0.3, 0.3) for _ in range(cfg.dim)] for _ in range(length)]
    expected = reference.forward(inputs, params, cfg, cache=initial)
    final_seeds = [seeded_state(layer, rng, 0.15 if seed_cache else 0.0) for layer in expected.cache.layers]
    gradient = reference.gradients(inputs, params, cfg, dy, cache=initial,
                                   final_state_grads=final_seeds) if train else None
    return Case(name, cfg, params, inputs, initial, dy, final_seeds, expected, gradient)


def fixture_case():
    path = PROJECT / "shared_gdn/fixtures/official_same_weights.json"
    frozen = json.loads(path.read_text())
    cfg = Config(**frozen["configuration"])
    params = reference.from_official_state_dict(frozen["state_dict"], cfg)
    initial = new_cache(cfg)
    expected = reference.forward(frozen["inputs"], params, cfg)
    final_seeds = [seeded_state(layer, random.Random(0), 0.0) for layer in expected.cache.layers]
    gradient = reference.gradients(frozen["inputs"], params, cfg, frozen["output_cotangents"])
    return Case("official_same_weights_fixture", cfg, params, frozen["inputs"], initial,
                frozen["output_cotangents"], final_seeds, expected, gradient, frozen)


def write_case(path, case, chunk, stride, mode):
    cfg = case.cfg
    header = (cfg.dim, cfg.heads, cfg.key_dim, cfg.value_dim, cfg.loops, cfg.conv_size,
              len(case.inputs), chunk, stride, mode)
    with open(path, "wb") as stream:
        stream.write(b"GDNCASE1")
        stream.write(struct.pack("<10Qd", *header, cfg.norm_epsilon))
        for vector in (parameter_vector(case.params), flatten(case.inputs), cache_vector(case.initial.layers, cfg),
                       flatten(case.dy), cache_vector(case.final_seeds, cfg)):
            packed = array("d", vector)
            if sys.byteorder != "little":
                packed.byteswap()
            packed.tofile(stream)


def compare(actual, expected, precision, label, mask=None):
    actual, expected = list(actual), list(expected)
    if len(actual) != len(expected):
        raise AssertionError("%s: size %d != %d" % (label, len(actual), len(expected)))
    atol, rtol = ((3e-9, 2e-9) if precision == "double" else (5e-4, 3e-3))
    maximum, ratio = 0.0, 0.0
    for i, (a, b) in enumerate(zip(actual, expected)):
        if mask is not None and not mask[i]:
            continue
        if not math.isfinite(a) or not math.isfinite(b):
            raise AssertionError("%s[%d]: non-finite value" % (label, i))
        error = abs(a-b)
        allowed = atol+rtol*abs(b)
        maximum = max(maximum, error)
        ratio = max(ratio, error/allowed)
        if error > allowed:
            raise AssertionError("%s[%d]: actual %.17g expected %.17g; abs %.3g > %.3g" %
                                 (label, i, a, b, error, allowed))
    return {"max_abs_error": maximum, "max_tolerance_fraction": ratio}


class Suite:
    def __init__(self, args, directory):
        self.args = args
        self.directory = Path(directory)
        self.results = []
        self.workspace_observations = {}

    def check_schedule(self, case, precision, chunk, stride, mode, stats):
        n, cfg = len(case.inputs), case.cfg
        capacity = min(n, 1 if mode == 2 else chunk)
        chunks = (n+capacity-1)//capacity if n else 0
        expected = {
            "chunks": chunks,
            "parameter_scalars": len(parameter_vector(case.params)),
            "cache_scalars": cfg.loops*state_size(cfg),
            "forward_layer_calls": chunks*cfg.loops,
            "backward_layer_calls": chunks*cfg.loops if mode == 1 else 0,
            "hidden_checkpoint_scalars": (cfg.loops+1)*n*cfg.dim if mode == 1 else 0,
            "state_checkpoint_scalars": cfg.loops*state_size(cfg)*(1+(chunks-1)//stride) if n and mode == 1 else 0,
            "recomputed_tokens": cfg.loops*(n+capacity*sum(c % stride for c in range(chunks))) if mode == 1 else 0,
        }
        for name, value in expected.items():
            if stats.get(name) != value:
                raise AssertionError("%s schedule %s: %r != %r" % (case.name, name, stats.get(name), value))
        workspace = stats.get("workspace_scalars", -1)
        if (n and workspace <= 0) or (not n and workspace != 0):
            raise AssertionError("invalid workspace size")
        key = (tuple(asdict(cfg).values()), capacity, mode == 1)
        previous = self.workspace_observations.setdefault(key, (n, workspace))
        if previous[1] != workspace:
            raise AssertionError("workspace grew with context length for the same config/chunk capacity: %r vs %r" %
                                 (previous, (n, workspace)))

    def invoke(self, case, precision, chunk, stride=1, mode=1, optimized=False):
        source = self.directory / "case.bin"
        output = self.directory / "result.json"
        write_case(source, case, chunk, stride, mode)
        output.unlink(missing_ok=True)
        command = [str(self.args.binary), "--input", str(source), "--output", str(output),
                   "--precision", precision, "--backend", self.args.backend,
                   "--recurrence", self.args.recurrence, "--wy-chunk-size", str(self.args.wy_chunk_size)]
        if optimized in (True, "both", "overlap"):
            command += ["--overlap"]
        if optimized in (True, "both", "cache"):
            command += ["--cache-weights"]
        start = time.monotonic()
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=self.args.timeout)
        if result.returncode:
            raise AssertionError("native command failed (%d): %s\n%s\n%s" %
                                 (result.returncode, " ".join(command), result.stdout[-4000:], result.stderr[-4000:]))
        response = json.loads(output.read_text())
        if response.get("backend") != self.args.backend or response.get("precision") != precision:
            raise AssertionError("native runner did not report the requested backend/precision")
        if self.args.recurrence == "wy" and mode != 2 and min(len(case.inputs), chunk) > 1:
            if response.get("weight_cache", {}).get("wy_forward_calls", 0) < 1:
                raise AssertionError("forced WY case did not execute WY")
        response["process_seconds"] = time.monotonic()-start
        return response

    def check(self, case, precision, chunk, stride=1, mode=1, optimized=False, suffix=""):
        response = self.invoke(case, precision, chunk, stride, mode, optimized)
        self.check_schedule(case, precision, chunk, stride, mode, response.get("stats", {}))
        metrics = {}
        metrics["outputs"] = compare(response["outputs"], flatten(case.expected.outputs), precision, case.name+" outputs")
        metrics["cache"] = compare(response["cache"], cache_vector(case.expected.cache.layers, case.cfg),
                                   precision, case.name+" cache")
        if mode == 1:
            if case.gradient is None:
                raise AssertionError("missing gradient oracle")
            metrics["dx"] = compare(response["dx"], flatten(case.gradient.dx), precision, case.name+" dx")
            metrics["dparams"] = compare(response["dparams"], parameter_vector(case.gradient.dparams),
                                         precision, case.name+" dparams")
            mask = [valid for state in case.initial.layers for valid in state_mask(state, case.cfg)]
            metrics["dinitial"] = compare(response["dinitial"], cache_vector(case.gradient.dinitial, case.cfg),
                                          precision, case.name+" dinitial", mask)
            if case.frozen is not None:
                metrics["frozen_outputs"] = compare(response["outputs"], flatten(case.frozen["expected_outputs"]),
                                                     precision, case.name+" frozen outputs")
                metrics["frozen_dx"] = compare(response["dx"], flatten(case.frozen["expected_input_gradients"]),
                                                precision, case.name+" frozen dx")
                frozen_dp = reference.from_official_state_dict(case.frozen["expected_parameter_gradients"], case.cfg)
                metrics["frozen_dparams"] = compare(response["dparams"], parameter_vector(frozen_dp),
                                                     precision, case.name+" frozen dparams")
        elif any(response.get(name) for name in ("dx", "dparams", "dinitial")):
            raise AssertionError("inference unexpectedly returned gradients")
        record = {"name": case.name+suffix, "precision": precision, "configuration": asdict(case.cfg),
                  "length": len(case.inputs), "chunk_size": chunk, "state_checkpoint_stride": stride,
                  "mode": ("prefill", "train", "decode")[mode], "optimized": bool(optimized),
                  "overlap": optimized in (True, "both", "overlap"),
                  "cache_weights": optimized in (True, "both", "cache"),
                  "metrics": metrics, "native_stats": response.get("stats", {}),
                  "recurrence_stats": response.get("weight_cache", {}),
                  "process_seconds": response["process_seconds"]}
        self.results.append(record)
        print("PASS %-38s %6s %-7s chunk=%d stride=%d%s" %
              (case.name+suffix, precision, record["mode"], chunk, stride,
               " "+("both" if optimized is True else str(optimized)) if optimized else ""), flush=True)
        return response

    def continuation(self, case, precision, prefix_length, optimized=False):
        prefix = case.inputs[:prefix_length]
        expected_prefix = reference.forward(prefix, case.params, case.cfg, cache=case.initial)
        prefix_case = Case(case.name+"_prefix", case.cfg, case.params, prefix, case.initial,
                           case.dy[:prefix_length], [seeded_state(s, random.Random(1), 0) for s in expected_prefix.cache.layers],
                           expected_prefix)
        before = self.check(prefix_case, precision, 3, mode=0, optimized=optimized)
        count = min(case.cfg.conv_size-1, len(case.initial.layers[0].conv_q)+prefix_length)
        carried = cache_from_vector(before["cache"], case.cfg, case.initial.position+prefix_length, count)
        tail_inputs = case.inputs[prefix_length:]
        tail_expected = reference.forward(tail_inputs, case.params, case.cfg, cache=carried)
        tail = Case(case.name+"_decode_continuation", case.cfg, case.params, tail_inputs, carried,
                    case.dy[prefix_length:], [seeded_state(s, random.Random(2), 0) for s in tail_expected.cache.layers],
                    tail_expected)
        after = self.check(tail, precision, 7, mode=2, optimized=optimized)
        combined = before["outputs"]+after["outputs"]
        self.results[-1]["metrics"]["combined_full_prefill"] = compare(
            combined, flatten(case.expected.outputs), precision, case.name+" prefill/decode continuation")
        self.results[-1]["metrics"]["combined_final_cache"] = compare(
            after["cache"], cache_vector(case.expected.cache.layers, case.cfg), precision, case.name+" continuation cache")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).parent/"build/gdn_cpu")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--recurrence", choices=("recurrent", "wy", "auto"), default="recurrent")
    parser.add_argument("--wy-chunk-size", type=int, choices=(16, 32, 64), default=32)
    parser.add_argument("--precision", choices=("double", "float", "both"), default="both")
    parser.add_argument("--long-length", type=int, default=32768)
    parser.add_argument("--backward-length", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        parser.error("native executable does not exist: "+str(args.binary))
    if args.long_length < 0 or args.backward_length < 0:
        parser.error("lengths must be non-negative; 0 disables a long-context check")
    started = time.monotonic()
    precisions = ("double", "float") if args.precision == "both" else (args.precision,)
    fixture = fixture_case()
    # >8 KiB of FP32 weights and >=16 tokens exercise CUDA matrix-tile paths;
    # the 19-token chunk also has partial rows/columns and a partial K tile.
    tiled_case = random_case("tiled_projection_shape", Config(24, 2, 6, 12, 2, 4), 19, 107, 3)
    cases = [
        random_case("multihead_nonzero_state", Config(6, 2, 2, 3, 3, 4), 9, 101, 3),
        random_case("partial_conv_history", Config(4, 1, 3, 2, 2, 4), 7, 102, 1),
        random_case("conv_kernel_one", Config(5, 1, 2, 4, 2, 1), 8, 103),
        random_case("one_token_cache_vjp", Config(4, 2, 2, 2, 3, 4), 1, 104, 3),
        random_case("empty_sequence_identity", Config(4, 1, 2, 2, 2, 4), 0, 105, 2),
        random_case("scalar_head", Config(3, 1, 1, 1, 1, 2), 6, 106, 1),
    ]
    long_cfg = Config(4, 1, 2, 2, 2, 4)
    bounded_case = random_case("bounded_workspace_short", long_cfg, 129, 303, 3, train=False) if args.long_length >= 127 else None
    long_case = random_case("long_context_forward", long_cfg, args.long_length, 301, 3, train=False) if args.long_length else None
    backward_case = random_case("long_context_full_bptt", long_cfg, args.backward_length, 302, 3) if args.backward_length else None
    with tempfile.TemporaryDirectory(prefix="gdn-native-verify-") as directory:
        suite = Suite(args, directory)
        for precision in precisions:
            for chunk, stride in ((5, 1), (2, 1), (1, 3)):
                suite.check(fixture, precision, chunk, stride)
            for case in cases:
                suite.check(case, precision, max(1, len(case.inputs)), 1)
                suite.check(case, precision, 2, 3)
            for chunk in (16, 19):
                suite.check(tiled_case, precision, chunk, 2)
            suite.check(cases[0], precision, 3, mode=0)
            suite.check(cases[0], precision, 3, mode=2)
            for prefix_length in (1, 4):
                suite.continuation(cases[0], precision, prefix_length)
            if backward_case:
                suite.check(backward_case, precision, 17, 3)
                suite.check(backward_case, precision, 64, 1)
            if long_case:
                if bounded_case:
                    suite.check(bounded_case, precision, 127, mode=0)
                suite.check(long_case, precision, 127, mode=0)
                suite.check(long_case, precision, 61, mode=2)
            if args.backend == "cuda":
                for optimized in ("cache", "overlap", "both"):
                    suite.check(fixture, precision, 2, 1, optimized=optimized)
                    for chunk in (16, 19):
                        suite.check(tiled_case, precision, chunk, 2, optimized=optimized)
                suite.continuation(cases[0], precision, 4, optimized="both")
                if backward_case:
                    suite.check(backward_case, precision, 17, 3, optimized="both")
        maxima = {}
        for result in suite.results:
            by_precision = maxima.setdefault(result["precision"], {})
            for name, metrics in result["metrics"].items():
                by_precision[name] = max(by_precision.get(name, 0.0), metrics["max_abs_error"])
        report = {
            "passed": True, "backend": args.backend, "binary": str(args.binary),
            "recurrence": args.recurrence, "wy_chunk_size": args.wy_chunk_size,
            "precisions": list(precisions), "elapsed_seconds": time.monotonic()-started,
            "cases_run": len(suite.results), "long_context_length": args.long_length,
            "backward_length": args.backward_length,
            "max_absolute_errors": maxima,
            "oracle": "independent Python mathematical port plus frozen upstream-source-body fixture; same explicit weights and inputs",
            "native_pytorch_fla_executed": False,
            "gpu_execution_verified": args.backend == "cuda",
            "cpu_result_limit": "CPU runs share arithmetic functions with CUDA kernels; they do not validate device compilation, synchronization, residency, performance, or GPU rounding",
            "tolerances": {"double": {"atol": 3e-9, "rtol": 2e-9}, "float": {"atol": 5e-4, "rtol": 3e-3}},
            "results": suite.results,
        }
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({key: report[key] for key in ("passed", "backend", "cases_run", "elapsed_seconds", "gpu_execution_verified")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
