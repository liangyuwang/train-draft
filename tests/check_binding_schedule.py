#!/usr/bin/env python3
"""Run the actual binding schedule on CPU views; no torch/CUDA/package install.

This is a schedule and memory-indexing test. It cannot test PyTorch's allocator,
CUDA stream/event ordering, cuBLAS, cache residency, or extension compilation.
"""
from __future__ import annotations

import argparse
import ast
import math
import operator
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from types import SimpleNamespace


def extract_function(source, name):
    match = re.search(r"template<class T(?:,class A=T)?> std::vector<Tensor> " + re.escape(name) + r"\(", source)
    if match is None: raise RuntimeError("missing binding function: " + name)
    start = match.start()
    opening = source.index("{", start)
    # Ignore braces in comments/quoted strings while finding the function end.
    tokens = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]', re.S)
    depth = 0
    for match in tokens.finditer(source, opening):
        if match.group() == "{":
            depth += 1
        elif match.group() == "}":
            depth -= 1
            if depth == 0:
                return source[start:match.end()]
    raise RuntimeError("could not extract binding function: " + name)


def check_python_options(repo):
    """Execute the actual pure option/schedule helpers without importing torch."""
    tree = ast.parse((repo/"shared_gdn_cuda/torch/module.py").read_text())
    nodes = [node for node in tree.body if
             (isinstance(node, ast.FunctionDef) and node.name in ("_backend_options", "_window_schedule", "_batch_schedule", "cache_shape")) or
             (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_BACKEND_DEFAULTS" for t in node.targets))]
    namespace = {"math": math, "operator": operator}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "module.py option helpers", "exec"), namespace)
    options, schedule = namespace["_backend_options"], namespace["_window_schedule"]
    assert options({})["recurrence"] == "auto"
    assert options({})["wy_chunk_size"] == 32
    assert options({})["wy_min_tokens"] == 256
    assert schedule(64, 0, 3) == (64, 3)
    assert schedule(64, 2048, 3) == (2048, 3)
    assert schedule(64, 1, 1) == (1, 1)
    assert options({})["matmul_precision"] == "auto"
    for precision in ("auto", "fp32", "tf32", "bf16"):
        assert options({"matmul_precision":precision})["matmul_precision"] == precision
    assert options({})["wy_precision"] == "fp32"
    assert options({})["parallel_param_grads"] is True
    assert options({"wy_precision":"bf16x6", "parallel_param_grads":False})["wy_precision"] == "bf16x6"
    assert options({"parallel_param_grads":False})["parallel_param_grads"] is False
    assert options({"wy_precision":"bf16x6"}, options({"gemm":"scalar"}))["gemm"] == "scalar"
    cases = 16
    for invalid in ({"wy_precision":"bf16"}, {"matmul_precision":"fp16"}, {"allow_tf32":True,"matmul_precision":"bf16"}, {"gemm":"scalar","matmul_precision":"tf32"}, {"recurrence": "scan"}, {"wy_chunk_size": 0}, {"wy_chunk_size": 128},
                    {"wy_chunk_size": 16.5}, {"wy_min_tokens": 0}, {"wy_min_tokens": 2**31}):
        try:
            options(invalid)
        except (TypeError, ValueError):
            cases += 1
        else:
            raise AssertionError("invalid backend options accepted: " + str(invalid))
    for invalid in ((0, 2048, 1), (64, -1, 1), (64, 2**31, 1), (64, 2048, 0), (64, 2.5, 1)):
        try:
            schedule(*invalid)
        except (TypeError, ValueError):
            cases += 1
        else:
            raise AssertionError("invalid window schedule accepted: " + str(invalid))
    batch = namespace["_batch_schedule"]
    cache = namespace["cache_shape"]
    cfg = SimpleNamespace(loops=3, heads=2, key_dim=4, value_dim=5, conv_size=3)
    assert cache(cfg) == (3, 92)
    assert cache(cfg, 0) == (3, 0, 92)
    assert cache(cfg, 16) == (3, 16, 92)
    assert batch(0) == 0 and batch(1) == 1 and batch(16) == 16
    cases += 6
    for invalid in (-1, 2**31, 1.5):
        for helper in (batch, lambda value: cache(cfg, value)):
            try:
                helper(invalid)
            except (TypeError, ValueError):
                cases += 1
            else:
                raise AssertionError("invalid batch size/capacity accepted: " + str(invalid))
    print("Pure Python window/batch/backend option checks: " + str(cases), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sanitize", action="store_true",
                        help="disable default AddressSanitizer + UndefinedBehaviorSanitizer")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    check_python_options(repo)
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        parser.exit(2, "An existing C++17 compiler is required; nothing was installed.\n")
    binding = (repo/"shared_gdn_cuda/torch/binding.cpp").read_text()
    fixture = (repo/"tests/fixtures/binding_schedule_adapter.cpp").read_text()
    for marker, name in (("// @BINDING_FORWARD@", "forward_typed"),
                         ("// @BINDING_BACKWARD@", "backward_typed")):
        if fixture.count(marker) != 1:
            raise RuntimeError("adapter must contain exactly one " + marker)
        fixture = fixture.replace(marker, extract_function(binding, name))
    with tempfile.TemporaryDirectory(prefix="gdn-binding-schedule-") as directory:
        directory = Path(directory)
        source, executable = directory/"schedule.cpp", directory/"schedule"
        source.write_text(fixture)
        flags = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra"]
        if not args.no_sanitize:
            flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        subprocess.run(compiler + flags + ["-I", str(repo/"shared_gdn_cuda/include"),
                       str(source), str(repo/"shared_gdn_cuda/src/backend_cpu.cpp"),
                       "-o", str(executable)], check=True)
        print("Sanitizers: " + ("disabled" if args.no_sanitize else "address,undefined"), flush=True)
        subprocess.run([str(executable)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
