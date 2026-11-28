#!/usr/bin/env python3
"""Run the actual binding schedule on CPU views; no torch/CUDA/package install.

This is a schedule and memory-indexing test. It cannot test PyTorch's allocator,
CUDA stream/event ordering, cuBLAS, cache residency, or extension compilation.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import copy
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
    return extract_body(source, match.start())


def extract_body(source, start):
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
    raise RuntimeError("could not extract binding body at " + str(start))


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
    assert options({})["parallel_shell"] is False
    assert options({"parallel_shell": True})["parallel_shell"] is True
    assert options({"parallel_shell": None}, options({"parallel_shell": True}))["parallel_shell"] is True
    assert options({})["parallel_param_grads"] is True
    assert options({"wy_precision":"bf16x6", "parallel_param_grads":False})["wy_precision"] == "bf16x6"
    assert options({"parallel_param_grads":False})["parallel_param_grads"] is False
    assert options({"wy_precision":"bf16x6"}, options({"gemm":"scalar"}))["gemm"] == "scalar"
    assert options({"wy_precision":"bf16"})["wy_precision"] == "bf16"
    assert options({})["wy_core_precision"] == "bf16x6"
    assert options({"wy_core_precision":"bf16"})["wy_core_precision"] == "bf16"
    assert options({"wy_core_precision":None}, options({"wy_core_precision":"bf16"}))["wy_core_precision"] == "bf16"
    cases = 23
    for key in ("wy_tensor_backward", "wy_tensor_boundary", "wy_parallel_solve"):
        assert options({})[key] is False
        assert options({key: True})[key] is True
        assert options({key: None}, options({key: True}))[key] is True
        cases += 3
    for key, allowed, default in (("wy_value_tile", (0, 1, 2, 4, 8, 16, 32), 0),
                                  ("wy_tensor_warps", (1, 2, 4), 1),
                                  ("param_grad_rows", (128, 256, 512), 256)):
        assert options({})[key] == default
        for value in allowed:
            base = options({key: value})
            original = dict(base)
            assert options({key: None}, base)[key] == value
            assert options({key: default}, base)[key] == default
            assert base == original
            cases += 1
        for value in (-1, 3, 65, 2**31, 1.5, "4"):
            try:
                options({key: value})
            except (TypeError, ValueError):
                cases += 1
            else:
                raise AssertionError("invalid tuning knob accepted: " + repr((key, value)))
    for invalid in ({"wy_precision":"fp16"}, {"wy_core_precision":"fp32"}, {"matmul_precision":"fp16"}, {"allow_tf32":True,"matmul_precision":"bf16"}, {"gemm":"scalar","matmul_precision":"tf32"}, {"recurrence": "scan"}, {"wy_chunk_size": 0}, {"wy_chunk_size": 128},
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


def check_python_session_and_autotune(repo):
    """Execute actual API methods with metadata/plan spies; no tensor runtime."""
    tree = ast.parse((repo/"shared_gdn_cuda/torch/module.py").read_text())
    wanted = {"WeightCacheSession": {"_native_handle", "workspace_size"},
              "SharedGDN": {"autotune", "forward"}}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_backend_options", "_config", "_session_handle"):
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_BACKEND_DEFAULTS" for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in wanted:
            node = copy.deepcopy(node)
            node.bases, node.keywords, node.decorator_list = [], [], []
            node.body = [method for method in node.body if isinstance(method, ast.FunctionDef) and method.name in wanted[node.name]]
            nodes.append(node)
    tune_calls, forward_calls, workspace_calls = [], [], []
    tuning = SimpleNamespace(function=None)
    def tune(*args, **kwargs):
        tune_calls.append((args, kwargs))
        return tuning.function(*args, **kwargs)
    def importer(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "autotune" and level == 1:
            return SimpleNamespace(autotune=tune)
        raise AssertionError("unexpected import from extracted methods: " + name)
    def forward(*args, **kwargs):
        forward_calls.append((args, kwargs))
        return "forward-result"
    namespace = {"math": math, "operator": operator, "native_forward": forward,
                 "__builtins__": dict(vars(builtins), __import__=importer)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "module.py API methods", "exec"), namespace)
    options, Session, Model = namespace["_backend_options"], namespace["WeightCacheSession"], namespace["SharedGDN"]
    cfg = SimpleNamespace(dim=7, heads=2, key_dim=3, value_dim=5, loops=2, conv_size=3, norm_epsilon=1e-5)
    params = SimpleNamespace(device="cuda:0", dtype="bf16", numel=lambda: 91, data_ptr=lambda: 1000)
    class Index:
        def __init__(self, value): self.value = value
        def __index__(self): return self.value
    class Handle:
        def workspace_size(self, *args):
            workspace_calls.append(args)
            return 12345
    session = Session()
    session.parameters, session.options, session._closed, session._handle = params, options({}), False, Handle()
    assert namespace["_session_handle"](None, params, session.options) is None
    assert namespace["_session_handle"](session, params, dict(session.options)) is session._handle
    checks = 2
    def rejects(fn, expected):
        nonlocal checks
        try: fn()
        except expected: checks += 1
        else: raise AssertionError("API accepted an invalid call")
    rejects(lambda: namespace["_session_handle"](object(), params, session.options), TypeError)
    for key, value in (("wy_core_precision", "bf16"), ("wy_precision", "bf16"), ("wy_value_tile", 8), ("wy_tensor_warps", 2), ("param_grad_rows", 128), ("parallel_shell", True),
                       ("wy_tensor_backward", True), ("wy_tensor_boundary", True), ("wy_parallel_solve", True)):
        rejects(lambda: session._native_handle(params, session.options | {key: value}), ValueError)
    for key, value in (("device", "cuda:1"), ("dtype", "fp32"), ("numel", lambda: 90), ("data_ptr", lambda: 1001)):
        altered = SimpleNamespace(**(vars(params) | {key: value}))
        rejects(lambda: session._native_handle(altered, session.options), ValueError)
    assert session.workspace_size(cfg, Index(257), True, Index(8)) == 12345
    assert workspace_calls == [([7, 2, 3, 5, 2, 3], 1e-5, 257, True, 8)]
    assert session.workspace_size(cfg, 1, False) == 12345
    assert workspace_calls[-1][-3:] == (1, False, 1)
    checks += 2
    rejects(lambda: session.workspace_size(cfg, 1.5, False), TypeError)
    rejects(lambda: session.workspace_size(cfg, 1, False, 1.5), TypeError)
    session._closed = True
    rejects(lambda: session.workspace_size(cfg, 1, False), RuntimeError)
    rejects(lambda: session._native_handle(params, session.options), RuntimeError)
    assert len(workspace_calls) == 2
    model = Model()
    original = options({}) | dict(chunk_size=64, window_size=2048, state_stride=1, batch_tile=0)
    model.cfg, model.weight, model.options, model._weight_session = cfg, params, original, None
    previous_report = {"previous": True}
    model.autotune_report = previous_report
    x, initial = object(), object()
    tuned_options = original | {"wy_value_tile": 8, "wy_tensor_warps": 2, "param_grad_rows": 128, "parallel_shell": True}
    plan = SimpleNamespace(options=dict(tuned_options), report={"selected": True})
    def successful(*args, **kwargs):
        assert model.options is original and original["wy_value_tile"] == 0
        assert args == (x, params, cfg, initial)
        assert kwargs == {"phase": "training", "base_options": original, "max_candidates": 5}
        return plan
    tuning.function = successful
    assert model.autotune(x, initial, phase="training", max_candidates=5) is plan
    assert model.options == tuned_options and model.autotune_report == plan.report
    assert original["wy_value_tile"] == 0 and model.options is not original
    assert model.forward(x, initial) == "forward-result"
    assert forward_calls[-1] == ((x, params, cfg, initial), tuned_options | {"session": None})
    checks += 4
    committed, committed_report = model.options, model.autotune_report
    def failure(*args, **kwargs): raise RuntimeError("no candidate passed fixed budgets")
    tuning.function = failure
    rejects(lambda: model.autotune(x, initial), RuntimeError)
    assert model.options is committed and model.autotune_report is committed_report
    checks += 1
    model._weight_session = session
    before = len(tune_calls)
    rejects(lambda: model.autotune(x, initial), RuntimeError)
    assert len(tune_calls) == before and model.options is committed and model.autotune_report is committed_report
    checks += 1
    print("Pure Python session/workspace/autotune API checks: " + str(checks), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sanitize", action="store_true",
                        help="disable default AddressSanitizer + UndefinedBehaviorSanitizer")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    check_python_options(repo)
    check_python_session_and_autotune(repo)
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
    for marker, signature in (("// @BINDING_SAME_OPTIONS@", "bool same_options("),
                              ("// @BINDING_CONFIGURATION@", "gdn::Config configuration("),
                              ("// @BINDING_WORKSPACE_SIZE@", "    Size workspace_size(")):
        if fixture.count(marker) != 1:
            raise RuntimeError("adapter must contain exactly one " + marker)
        fixture = fixture.replace(marker, extract_body(binding, binding.index(signature)))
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
