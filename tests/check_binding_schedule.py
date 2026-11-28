#!/usr/bin/env python3
"""Run the actual binding schedule on CPU views; no torch/CUDA/package install.

This is a schedule and memory-indexing test. It cannot test PyTorch's allocator,
CUDA stream/event ordering, cuBLAS, cache residency, or extension compilation.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile


def extract_function(source, name):
    marker = "template<class T> std::vector<Tensor> " + name + "("
    start = source.index(marker)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sanitize", action="store_true",
                        help="disable default AddressSanitizer + UndefinedBehaviorSanitizer")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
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
