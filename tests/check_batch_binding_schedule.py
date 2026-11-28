#!/usr/bin/env python3
"""Run actual batched binding schedules against independent CPU GDN samples.

Uses only an existing C++17 compiler and Python standard library. No torch/CUDA
is imported or installed. Checks indexing, replay and shared gradient summation;
CUDA event order, allocator behavior and GPU compilation remain unverified.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from check_binding_schedule import check_python_options, extract_function


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sanitize", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    check_python_options(repo)
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        parser.exit(2, "An existing C++17 compiler is required; nothing was installed.\n")
    binding = (repo/"shared_gdn_cuda/torch/binding.cpp").read_text()
    shared = (repo/"tests/fixtures/binding_schedule_adapter.cpp").read_text()
    # Reuse the minimal Tensor/WeightSession host adapters, not the legacy test
    # schedule or its expectations. Functions below come verbatim from binding.
    source_text = shared[:shared.index("// @BINDING_FORWARD@")]
    source_text += extract_function(binding, "forward_batched_typed") + "\n\n"
    source_text += extract_function(binding, "backward_batched_typed") + "\n\n"
    source_text += (repo/"tests/fixtures/batch_binding_schedule_adapter.cpp").read_text()
    with tempfile.TemporaryDirectory(prefix="gdn-batch-binding-schedule-") as directory:
        directory = Path(directory)
        source, executable = directory/"schedule.cpp", directory/"schedule"
        source.write_text(source_text)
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
