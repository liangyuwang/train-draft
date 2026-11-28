#!/usr/bin/env python3
"""Host-thread check of the actual CUDA WY and recurrent kernel bodies, including batch strides.

No CUDA/PyTorch/compiler installation occurs. Tests shared-memory indexing and
CTA barriers against the host WY math; does NOT compile CUDA, run a GPU, prove
inter-CTA races absent, or validate GPU floating point/stream/allocator behavior.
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


def extract(source, name):
    template = "template<int Stage,class T>" if name == "local_stage" else "template<class T>"
    marker = "inline int value_tile(" if name == "value_tile" else template + " __global__ void " + name + "("
    start = source.index(marker)
    opening = source.index("{", start)
    tokens = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[{}]', re.S)
    depth = 0
    for match in tokens.finditer(source, opening):
        if match.group() == "{":
            depth += 1
        elif match.group() == "}":
            depth -= 1
            if depth == 0:
                return source[start:match.end()]
    raise RuntimeError("could not extract kernel " + name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sanitize", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        parser.exit(2, "Existing C++17 compiler required; nothing installed.\n")
    source = (root/"shared_gdn_cuda/include/gdn_wy_cuda.cuh").read_text()
    recurrent = (root/"shared_gdn_cuda/include/gdn_cuda_compute.cuh").read_text()
    adapter = (root/"tests/fixtures/wy_cuda_schedule_adapter.cpp").read_text()
    for marker, name in (("// @WY_VALUE_TILE@", "value_tile"),
                         ("// @WY_LOCAL_KERNEL@", "local_stage"),
                         ("// @WY_FORWARD_KERNEL@", "forward_state_kernel"),
                         ("// @WY_BACKWARD_KERNEL@", "backward_state_kernel")):
        if adapter.count(marker) != 1:
            raise RuntimeError("invalid adapter marker " + marker)
        adapter = adapter.replace(marker, extract(source, name))
    for marker, name in (("// @RECURRENT_FORWARD_KERNEL@", "recurrence_forward_kernel"),
                         ("// @RECURRENT_BACKWARD_KERNEL@", "recurrence_backward_kernel")):
        if adapter.count(marker) != 1:
            raise RuntimeError("invalid adapter marker " + marker)
        adapter = adapter.replace(marker, extract(recurrent, name))
    copy_source = (root/"shared_gdn_cuda/src/backend_cuda.cu").read_text()
    adapter = adapter.replace("// @ROW_COPY_KERNEL@", extract(copy_source, "copy_rows_kernel"))
    with tempfile.TemporaryDirectory(prefix="gdn-wy-cuda-schedule-") as directory:
        directory = Path(directory)
        unit, binary = directory/"schedule.cpp", directory/"schedule"
        unit.write_text(adapter)
        flags = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-pthread"]
        if not args.no_sanitize:
            flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        subprocess.run(compiler + flags + ["-I", str(root/"shared_gdn_cuda/include"),
                       str(unit), "-o", str(binary)], check=True)
        print("Sanitizers: " + ("disabled" if args.no_sanitize else "address,undefined"), flush=True)
        subprocess.run([str(binary)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
