#!/usr/bin/env python3
"""Host BF16/FP32 execution of actual mixed binding schedule functions.

Uses an existing C++17 compiler and typed host buffers, not PyTorch or CUDA.
Checks mixed byte widths, tapes/cache, batch/window replay and summed FP32 dW.
Does not validate GPU compilation, cuBLAS, stream ordering or GPU rounding.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from check_binding_schedule import extract_function


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-sanitize', action='store_true')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        parser.exit(2, 'Existing C++17 compiler required; nothing installed.\n')
    binding = (root/'shared_gdn_cuda/torch/binding.cpp').read_text()
    adapter = (root/'tests/fixtures/mixed_binding_schedule_adapter.cpp').read_text()
    for marker, name in (('// @MIXED_FORWARD@', 'forward_batched_typed'),
                         ('// @MIXED_BACKWARD@', 'backward_batched_typed')):
        if adapter.count(marker) != 1:
            raise RuntimeError('missing or duplicated marker '+marker)
        adapter = adapter.replace(marker, extract_function(binding, name))
    with tempfile.TemporaryDirectory(prefix='gdn-mixed-binding-') as directory:
        directory = Path(directory)
        source, binary = directory/'schedule.cpp', directory/'schedule'
        source.write_text(adapter)
        flags = ['-std=c++17', '-O1', '-g', '-Wall', '-Wextra', '-Werror']
        if not args.no_sanitize:
            flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
        subprocess.run(compiler+flags+['-I', str(root/'shared_gdn_cuda/include'), str(source),
            str(root/'shared_gdn_cuda/src/backend_cpu.cpp'), '-o', str(binary)], check=True)
        print('Sanitizers: '+('disabled' if args.no_sanitize else 'address,undefined'), flush=True)
        subprocess.run([str(binary)], check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
