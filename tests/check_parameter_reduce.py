#!/usr/bin/env python3
"""Compile the actual CUDA reduction bodies as host schedule adapters.

No packages/CUDA runtime are installed or used. This checks arithmetic,
ownership, indexing, workspace guards and deterministic reduction against the
original serial phase 7/FP64; it cannot validate CUDA compilation or GPU speed.
"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'shared_gdn_cuda/include/gdn_parameter_reduce.cuh'


def main():
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if compiler is None:
        raise SystemExit('Existing C++ compiler unavailable; nothing installed.')
    text = SOURCE.read_text()
    start = text.index('template<class T,class Storage> __global__ void partial_kernel(')
    stop = text.index('// Caller owns stream-ordered scratch', start)
    body = text[start:stop]
    with tempfile.TemporaryDirectory(prefix='gdn-parameter-reduce-') as folder:
        directory = Path(folder)
        adapter = directory / 'cuda_adapter.hpp'
        adapter.write_text('''#pragma once
#define __global__
struct FakeDim { unsigned x=0; };
inline FakeDim blockIdx,threadIdx,blockDim,gridDim;
namespace gdn { namespace parameter_reduce_cuda {
'''+body+'''\n} }
#undef __global__
''')
        binary = directory / 'parameter_reduce_check'
        subprocess.run([compiler, '-std=c++17', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                        '-fsanitize=address,undefined',
                        '-I'+str(ROOT/'shared_gdn_cuda/include'),
                        '-DGDN_PARAMETER_REDUCE_CUDA_ADAPTER="'+str(adapter)+'"',
                        str(ROOT/'shared_gdn_cuda/tests/parameter_reduce_test.cpp'),
                        '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
    print('HOST ONLY: actual CUDA kernel bodies; no CUDA compilation, GPU or Tensor Core validation.')


if __name__ == '__main__':
    main()
