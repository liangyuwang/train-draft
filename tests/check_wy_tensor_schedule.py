#!/usr/bin/env python3
"""Host-only check of actual WY WMMA operand/index/store code and six-product arithmetic.

Extracts the real kernel and emulates one whole warp with a scalar matrix adapter.
Does not compile CUDA or validate real WMMA accumulation order, warp execution,
occupancy, or performance. No packages or tools are installed.
"""
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import tempfile


def kernel(source):
    marker = 'template<int Stage,int Product> __global__ void product_kernel('
    start = source.index(marker)
    opening = source.index('{',start)
    depth=0
    for m in re.finditer(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|[{}]', source[opening:], re.S):
        if m.group()=='{': depth+=1
        elif m.group()=='}':
            depth-=1
            if depth==0:
                body=source[start:opening+m.end()]
                # A single logical thread emulates the full 32-lane warp;
                # full-size fragments cover all 256 output cells in this adapter.
                return body.replace('at+=32','++at')
    raise RuntimeError('kernel extraction failed')


def main():
    root=Path(__file__).resolve().parents[1]
    compiler=shlex.split(os.environ.get('CXX','c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise SystemExit('Existing C++ compiler required; nothing installed.')
    body=kernel((root/'shared_gdn_cuda/include/gdn_wy_tensor.cuh').read_text())
    template=(root/'tests/fixtures/wy_tensor_schedule_adapter.cpp').read_text()
    unit=template.replace('// @WY_TENSOR_KERNEL@',body)
    with tempfile.TemporaryDirectory(prefix='gdn-wy-wmma-host-') as temp:
        source=Path(temp)/'adapter.cpp'; binary=Path(temp)/'adapter'
        source.write_text(unit)
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-fsanitize=address,undefined','-fno-omit-frame-pointer',
            '-I',str(root/'shared_gdn_cuda/include'),str(source),'-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)


if __name__=='__main__':
    main()
