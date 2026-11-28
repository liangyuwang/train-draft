#!/usr/bin/env python3
"""Host-only check of actual WY WMMA operand/index/store code and direct/compensated arithmetic.

Extracts the real kernels and emulates each warp with a scalar matrix adapter.
Multiwarp CTAs use host threads with actual reusable CTA barriers and disjoint
cooperative loading lanes; this checks cross-warp data sharing on the host.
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


def kernel(source, multi=False):
    marker = ('template<int Stage,int Product,int Warps,bool Direct=false> __global__ void multi_product_kernel(' if multi else
              'template<int Stage,int Product,bool Direct=false> __global__ void product_kernel(')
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
                if multi:
                    # Each host thread represents one whole warp. Distribute
                    # cooperative A entries across logical warps exactly once.
                    body=body.replace('for (unsigned at=threadIdx.x;at<256;at+=32*Warps)',
                                      'for (unsigned at=warp;at<256;at+=Warps)')
                    body=body.replace('__shared__ __align__(32)', 'alignas(32) static')
                body=body.replace('const auto aa=operand_parts<Direct>(', 'host_count_a(); const auto aa=operand_parts<Direct>(')
                body=body.replace('const auto bb=operand_parts<Direct>(', 'host_count_b(); const auto bb=operand_parts<Direct>(')
                return body.replace('at+=32','++at')
    raise RuntimeError('kernel extraction failed')


def main():
    root=Path(__file__).resolve().parents[1]
    compiler=shlex.split(os.environ.get('CXX','c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise SystemExit('Existing C++ compiler required; nothing installed.')
    source_text=(root/'shared_gdn_cuda/include/gdn_wy_tensor.cuh').read_text()
    body=kernel(source_text)+'\n'+kernel(source_text,multi=True)
    template=(root/'tests/fixtures/wy_tensor_schedule_adapter.cpp').read_text()
    unit=template.replace('// @WY_TENSOR_KERNEL@',body)
    with tempfile.TemporaryDirectory(prefix='gdn-wy-wmma-host-') as temp:
        source=Path(temp)/'adapter.cpp'; binary=Path(temp)/'adapter'
        source.write_text(unit)
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-fsanitize=address,undefined','-fno-omit-frame-pointer','-pthread',
            '-I',str(root/'shared_gdn_cuda/include'),str(source),'-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)


if __name__=='__main__':
    main()
