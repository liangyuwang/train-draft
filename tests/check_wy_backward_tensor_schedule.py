#!/usr/bin/env python3
"""Execute the real backward CUDA kernel bodies with a host WMMA adapter.

One host thread models one logical warp; real CTA barriers test shared packing
and 1/2/4-warp ownership. This is not CUDA compilation or hardware validation.
Only the installed C++ compiler and Python standard library are used.
"""
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import sys


def kernel(source, marker):
    start = source.index(marker)
    opening = source.index('{', start)
    depth = 0
    for token in re.finditer(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|[{}]', source[opening:], re.S):
        if token.group() == '{':
            depth += 1
        elif token.group() == '}':
            depth -= 1
            if depth == 0:
                return source[start:opening+token.end()]
    raise RuntimeError('kernel extraction failed: '+marker)


def main():
    root = Path(__file__).resolve().parents[1]
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise SystemExit('Existing C++ compiler required; nothing installed.')
    with_boundary = '--with-boundary' in sys.argv[1:]
    if any(arg != '--with-boundary' for arg in sys.argv[1:]):
        raise SystemExit('usage: check_wy_backward_tensor_schedule.py [--with-boundary]')
    source = (root/'shared_gdn_cuda/include/gdn_wy_backward_tensor.cuh').read_text()
    body = kernel(source, 'template<bool Local,int Warps,bool Direct=false> __global__ void fused_products(')
    body = body.replace('for (unsigned at=threadIdx.x;at<256;at+=32*Warps)',
                        'for (unsigned at=warp;at<256;at+=Warps)')
    body = body.replace('const wy_tensor::OperandParts<Direct> parts[3]=',
                        'host_count_a(); const wy_tensor::OperandParts<Direct> parts[3]=')
    body = body.replace('const wy_tensor::OperandParts<Direct> parts[2]=',
                        'host_count_b(); const wy_tensor::OperandParts<Direct> parts[2]=')
    body = body.replace('__shared__ __align__(32)', 'alignas(32) static').replace('at+=32', '++at')
    start = source.index('namespace wm = nvcuda::wmma;')
    helpers = source[start:source.index('#endif', start)]
    scalar = kernel(source, '__global__ inline void scalar_gradients(')
    # Reuse the project's adapter, not an independently rewritten MMA model.
    prelude = (root/'tests/fixtures/wy_tensor_schedule_adapter.cpp').read_text().split(
        'namespace gdn { namespace wy_tensor {')[0]
    prelude = prelude.replace('#include "gdn_wy_tensor_math.hpp"',
                              '#include "gdn_wy_backward_tensor_math.hpp"')
    prelude = prelude.replace('#define __global__', '#define __device__\n#define __global__')
    prelude = prelude.replace('static Index blockIdx{0},gridDim{1};',
                              'static Index blockIdx{0},gridDim{1},blockDim{128};')
    fixture = (root/'tests/fixtures/wy_backward_tensor_schedule_adapter.cpp').read_text()
    boundary_unit = ''
    if with_boundary:
        boundary_source = (root/'shared_gdn_cuda/include/gdn_wy_boundary_tensor.cuh').read_text()
        boundary_body = boundary_source[boundary_source.index('template<int Warps,bool Direct=false> struct'):
                                        boundary_source.index('inline std::size_t shared_bytes')]
        boundary_body = boundary_body.replace('for(unsigned at=threadIdx.x;at<256;at+=32*Warps)',
            'for(unsigned at=threadIdx.x/32;at<256;at+=Warps)').replace('at+=32)', '++at)')
        boundary_body = boundary_body.replace('at=threadIdx.x;at<s.k*value_width;at+=32*Warps',
            'at=threadIdx.x/32;at<s.k*value_width;at+=Warps')
        boundary_body = boundary_body.replace('at=threadIdx.x;at<s.length(b)*value_width;at+=32*Warps',
            'at=threadIdx.x/32;at<s.length(b)*value_width;at+=Warps')
        boundary_body = boundary_body.replace('__shared__ Packed<Warps,Direct> packed;', 'static Packed<Warps,Direct> packed;')
        boundary_body = boundary_body.replace('extern __shared__ double storage[];', 'extern double storage[];')
        boundary_fixture = (root/'tests/fixtures/wy_boundary_tensor_adapter.cpp').read_text()
        begin = boundary_fixture.index('namespace gdn { namespace wy_cooperative {')
        end = boundary_fixture.index('std::size_t cases=0,checks=0;', begin)
        boundary_unit = boundary_fixture[begin:end].replace('// @BOUNDARY_KERNELS@', boundary_body)
        boundary_unit += boundary_fixture[boundary_fixture.index('template<bool Backward,bool Direct=false> void boundary('):
                                          boundary_fixture.index('struct Data {')]
        prelude = '#define GDN_HOST_COMBINED_BOUNDARY 1\n#include "gdn_wy_boundary_tensor_math.hpp"\n'+prelude
    unit = prelude+boundary_unit+'\nnamespace gdn { namespace wy_backward_tensor {\n'+helpers+body+scalar+'\n} }\n'+fixture
    with tempfile.TemporaryDirectory(prefix='gdn-wy-bwd-wmma-host-') as temp:
        source_path = Path(temp)/'adapter.cpp'
        binary = Path(temp)/'adapter'
        source_path.write_text(unit)
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-Wno-unknown-pragmas','-fsanitize=address,undefined','-fno-omit-frame-pointer','-pthread',
            '-I',str(root/'shared_gdn_cuda/include'),str(source_path),'-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)


if __name__ == '__main__':
    main()
