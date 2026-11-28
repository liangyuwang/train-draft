#!/usr/bin/env python3
"""Host execution of actual fused boundary WMMA kernels with a scalar adapter.

Whole host threads emulate warps with real CTA barriers. The shared pack and
kernel indexing are unchanged; scalar MMA does not validate GPU rounding,
CUDA compilation, real warp execution, occupancy, or speed. No installs.
"""
from pathlib import Path
import os, re, shlex, shutil, subprocess, tempfile


def main():
    root=Path(__file__).resolve().parents[1]
    compiler=shlex.split(os.environ.get('CXX','c++'))
    if not compiler or not shutil.which(compiler[0]):
        raise SystemExit('An existing C++ compiler is required; nothing installed.')
    source=(root/'shared_gdn_cuda/include/gdn_wy_boundary_tensor.cuh').read_text()
    body=source[source.index('template<int Warps,bool Direct=false> struct'):source.index('inline std::size_t shared_bytes')]
    # One host thread emulates all lanes of one logical warp.
    body=body.replace('for(unsigned at=threadIdx.x;at<256;at+=32*Warps)',
                      'for(unsigned at=threadIdx.x/32;at<256;at+=Warps)')
    body=body.replace('at+=32)', '++at)')
    body=body.replace('at=threadIdx.x;at<s.k*value_width;at+=32*Warps',
                      'at=threadIdx.x/32;at<s.k*value_width;at+=Warps')
    body=body.replace('at=threadIdx.x;at<s.length(b)*value_width;at+=32*Warps',
                      'at=threadIdx.x/32;at<s.length(b)*value_width;at+=Warps')
    body=body.replace('__shared__ Packed<Warps,Direct> packed;', 'static Packed<Warps,Direct> packed;')
    body=body.replace('extern __shared__ double storage[];', 'extern double storage[];')
    body+=source[source.index('inline std::size_t shared_bytes'):source.index('template<bool Backward,int Warps,bool Direct=false> inline void launch')]
    adapter=(root/'tests/fixtures/wy_boundary_tensor_adapter.cpp').read_text()
    with tempfile.TemporaryDirectory(prefix='gdn-boundary-wmma-host-') as temp:
        src=Path(temp)/'test.cpp';exe=Path(temp)/'test'
        src.write_text(adapter.replace('// @BOUNDARY_KERNELS@',body))
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-fsanitize=address,undefined','-fno-omit-frame-pointer','-pthread',
            '-I',str(root/'shared_gdn_cuda/include'),str(src),'-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)

if __name__=='__main__':main()
