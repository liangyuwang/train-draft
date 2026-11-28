#!/usr/bin/env python3
"""Host adapter for actual mixed CUDA/cuBLAS dispatch and operand packing.

Extracts current gdn_cuda_compute.cuh GEMM helpers. CUDA launches execute as
single-thread grid-stride loops; cuBLAS calls use a column-major CPU adapter.
Checks strides, precision/dtype arguments, packing and workspace bounds. It is
not a CUDA compiler, a hardware rounding emulator or a GPU performance test.
No dependency or toolchain is installed.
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


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-sanitize',action='store_true')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    compiler=shlex.split(os.environ.get('CXX','c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        parser.exit(2,'Existing C++17 compiler required; nothing installed.\n')
    source=(root/'shared_gdn_cuda/include/gdn_cuda_compute.cuh').read_text()
    prefix=source.split('// One cooperative CTA owns',1)[0]
    if prefix==source: raise RuntimeError('CUDA prefix extraction marker missing')
    prefix=re.sub(r'^#include <(?:cuda_runtime.h|cublas_v2.h)>\s*$', '',prefix,flags=re.M)
    prefix=prefix.replace('#pragma once','').replace('__global__','')
    # Kernel arguments and bodies are preserved, including generic lambdas.
    # Only the CUDA launch syntax disappears; every loop has grid-stride form.
    prefix=re.sub(r'<<<.*?>>>','',prefix,flags=re.S)+'\n} } // extracted namespace\n'
    if '<<<' in prefix or '>>>' in prefix: raise RuntimeError('unremoved CUDA launch syntax')
    adapter=(root/'tests/fixtures/mixed_gemm_adapter.cpp').read_text()
    marker='// @EXTRACTED_GEMM_PREFIX@'
    if adapter.count(marker)!=1: raise RuntimeError('adapter extraction marker mismatch')
    unit=adapter.replace(marker,prefix)
    with tempfile.TemporaryDirectory(prefix='gdn-mixed-gemm-') as tmp:
        path=Path(tmp);source_path=path/'mixed.cpp';binary=path/'mixed'
        source_path.write_text(unit)
        # CUDA launch-only variables become unused after launch syntax removal.
        flags=['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror','-Wno-unused-variable','-Wno-unused-parameter']
        if not args.no_sanitize: flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
        subprocess.run(compiler+flags+['-I',str(root/'shared_gdn_cuda/include'),str(source_path),'-o',str(binary)],check=True)
        print('HOST-ONLY mixed GEMM adapter; sanitizers '+('disabled' if args.no_sanitize else 'address,undefined'),flush=True)
        subprocess.run([str(binary)],check=True)
    return 0


if __name__=='__main__': raise SystemExit(main())
