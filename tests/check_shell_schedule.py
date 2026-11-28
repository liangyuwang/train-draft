#!/usr/bin/env python3
"""Execute actual FP32 warp-shell kernel bodies with host shuffle barriers.

No CUDA compilation or GPU speed/rounding inference. Existing C++/stdlib only.
"""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import tempfile


def main():
    root=Path(__file__).resolve().parents[1]
    compiler=shlex.split(os.environ.get('CXX','c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise SystemExit('Existing C++ compiler required; nothing installed.')
    source=(root/'shared_gdn_cuda/include/gdn_shell_cuda.cuh').read_text()
    body=source[source.index('__device__ inline float warp_sum'):source.index('template<class Storage> inline bool forward')]
    template=(root/'tests/fixtures/shell_schedule_adapter.cpp').read_text()
    unit=template.replace('// @SHELL_KERNELS@',body)
    with tempfile.TemporaryDirectory(prefix='gdn-shell-host-') as temp:
        source=Path(temp)/'adapter.cpp';binary=Path(temp)/'adapter'
        source.write_text(unit)
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-fsanitize=address,undefined','-fno-omit-frame-pointer','-pthread',
            '-I',str(root/'shared_gdn_cuda/include'),str(source),'-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)


if __name__=='__main__':main()
