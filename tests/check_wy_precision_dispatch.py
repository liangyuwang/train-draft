#!/usr/bin/env python3
"""Host execution of actual WY forward/backward dispatch wrappers using launch spies.

Only CUDA launch syntax is removed; production wrapper conditions/arguments and
shared-memory planning remain intact. Spies verify independent precision routes,
stage ordering and rejection before mutation. This is not CUDA compilation.
"""
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import tempfile


def extract(source, marker):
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
    raise RuntimeError('unclosed production body: '+marker)


def main():
    root = Path(__file__).resolve().parents[1]
    source = (root/'shared_gdn_cuda/include/gdn_wy_cuda.cuh').read_text()
    boundary = (root/'shared_gdn_cuda/include/gdn_wy_boundary_tensor.cuh').read_text()
    fixture = (root/'tests/fixtures/wy_precision_dispatch_adapter.cpp').read_text()
    body = '\n'.join(extract(source, marker) for marker in (
        'inline wy::Shape shape(', 'inline int value_tile(',
        'template<class T> inline void forward(', 'template<class T> inline void backward('))
    # Preserve every actual wrapper branch and argument; only replace launch
    # syntax with ordinary calls to identically shaped spies.
    body = re.sub(r'<<<[^;]*?>>>', '', body, flags=re.S)
    packed = extract(boundary, 'template<int Warps,bool Direct=false> struct')+';'
    shared = extract(boundary, 'inline std::size_t shared_bytes(')
    unit = fixture.replace('// @BOUNDARY_PACKED@', packed).replace('// @BOUNDARY_SHARED@', shared).replace('// @DISPATCH@', body)
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    if not compiler or shutil.which(compiler[0]) is None:
        raise SystemExit('Existing C++ compiler required; nothing installed.')
    with tempfile.TemporaryDirectory(prefix='gdn-wy-dispatch-host-') as temp:
        source_path, binary = Path(temp)/'adapter.cpp', Path(temp)/'adapter'
        source_path.write_text(unit)
        subprocess.run(compiler+['-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
            '-Wno-unused-variable','-fsanitize=address,undefined','-fno-omit-frame-pointer',
            '-I',str(root/'shared_gdn_cuda/include'),str(source_path),'-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)


if __name__ == '__main__':
    main()
