#!/usr/bin/env python3
"""Host check of actual CUDA-backend workspace and reduction dispatch source.

Compiles selected methods verbatim with a launch spy. CUDA hardware, runtime,
PyTorch, stream concurrency and Tensor Core execution are not tested here.
"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def method(source, signature):
    start = source.index(signature)
    opening = source.index('{', start)
    depth = 1
    end = opening+1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end].replace(' override', '')


def main():
    compiler = shutil.which(os.environ.get('CXX', 'c++'))
    if compiler is None:
        raise SystemExit('Existing C++ compiler unavailable; nothing installed.')
    source = (ROOT/'shared_gdn_cuda/src/backend_cuda.cu').read_text()
    methods = '\n'.join(method(source, signature) for signature in (
        'bool use_param_reduction(', 'bool use_parallel_shell(', 'bool use_tensor_wy(',
        'bool direct_local(', 'bool direct_core(', 'bool use_tensor_gradients(', 'bool use_tensor_boundary(', 'bool use_parallel_solve(', 'std::size_t workspace_size('))
    start = source.index('            bool reduced=false;')
    stop = source.index('            if (!reduced)', start)
    dispatch = source[start:stop]
    skip = next(line.strip() for line in source.splitlines()
                if 'const bool skip_matrices=phase==7' in line)
    wrapper = '''#pragma once
namespace gdn {
template<class T,class Storage> struct ProbeImpl {
    BackendOptions options_;
    MatmulPrecision precision_;
    WeightCacheStats stats_;
    int compute_=19;
    explicit ProbeImpl(const BackendOptions& options):options_(options),
        precision_(resolved_matmul_precision<T,Storage>(options)) {}
'''+methods+'''
    bool dispatch(int phase,bool tiled,bool cublas_done,const Config& cfg,int tokens,
        std::size_t batches,int wc,T* workspace,T* parameter_grad) {
        const Storage* input=nullptr;
        const T* initial_state=nullptr;
'''+skip+'\n'+dispatch+'''
        return reduced;
    }
};
}
template<class T,class Storage> using Probe=gdn::ProbeImpl<T,Storage>;
'''
    with tempfile.TemporaryDirectory(prefix='gdn-optimization-dispatch-') as folder:
        directory = Path(folder)
        extracted = directory/'actual_methods.hpp'
        extracted.write_text(wrapper)
        binary = directory/'dispatch_check'
        subprocess.run([compiler,'-std=c++17','-O1','-g','-Wall','-Wextra','-Werror',
                        '-fsanitize=address,undefined',
                        '-I'+str(ROOT/'shared_gdn_cuda/include'),
                        '-DGDN_OPTIMIZATION_DISPATCH_METHODS="'+str(extracted)+'"',
                        str(ROOT/'tests/fixtures/optimization_dispatch_adapter.cpp'),
                        '-o',str(binary)],check=True)
        subprocess.run([str(binary)],check=True)
    print('HOST ONLY: actual backend methods with launch spy; no CUDA/GPU execution.')


if __name__ == '__main__':
    main()
