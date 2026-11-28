"""Explicit in-place extension build. Never invokes pip or downloads packages."""
from __future__ import annotations
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="12.0", help="TORCH_CUDA_ARCH_LIST, default RTX 5090 SM120")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--force", action="store_true", help="recompile all extension sources even if timestamps are unchanged")
    args = parser.parse_args(argv)
    for dependency in ("torch", "setuptools"):
        if importlib.util.find_spec(dependency) is None:
            parser.exit(2, "Missing %s; build not performed and nothing was installed.\n" % dependency)
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, CUDAExtension, BuildExtension
    from setuptools import setup
    if not CUDA_HOME or not (Path(CUDA_HOME)/"bin"/"nvcc").is_file():
        parser.exit(2, "nvcc/CUDA_HOME unavailable; build not performed and nothing was installed.\n")
    root = Path(__file__).resolve().parents[1]
    repo = root.parent
    os.environ["TORCH_CUDA_ARCH_LIST"] = args.arch
    os.chdir(repo)
    # setuptools' ordinary compiler path avoids introducing a ninja dependency.
    options = ["-O0", "-g"] if args.debug else ["-O3"]
    headers = sorted(str(path) for path in (root/"include").rglob("*")
                     if path.is_file() and path.suffix in (".h", ".hpp", ".cuh"))
    build_args = ["build_ext", "--inplace", "--build-temp", str(root/"build"/"torch")]
    if args.force:
        build_args.append("--force")
    setup(
        name="shared-gdn-cuda-local", version="0.1.0", packages=[],
        ext_modules=[CUDAExtension(
            name="shared_gdn_cuda._C",
            sources=[str(root/"torch"/"binding.cpp"), str(root/"src"/"backend_cuda.cu"), str(root/"torch"/"rule_cuda.cu")],
            include_dirs=[str(root/"include")],
            depends=headers,
            libraries=["cublas"],
            extra_compile_args={"cxx": options+["-std=c++17"],
                                "nvcc": options+["-std=c++17", "-lineinfo"]},
        )],
        cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
        script_args=build_args,
    )
    print("Built shared_gdn_cuda._C for architecture %s; GPU numerical tests have not run." % args.arch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
