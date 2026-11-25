#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-cpu}"
mkdir -p "$project_dir/build"
case "$mode" in
  cpu)
    "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Wpedantic \
      -I"$project_dir/include" "$project_dir/src/main.cpp" \
      "$project_dir/src/backend_cpu.cpp" -o "$project_dir/build/gdn_cpu"
    ;;
  cuda)
    if ! command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
      echo 'nvcc is not installed. Nothing will be installed; GPU build was not performed.' >&2
      exit 2
    fi
    "${NVCC:-nvcc}" -std=c++17 -O3 -lineinfo -arch=sm_120 -DGDN_WITH_CUDA \
      -Xcompiler=-Wall,-Wextra -I"$project_dir/include" \
      "$project_dir/src/main.cpp" "$project_dir/src/backend_cpu.cpp" \
      "$project_dir/src/backend_cuda.cu" -o "$project_dir/build/gdn_cuda"
    ;;
  gradcheck)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/math_gradcheck.cpp" -o "$project_dir/build/gdn_gradcheck"
    "$project_dir/build/gdn_gradcheck"
    ;;
  rule-gradcheck)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/rule_gradcheck.cpp" -o "$project_dir/build/gdn_rule_gradcheck"
    "$project_dir/build/gdn_rule_gradcheck"
    ;;
  *) echo "usage: bash shared_gdn_cuda/build.sh cpu|cuda|gradcheck|rule-gradcheck" >&2; exit 2 ;;
esac
