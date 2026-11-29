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
    "${NVCC:-nvcc}" -std=c++17 -O3 -lineinfo -arch="${GDN_CUDA_ARCH:-sm_120}" -DGDN_WITH_CUDA \
      -Xcompiler=-Wall,-Wextra -I"$project_dir/include" \
      "$project_dir/src/main.cpp" "$project_dir/src/backend_cpu.cpp" \
      "$project_dir/src/backend_cuda.cu" -lcublas -o "$project_dir/build/gdn_cuda"
    ;;
  gradcheck)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/math_gradcheck.cpp" -o "$project_dir/build/gdn_gradcheck"
    "$project_dir/build/gdn_gradcheck"
    ;;
  compact-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/compact_forward_check.cpp" -o "$project_dir/build/gdn_compact_check"
    "$project_dir/build/gdn_compact_check"
    ;;
  mixed-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/mixed_math_check.cpp" "$project_dir/src/backend_cpu.cpp" \
      -o "$project_dir/build/gdn_mixed_check"
    "$project_dir/build/gdn_mixed_check"
    ;;
  batch-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/batch_math_check.cpp" "$project_dir/src/backend_cpu.cpp" \
      -o "$project_dir/build/gdn_batch_check"
    "$project_dir/build/gdn_batch_check"
    ;;
  rule-gradcheck)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/rule_gradcheck.cpp" -o "$project_dir/build/gdn_rule_gradcheck"
    "$project_dir/build/gdn_rule_gradcheck"
    ;;
  workspace-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/workspace_plan_test.cpp" -o "$project_dir/build/gdn_workspace_check"
    "$project_dir/build/gdn_workspace_check"
    ;;
  wy-gradcheck)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/wy_gradcheck.cpp" -o "$project_dir/build/gdn_wy_gradcheck"
    "$project_dir/build/gdn_wy_gradcheck"
    ;;
  wy-backward-tensor-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/wy_backward_tensor_check.cpp" -o "$project_dir/build/gdn_wy_backward_tensor_check"
    "$project_dir/build/gdn_wy_backward_tensor_check"
    ;;
  activation-io-check)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/activation_io_check.cpp" -o "$project_dir/build/gdn_activation_io_check"
    "$project_dir/build/gdn_activation_io_check"
    ;;
  cache-plan)
    "${CXX:-c++}" -std=c++17 -O1 -g -Wall -Wextra -Werror \
      -fsanitize=address,undefined -I"$project_dir/include" \
      "$project_dir/tests/cache_plan_test.cpp" -o "$project_dir/build/gdn_cache_plan"
    "$project_dir/build/gdn_cache_plan"
    ;;
  *) echo "usage: bash shared_gdn_cuda/build.sh cpu|cuda|gradcheck|compact-check|batch-check|mixed-check|rule-gradcheck|wy-gradcheck|workspace-check|wy-backward-tensor-check|activation-io-check|cache-plan" >&2; exit 2 ;;
esac
