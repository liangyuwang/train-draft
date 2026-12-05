#!/usr/bin/env bash
# Launch nanoGPT from any working directory using an existing Python environment.
# Navigation: launcher environment below; all arguments go to nanogpt.training.train.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${script_dir}/../../.."

python_bin="${PYTHON:-python}"
nodes="${NNODES:-1}"
workers="${NPROC_PER_NODE:-1}"
node_rank="${NODE_RANK:-0}"
for count in "$nodes" "$workers"; do
    if [[ ! "$count" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' 'NNODES and NPROC_PER_NODE must be positive integers' >&2
        exit 2
    fi
done
if [[ ! "$node_rank" =~ ^(0|[1-9][0-9]*)$ ]] || (( node_rank >= nodes )); then
    printf '%s\n' 'NODE_RANK must be an integer in [0, NNODES)' >&2
    exit 2
fi

launch=(-m torch.distributed.run --nnodes "$nodes" --nproc-per-node "$workers")
if (( nodes == 1 )); then
    launch+=(--standalone)
else
    : "${MASTER_ADDR:?Set MASTER_ADDR for multi-node training}"
    launch+=(--node-rank "$node_rank" --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29500}")
fi
exec "$python_bin" "${launch[@]}" -m examples.nanogpt.training.train "$@"
