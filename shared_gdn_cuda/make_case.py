#!/usr/bin/env python3
"""Write a native case for CUDA profiling/sanitizers, using only the stdlib."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

from verify import (Case, Config, fixture_case, make_parameters, new_cache,
                    parameter_vector, state_size, write_case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true", help="export the checked-in official same-weight fixture")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--key-dim", type=int, default=12)
    parser.add_argument("--value-dim", type=int, default=24)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--conv-size", type=int, default=4)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--state-stride", type=int, default=2)
    parser.add_argument("--mode", choices=("prefill", "train", "decode"), default="train")
    parser.add_argument("--seed", type=int, default=733)
    args = parser.parse_args()
    if args.length < 0 or args.chunk_size < 1 or args.state_stride < 1:
        parser.error("length must be nonnegative; chunk size and stride must be positive")
    if args.fixture:
        case = fixture_case()
    else:
        cfg = Config(args.dim, args.heads, args.key_dim, args.value_dim, args.loops, args.conv_size)
        rng = random.Random(args.seed)
        x = [[rng.uniform(-0.5, 0.5) for _ in range(cfg.dim)] for _ in range(args.length)]
        dy = [[rng.uniform(-0.1, 0.1) for _ in range(cfg.dim)] for _ in range(args.length)]
        case = Case("profile_input", cfg, make_parameters(cfg, args.seed), x, new_cache(cfg),
                    dy, new_cache(cfg).layers, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_case(args.output, case, args.chunk_size, args.state_stride,
               ("prefill", "train", "decode").index(args.mode))
    print(json.dumps({"path": str(args.output.resolve()), "configuration": asdict(case.cfg),
                      "length": len(case.inputs), "parameter_scalars": len(parameter_vector(case.params)),
                      "cache_scalars": case.cfg.loops*state_size(case.cfg),
                      "note": "Generated input only; no GPU execution or performance measurement."}, indent=2))


if __name__ == "__main__":
    main()
