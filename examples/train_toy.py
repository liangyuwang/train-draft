"""Run only in an existing PyTorch environment; this script installs nothing."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--residency", choices=("resident", "streamed", "mixed"), default="mixed")
    parser.add_argument("--activation-policy", default="recompute",
                        help="recompute, retain, or a comma-separated policy per block")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--trace", help="Write last step host-observed Chrome trace JSON")
    parser.add_argument("--profile-runtime", action="store_true",
                        help="Measure host staging/lock waits and CUDA transfer-lane durations")
    args = parser.parse_args()
    if min(args.width, args.depth, args.batch_size, args.microbatches, args.steps) < 1:
        parser.error("All dimensions and counts must be positive")
    from tierweave.training import EngineConfig, TrainingEngine
    from tierweave.runtime import Executor
    from tierweave.runtime import TorchBackend
    from .toy_model import loss_sum, make_batches, make_blocks

    store, calls = make_blocks(device=args.device, width=args.width, depth=args.depth,
                               residency=args.residency, dtype=args.dtype,
                               activation_policy=args.activation_policy)
    with TorchBackend(args.device, profile=args.profile_runtime) as backend:
        engine = TrainingEngine(store, calls, Executor(backend),
                                config=EngineConfig(max_grad_norm=1.0))
        for step in range(args.steps):
            batches = make_batches(args.microbatches, args.width, args.batch_size,
                                   seed=100 + step, dtype=args.dtype)
            result = engine.train_step(batches, loss_sum,
                loss_scale=1 / (args.microbatches * args.batch_size * args.width))
            print(f"version={result.version} loss={result.local_loss:.6f} "
                  f"step_s={result.execution.elapsed_seconds:.6f} pinned_peak={store.pool.peak_bytes}")
        if args.trace:
            result.execution.write_trace(args.trace)


if __name__ == "__main__":
    main()
