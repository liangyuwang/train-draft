"""Periodic scalar controls and explicit no-update steps with one training engine.

Run in an existing PyTorch environment::

    python -m examples.train_step_behavior --device cpu --steps 6 --skip-every 3

No optional kernel library is imported or installed. Model parameters still
participate in backward on no-update steps; optimizer state and counters do not
advance. The training/storage epoch advances after every successful step.
"""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--skip-every", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1 or args.skip_every < 1:
        parser.error("steps and skip-every must be positive")

    import torch
    from tierweave.core import current_step_context
    from tierweave.runtime import Executor, Residency, TorchBackend
    from tierweave.training import (Microbatch, OptimizerConfig, ParameterSpec, ParameterStore,
                                   StepBehavior, StepField, TrainingEngine)
    from tierweave.training.adapters import gpt_invocations

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 4)

        def forward(self, value):
            context = current_step_context()
            gain = 1.0 if context is None else context.values["gain"]
            return self.projection(value) * gain

    torch.manual_seed(71)
    model = Model()
    store = ParameterStore(device=args.device, max_pinned_bytes=1 << 20)
    try:
        settings = OptimizerConfig(kind="adamw", lr=0.01, weight_decay=0.1)
        for name, value in model.named_parameters():
            store.register(ParameterSpec(name, dtype="float32", residency=Residency.RESIDENT,
                                         optimizer=settings), value.detach())
        calls = gpt_invocations(model, activation_policy="recompute")
        model.to("meta")
        behavior = StepBehavior(runtime={"gain": StepField("float", 1.0)})
        with TorchBackend(args.device) as backend:
            engine = TrainingEngine(store, calls, Executor(backend), behavior=behavior)
            engine.register_phase("no_update", behavior=StepBehavior(
                runtime=behavior.runtime, update_parameters=False))
            for step in range(args.steps):
                gain = 0.5 if step % 2 else 1.0
                phase = "no_update" if (step + 1) % args.skip_every == 0 else "default"
                batch = Microbatch(torch.randn(2, 4), torch.zeros(2, 4))
                result = engine.train_step((batch,), lambda output, target: (output - target).square().mean(),
                                           phase=phase, controls={"gain": gain})
                count = next(iter(store.entries.values())).optimizer_step
                print(f"step_index={step} phase={phase} gain={gain} version={result.version} "
                      f"optimizer_updates={count} loss={result.local_loss:.6f}")
            print(f"cached_templates={len(engine._plan_cache)}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
