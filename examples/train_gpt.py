"""Train a tiny causal GPT in an existing PyTorch environment; installs nothing.

Run ``python -m examples.train_gpt --device cpu``. Tokens are synthetic and
targets are shifted once when constructing the microbatches.
"""
from __future__ import annotations

import argparse
from typing import Any


def causal_loss_sum(logits: Any, targets: Any) -> Any:
    """Sum next-token losses; TrainingEngine applies the token normalization."""
    import torch.nn.functional as functional

    return functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--residency", choices=("resident", "streamed"), default="resident")
    parser.add_argument("--activation-policy", choices=("recompute", "retain"), default="recompute")
    parser.add_argument("--attention", choices=("sdpa", "eager", "flash_attn", "flash_attn4"), default="sdpa")
    parser.add_argument("--norm", choices=("rms_norm", "torch_rms_norm", "liger_rms_norm"), default="rms_norm")
    parser.add_argument("--mlp", choices=("gelu", "swiglu", "liger_swiglu", "scattermoe", "sonicmoe"), default="gelu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32",
                        help="Compute-weight dtype; FlashAttention requires float16 or bfloat16")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--microbatches", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.microbatches) < 1:
        parser.error("Steps, batch size and microbatches must be positive")

    import torch
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
    from tierweave.runtime import Executor, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Microbatch, OptimizerConfig, ParameterLayoutSpec,
        ParameterSpec, ParameterStore, TrainingEngine,
    )
    from tierweave.training.adapters import gpt_invocations, collect_parameter_layouts
    from tierweave.training.planning import plan_bucket_layout

    torch.manual_seed(1234)
    config = GPTConfig(vocab_size=64, max_seq_len=16, num_layers=2, hidden_size=32, num_heads=4)
    model = build_gpt(config, components=GPTComponents(attention=args.attention, norm=args.norm, mlp=args.mlp))
    calls = gpt_invocations(model, activation_policy=args.activation_policy)
    policy = Residency(args.residency)
    group = GroupSpec("world", "dp", (0,))
    initial_values = {name: value.detach() for name, value in model.named_parameters()}
    optimizer = OptimizerConfig(kind="adamw", lr=1e-3)
    specs = {name: ParameterSpec(name, residency=policy, optimizer=optimizer, dtype=args.dtype)
             for name in initial_values}
    ready_order = {key: len(calls) - index - 1
                   for index, call in enumerate(calls) for key in call.block.parameter_keys}
    descriptions = [ParameterLayoutSpec(
        name, tuple(value.shape), 0, group.name, residency=policy.value, dtype=args.dtype,
        state_names=("first_moment", "second_moment"), ready_order=ready_order[name],
    ) for name, value in initial_values.items()]
    plan = plan_bucket_layout(descriptions, (group,), rank_stages={0: 0}, bucket_target_bytes=64 << 10,
                              parameter_layouts=collect_parameter_layouts(calls))
    store = ParameterStore.from_plan(plan, specs, initial_values, device=args.device, rank=0,
                                     max_pinned_bytes=64 << 20)
    # FunctionalBlock retains the architecture; ParameterStore owns the weights.
    model.to("meta")
    del initial_values
    try:
        with TorchBackend(args.device) as backend:
            engine = TrainingEngine(store, calls, Executor(backend), config=EngineConfig(max_grad_norm=1.0))
            generator = torch.Generator().manual_seed(5678)
            token_count = args.microbatches * args.batch_size * config.max_seq_len
            for _ in range(args.steps):
                batches = []
                for _ in range(args.microbatches):
                    tokens = torch.randint(config.vocab_size, (args.batch_size, config.max_seq_len + 1),
                                           generator=generator)
                    batches.append(Microbatch(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()))
                result = engine.train_step(batches, causal_loss_sum, loss_scale=1 / token_count)
                print(f"version={result.version} loss={result.local_loss:.6f} "
                      f"step_s={result.execution.elapsed_seconds:.6f}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
