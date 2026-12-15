"""Deterministic local inputs and whole-model PyTorch references for complete updates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
from tierweave.training import Microbatch


@dataclass(frozen=True)
class StepInputs:
    batches: tuple[Microbatch, ...]
    loss: Callable
    reference_loss: Callable
    scale: float


def _squared_error(output, target):
    return (output - target).square().sum()


def _prime_loss(output, target):
    return (output * target).sum()


def _token_loss(logits, targets):
    from torch.nn.functional import cross_entropy

    return cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum")


def _token_reference(logits, targets):
    from torch.nn.functional import nll_loss

    return nll_loss(logits.float().log_softmax(-1).transpose(1, 2), targets, reduction="sum")


def linear_workload(torch, width, microbatches, batch_size, seed):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = torch.nn.Linear(width, width, device="cpu", dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    x, y = torch.empty((2, microbatches, batch_size, width), device="cpu",
                       dtype=torch.float32).uniform_(-1, 1, generator=generator)
    # One nonzero row gives exactly representable gradients in both storage formats.
    inputs, targets = torch.zeros_like(x), torch.zeros_like(y)
    inputs[0, 0].fill_(1 / 8)
    targets[0, 0].fill_(1 / 16)
    prime = StepInputs(tuple(Microbatch(a, b) for a, b in zip(inputs, targets)), _prime_loss,
                       lambda output, target: torch.dot(output.flatten(), target.flatten()), 1.0)
    measured = StepInputs(tuple(Microbatch(a, b) for a, b in zip(x, y)), _squared_error,
                          lambda output, target: torch.nn.functional.mse_loss(output, target, reduction="sum"),
                          1 / x.numel())
    return model, prime, measured


def gpt_workload(torch, config: GPTConfig, microbatches, batch_size, seed, *, zero_prime=False):
    # GPT components initialize in the process default dtype. Casting after
    # initialization cannot reproduce the seeded FP32 weights.
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The GPT benchmark requires torch.float32 as the default dtype for initialization")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        model = build_gpt(config, GPTComponents(attention="sdpa")).train()
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)

    def step():
        tokens = torch.randint(config.vocab_size, (microbatches, batch_size, config.max_seq_len + 1),
                               generator=generator, device="cpu")
        batches = tuple(Microbatch(t[:, :-1].contiguous(), t[:, 1:].contiguous()) for t in tokens)
        return StepInputs(batches, _token_loss, _token_reference, 1 / (microbatches * batch_size * config.max_seq_len))

    prime, measured = step(), step()
    if zero_prime:
        # A full backward with zero cotangent keeps the first FP32 AdamW update
        # identical across precision policies while warming the actual execution plan.
        prime = StepInputs(prime.batches, lambda output, _: output.float().sum() * 0,
                           lambda output, _: (output.float() * 0).sum(), prime.scale)
    return model, prime, measured


def _derivatives(torch, model, parameters, step, target, grad_dtype, weight_dtype):
    # Run the unsplit forward and full autograd graph, independent of block
    # injection, rematerialization, accumulation and the task scheduler.
    operands = {key: value.to(device=target, dtype=weight_dtype, copy=True).requires_grad_()
                for key, value in parameters.items()}
    gradients = {key: torch.zeros_like(value, dtype=grad_dtype) for key, value in parameters.items()}
    loss = 0.0
    for batch in step.batches:
        prediction = torch.func.functional_call(model, operands, (batch.input.to(target),), strict=True)
        scaled = step.reference_loss(prediction, batch.target.to(target)) * step.scale
        loss += scaled.item()
        derivatives = torch.autograd.grad(scaled, tuple(operands.values()))
        for key, derivative in zip(parameters, derivatives, strict=True):
            gradients[key] = (gradients[key].float() + derivative.cpu()).to(grad_dtype)
    return loss, gradients


def adamw_reference(torch, model, initial, prime, measured, target, config, grad_dtype, weight_dtype, start):
    """Two eager updates with independent per-addition rounding and unfused CPU AdamW."""
    parameters = {key: value.detach().clone() for key, value in initial.items()}
    optimizer = torch.optim.AdamW(parameters.values(), lr=config.lr, weight_decay=config.weight_decay,
                                  betas=(config.beta1, config.beta2), eps=config.eps, foreach=False, fused=False)

    def advance(step):
        loss, gradients = _derivatives(torch, model, parameters, step, target, grad_dtype, weight_dtype)
        for key, value in parameters.items():
            value.grad = gradients[key].float()
        optimizer.step()
        return loss, gradients

    advance(prime)
    expected = {}
    for key, value in parameters.items():
        state = optimizer.state[value]
        expected[f"start.{key}.master"] = value.clone()
        expected[f"start.{key}.first_moment"] = state["exp_avg"].clone()
        expected[f"start.{key}.second_moment"] = state["exp_avg_sq"].clone()
        # Check the first update independently, then evaluate the second from the
        # observed starting state. Tiny first-step rounding differences otherwise
        # perturb the next gradients, particularly near AdamW's epsilon.
        value.copy_(start[f"start.{key}.master"])
        state["exp_avg"].copy_(start[f"start.{key}.first_moment"])
        state["exp_avg_sq"].copy_(start[f"start.{key}.second_moment"])
    loss, gradients = advance(measured)
    expected["loss"] = torch.tensor(loss, dtype=torch.float64, device="cpu")
    for key, value in parameters.items():
        state = optimizer.state[value]
        expected.update({f"{key}.gradient": gradients[key],
                         f"{key}.first_moment": state["exp_avg"], f"{key}.second_moment": state["exp_avg_sq"],
                         f"{key}.master": value})
    return expected
