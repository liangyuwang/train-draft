"""Measure the shared nanoGPT smoke model in the training and inference examples."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import math
from pathlib import Path

from examples.model.nanogpt import NanoGPTConfig, build_model
from examples.training.data import SyntheticTokens
from examples.training.session import causal_loss_sum
from ._metrics import gpt_metrics
from tierweave.benchmarking import BenchmarkCase, BenchmarkUnavailable, PreparedBenchmark, compare_tensors
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device


_SMOKE = Path(__file__).resolve().parents[2] / "model/nanogpt/configs/smoke.json"


def _initialized_model(config, attention):
    """Load identical eager weights even if a factory consumes extra random draws."""
    model = build_model(config, attention="eager")
    if attention != "eager":
        weights = model.state_dict()
        model = build_model(config, attention=attention)
        model.load_state_dict(weights)
    return model


def nanogpt_training_case(*, batch_size: int, device: str = "cpu", seed: int = 2026) -> BenchmarkCase:
    """Measure one synthetic microbatch through the tied head, loss and backward."""
    validate_device(device)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    config = NanoGPTConfig.from_json(_SMOKE)
    if config.dropout:
        raise ValueError("The smoke comparison requires deterministic, zero-dropout training")
    rtol, atol = 3e-4, 3e-5

    @contextmanager
    def prepare(name):
        if name not in ("eager", "sdpa"):
            raise ValueError(f"Unknown nanoGPT attention backend {name!r}")
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("The nanoGPT smoke model requires FP32 initialization")
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(target.type, enabled=False):
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.default_generator.manual_seed(seed)
                model = _initialized_model(config, name)
                with closing(SyntheticTokens(config.vocab_size, config.block_size)) as dataset:
                    tokens, targets = dataset.batch("train", batch_size, torch.Generator().manual_seed(seed))
            model.to(target).train()
            model.tie_weights()
            tokens, targets = tokens.to(target), targets.to(target)
            # named_parameters deduplicates the shared token and output weight.
            parameters = dict(model.named_parameters())
            inputs = tuple(parameters.values())
            shapes = {"logits": (*tokens.shape, config.vocab_size), "loss": ()}
            shapes.update({f"{key}_gradient": value.shape for key, value in parameters.items()})

            def run():
                logits = model(tokens)
                loss = causal_loss_sum(logits, targets) / targets.numel()
                gradients = torch.autograd.grad(loss, inputs)
                return logits, loss, *gradients

            def validate(values):
                for (key, shape), value in zip(shapes.items(), values, strict=True):
                    if (not isinstance(value, torch.Tensor) or value.shape != shape
                            or value.device != target or value.dtype != torch.float32):
                        raise ValueError(f"Expected {key} with shape {shape} in FP32 on {target}")
                finite = torch.stack([value.detach().isfinite().all() for value in values]).tolist()
                for key, valid in zip(shapes, finite, strict=True):
                    if not valid:
                        raise ValueError(f"{key} contains nonfinite values")

            def snapshot(values):
                return {key: value.detach().to("cpu", copy=True)
                        for key, value in zip(shapes, values, strict=True)}

            def synchronize():
                if target.type == "cuda":
                    torch.cuda.synchronize(target)

            yield PreparedBenchmark(run=run, synchronize=synchronize, snapshot=snapshot,
                                    validate_sample=validate, metadata=device_metadata(torch, target),
                                    resource_bytes=lambda: {"observed": {
                                        "tensor.parameters": sum(p.nbytes for p in inputs)}})

    def compare(reference, actual):
        if reference.keys() != actual.keys():
            raise ValueError("nanoGPT backends must expose the same unique parameters")
        return tuple(compare_tensors(key, expected, actual[key], rtol=rtol, atol=atol)
                     for key, expected in reference.items())

    return BenchmarkCase(
        name="nanogpt.training", reference="eager", variable="attention",
        metrics=gpt_metrics(config.to_gpt_config(), batch_size, mode="training"),
        timing_scope="one nanoGPT forward, mean next-token cross entropy and backward without optimizer update",
        conditions={"model": asdict(config), "dataset": "SyntheticTokens", "batch_size": batch_size,
                    "seed": seed, "device": device, "dtype": "float32", "rtol": rtol, "atol": atol},
        prepare=prepare, compare=compare, compare_reference=compare,
    )


@contextmanager
def prefix_model(*, branches, prompt_length, steps, page_size, device, seed, **tolerances):
    """Borrow the generation example's engine for a fixed, reproducible prefix trace."""
    validate_device(device)
    try:
        import torch
    except ImportError as error:
        raise BenchmarkUnavailable(str(error)) from error
    from examples.inference.generate import make_engine
    from .inference import prefix_reuse_case

    device = target_device(torch, device)
    config = NanoGPTConfig.from_json(_SMOKE, block_size=prompt_length + steps)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        model = build_model(config, attention="sdpa").float().eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prompt = torch.randint(config.vocab_size, (1, prompt_length), generator=generator, device="cpu")
    continuation = torch.randint(config.vocab_size, (branches, steps), generator=generator, device="cpu")
    pages = branches * math.ceil(config.max_seq_len / page_size)
    with make_engine(model, device=device, max_batch_size=branches, page_size=page_size, num_pages=pages) as engine:
        case = prefix_reuse_case(engine, prompt, continuation, **tolerances)
        yield replace(case, conditions={**case.conditions, **device_metadata(torch, device),
                                        "seed": seed, "model": asdict(config), "attention": "sdpa",
                                        "initialization_dtype": str(torch.get_default_dtype())})
