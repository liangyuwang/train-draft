"""Compare one CPU AdamW update from identical, nonempty optimizer states."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial

from tierweave.core.comparison import parameter_rate
from tierweave.benchmarking import (
    BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark, compare_tensors,
)
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore, get_optimizer
from tierweave.training.state.optimizer_buckets import plan_cpu_optimizer_work


_ATOL = {"master": 1e-7, "first_moment": 2e-8, "second_moment": 1e-12}
_RTOL = 1e-6


def _formula(config, step, gradient, master, first_moment, second_moment):
    """Evaluate decoupled decay and bias correction in FP64, rounding only at step boundaries."""
    grad = gradient.double()
    first = config.beta1 * first_moment.double() + (1 - config.beta1) * grad
    second = config.beta2 * second_moment.double() + (1 - config.beta2) * grad.square()
    numerator = first / (1 - config.beta1 ** step)
    denominator = (second / (1 - config.beta2 ** step)).sqrt() + config.eps
    updated = master.double() * (1 - config.weight_decay * config.lr) - config.lr * numerator / denominator
    return {"master": updated.float(), "first_moment": first.float(), "second_moment": second.float()}


def _inputs(torch, config, shape, seed, *, accuracy=True):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def draw():
        return torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(-1, 1, generator=generator)

    master, prime, gradient = draw(), draw(), draw()
    zero = torch.zeros_like(master)
    start = _formula(config, 1, prime, master, zero, zero)
    return start, gradient, _formula(config, 2, gradient, **start) if accuracy else None


def _torch_update(torch, config, start, gradient, metadata):
    masters = [torch.empty_like(value) for value in start["master"]]
    settings = {"foreach": False, "fused": False}
    optimizer = torch.optim.AdamW(masters, lr=config.lr, weight_decay=config.weight_decay, eps=config.eps,
                                  betas=(config.beta1, config.beta2), **settings)
    metadata.update(implementation="torch.optim.AdamW.step", settings=settings)
    for master in masters:
        master.grad = torch.empty_like(master)
        optimizer.state[master].update(step=torch.empty((), dtype=torch.float32, device="cpu"),
                                       exp_avg=torch.empty_like(master), exp_avg_sq=torch.empty_like(master))

    def reset():
        for index, master in enumerate(masters):
            state = optimizer.state[master]
            master.copy_(start["master"][index])
            master.grad.copy_(gradient[index])
            state["step"].fill_(1)
            state["exp_avg"].copy_(start["first_moment"][index])
            state["exp_avg_sq"].copy_(start["second_moment"][index])

    def read(step):
        for master in masters:
            state = optimizer.state[master]
            if state["step"].item() != step:
                raise RuntimeError("Incorrect AdamW step counter")
            yield master.grad, {"master": master, "first_moment": state["exp_avg"],
                                "second_moment": state["exp_avg_sq"]}

    return reset, optimizer.step, read


def _tierweave_update(store, config, start, gradient, metadata):
    from tierweave.training.optimizers.adamw import has_fused_cpu_adamw

    for index, master in enumerate(start["master"]):
        store.register(ParameterSpec(f"matrix_{index}", optimizer=config, dtype="float32",
                                     gradient_residency="cpu"), master)
    work = plan_cpu_optimizer_work(store.buckets.values(), store.rank, lambda key: store.entries[key].spec.optimizer,
                                   target_bytes=start["master"].nbytes)
    if len(work) != 1 or work[0].keys != tuple(store.entries):
        raise RuntimeError("Expected one local AdamW group covering every matrix in order")
    group, = work
    metadata.update(implementation="ParameterStore.apply_cpu_adamw", recipe=get_optimizer(config).recipe,
                    group_elements=group.numel, environment={"fused_cpu_kernel_available": has_fused_cpu_adamw()})
    checkpoint = store.state_dict()
    for index, saved in enumerate(checkpoint["parameters"].values()):
        saved["version"] = saved["optimizer_step"] = 1
        for field, value in saved["optimizer_state"].items():
            value.copy_(start[field][index])

    def reset():
        store.load_state_dict(checkpoint)
        store.begin_step(1)
        for key, value in zip(group.keys, gradient, strict=True):
            store.gradient(key).copy_(value)

    def run():
        return store.apply_cpu_adamw(group, 1, 1.0)

    def read(step):
        for entry in store.entries.values():
            if entry.version != 1 or entry.master_version != step or entry.optimizer_step != step:
                raise RuntimeError("Incorrect AdamW master version or step counter")
            yield entry.gradient, {"master": entry.master, **entry.optimizer_state}

    return reset, run, read


@contextmanager
def _local_update(name, torch, config, start, gradient, metadata):
    if name == "torch_adamw":
        yield _torch_update(torch, config, start, gradient, metadata)
        return
    store = ParameterStore(device="cpu")
    try:
        yield _tierweave_update(store, config, start, gradient, metadata)
    except BaseException as error:
        try:
            store.close()
        except BaseException as cleanup_error:
            raise error from cleanup_error
        raise
    else:
        store.close()


def adamw_case(*, matrices: int = 4, rows: int = 32, columns: int = 64,
               device: str = "cpu", seed: int = 2026) -> BenchmarkCase:
    """Compare a local TierWeave AdamW group to an unfused PyTorch parameter group."""
    shape = (matrices, rows, columns)
    if any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("matrices, rows and columns must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    validate_device(device)
    config = OptimizerConfig(kind="adamw", lr=0.001, weight_decay=0.02)

    @contextmanager
    def prepare(name, *, accuracy=True):
        if name not in ("torch_adamw", "tierweave_adamw"):
            raise ValueError(f"Unknown AdamW implementation {name!r}")
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        if target.type != "cpu":
            raise BenchmarkNotApplicable("Local CPU AdamW requires device=cpu")
        with torch.inference_mode(False), torch.autocast("cpu", enabled=False):
            start, gradient, expected = _inputs(torch, config, shape, seed, accuracy=accuracy)
            metadata = device_metadata(torch, target)
            with _local_update(name, torch, config, start, gradient, metadata) as (reset, run, read):

                def observe(step):
                    values = []
                    for original, (grad, state) in zip(gradient, read(step), strict=True):
                        if state.keys() != start.keys():
                            raise RuntimeError("Incorrect AdamW state fields")
                        if any(value is None or value.shape != original.shape or value.dtype != torch.float32
                               or value.device != target for value in (grad, *state.values())):
                            raise RuntimeError("Incorrect AdamW tensor geometry, dtype or placement")
                        if not torch.equal(grad, original):
                            raise RuntimeError("Incorrect AdamW gradient input")
                        values.append(state)
                    return values

                def before_each():
                    reset()
                    for index, state in enumerate(observe(1)):
                        for key, value in state.items():
                            if not torch.equal(value, start[key][index]):
                                raise RuntimeError(f"Incorrect AdamW starting {key}")

                def validate_sample(result):
                    if name == "tierweave_adamw" and result != 2:
                        raise RuntimeError("Incorrect completed AdamW version")
                    # A later reset can erase a bad timed update before the
                    # runner takes its separate numerical observation.
                    for index, state in enumerate(observe(2)):
                        for field, value in state.items():
                            if not value.isfinite().all().item():
                                raise RuntimeError(f"Nonfinite AdamW {field} for matrix {index}")

                def snapshot(result):
                    states = observe(2)
                    return {key: torch.stack([state[key] for state in states]) for key in start}, expected

                def resource_bytes():
                    sizes = {}
                    for grad, state in read(2):
                        for key, value in (("gradient", grad), *state.items()):
                            field = f"tensor.{key}"
                            sizes[field] = sizes.get(field, 0) + value.nbytes
                    return {"observed": sizes}

                yield PreparedBenchmark(before_each=before_each, run=run, validate_sample=validate_sample,
                                        snapshot=snapshot, metadata=metadata, resource_bytes=resource_bytes)

    def compare(reference, actual):
        baseline, expected = reference
        values, formula = actual
        return tuple(compare_tensors(f"{label}.{field}", left[field], right[field], rtol=_RTOL, atol=atol)
                     for label, left, right in (("baseline_formula", expected, baseline),
                                                ("formula", formula, values), ("drift", baseline, values))
                     for field, atol in _ATOL.items())

    return BenchmarkCase(
        name="optimizer.adamw", reference="torch_adamw", variable="implementation",
        conditions={"matrices": matrices, "rows": rows, "columns": columns, "seed": seed, "device": device,
                    "dtype": "float32", "step": 2, "inputs": "uniform FP32 in [-1, 1], FP64 formula for step 1",
                    "optimizer": {"kind": config.kind, "lr": config.lr, "weight_decay": config.weight_decay,
                                  "beta1": config.beta1, "beta2": config.beta2, "eps": config.eps},
                    "rtol": _RTOL, "atol": dict(_ATOL)},
        metrics=(parameter_rate(matrices * rows * columns),),
        timing_scope="second synchronous CPU AdamW group update through master, moment and step writes, "
                     "excluding allocation, restore, gradient generation, weight publication and validation",
        prepare=prepare, prepare_timing=partial(prepare, accuracy=False),
        compare=compare, compare_reference=compare,
    )


__all__ = ("adamw_case",)
