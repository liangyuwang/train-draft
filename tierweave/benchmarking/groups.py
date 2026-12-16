"""Measure completed work on a borrowed process group, without importing its owner."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json

from .runner import (
    AccuracyCheck, BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark, compare_tensors,
)
from .torch_support import device_metadata, target_device


class _Participants:
    """All ranks enter the same preparation, reset and result votes outside timing."""

    def __init__(self, process_group, device, signatures):
        self.process_group = process_group
        self.device = device
        self.signatures = signatures

    def connect(self):
        try:
            import torch
            import torch.distributed as dist
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        if not dist.is_available() or not dist.is_initialized():
            raise BenchmarkUnavailable("Initialize torch.distributed before measuring a group")
        self.group = dist.group.WORLD if self.process_group is None else self.process_group
        self.rank = dist.get_rank(self.group)
        if self.rank < 0 or dist.get_world_size(self.group) < 2:
            raise BenchmarkNotApplicable("Group measurements require at least two participating ranks")
        self.ranks = dist.get_process_group_ranks(self.group)
        self.backend = dist.get_backend(self.group)
        if self.backend not in ("gloo", "nccl"):
            raise BenchmarkNotApplicable("Group measurements support Gloo and NCCL")
        # Control packets and measured payloads must use the same local
        # accelerator, including when an explicit ordinal was requested.
        target = self.device if self.device.startswith("cuda") else "cuda"
        self.control = torch.device("cpu") if self.backend == "gloo" else target_device(torch, target)

    def _gather(self, values):
        import torch
        import torch.distributed as dist

        with torch.inference_mode(False):
            source = torch.tensor(values, dtype=torch.uint8, device=self.control)
            outputs = [torch.empty_like(source) for _ in self.ranks]
            dist.all_gather(outputs, source, group=self.group)
            return torch.stack(outputs).cpu().tolist()

    def agree(self, case, names, warmup, repeats, verify_timed):
        self.connect()
        # Local CUDA ordinals may differ. The operation, logical inputs and
        # entire trial order must match before any implementation is prepared.
        conditions = {**case.conditions, "device": self.device.split(":")[0]}
        selected = [(name, self.signatures.get(name)) for name in names]
        plan = (case.name, case.reference, selected, case.performance_baseline, conditions,
                case.timing_scope, warmup, repeats, verify_timed)
        self.check_agreement(plan, "Benchmark settings or trial order")
        if self.control.type != conditions["device"]:
            raise BenchmarkNotApplicable("Group measurements require Gloo on CPU or NCCL on CUDA")
        return {"backend": self.backend, "ranks": self.ranks, "group_size": len(self.ranks),
                "sample_duration": "maximum across group ranks"}

    def check_agreement(self, value, label):
        encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
        hashes = self._gather(list(sha256(encoded).digest()))
        if any(row != hashes[0] for row in hashes):
            raise ValueError(f"{label} disagree across ranks")

    def _records(self, record):
        # Exchange only bounded JSON diagnostics, never pickled objects or payload tensors.
        data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        lengths = [int.from_bytes(row, "little") for row in self._gather(list(len(data).to_bytes(4, "little")))]
        width = max(lengths)
        if width > 65536:
            raise RuntimeError("Benchmark diagnostics exceed 64 KiB per rank")
        packets = self._gather(list(data.ljust(width)))
        return [json.loads(bytes(row[:size])) for row, size in zip(packets, lengths, strict=True)]

    @contextmanager
    def local_step(self, stage, *, preparing=False):
        """Vote on local work before any rank starts the next collective."""
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        code = 0
        if error is not None:
            code = 3
            if preparing and isinstance(error, (BenchmarkNotApplicable, BenchmarkUnavailable)):
                code = 1 if isinstance(error, BenchmarkNotApplicable) else 2
        votes = [row[0] for row in self._gather([code])]
        if any(votes):
            reason = self._records(str(error) if error is not None else "")
            details = ", ".join(f"rank {rank}: {msg}" for rank, msg, vote in zip(self.ranks, reason, votes) if vote)
            failure = {1: BenchmarkNotApplicable, 2: BenchmarkUnavailable, 3: RuntimeError}[max(votes)]
            raise failure(f"{stage} failed on {details}") from error

    def collect_resources(self, report):
        return {"unit": "bytes", "by_rank": dict(zip(map(str, self.ranks), self._records(report), strict=True))}

    def maximum(self, seconds):
        import torch
        import torch.distributed as dist

        with torch.inference_mode(False):
            duration = torch.tensor(seconds, device=self.control, dtype=torch.float64)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX, group=self.group)
            return duration.item()

    def summarize(self, result):
        import torch
        import torch.distributed as dist

        if result.status in ("not_applicable", "unavailable"):
            return result  # Preparation has already agreed this outcome.
        seconds = result.seconds
        if seconds:
            with torch.inference_mode(False):
                samples = torch.tensor(seconds + result.cuda_seconds, device=self.control, dtype=torch.float64)
                dist.all_reduce(samples, op=dist.ReduceOp.MAX, group=self.group)
                values = tuple(samples.tolist())
                result = replace(result, cuda_seconds=values[len(seconds):])
                seconds = values[:len(seconds)]
        # Elect one output owner before transferring diagnostics. A complete
        # MoE can have hundreds of parameter checks per participant.
        owner = any(check.name != "completion" for check in result.checks)
        records = self._records((result.status, result.reason, owner, len(result.checks)))
        failed = [i for i, record in enumerate(records) if record[0] == "mismatch"]
        # A successful timing pass has no new diagnostics. Keep its preflight's
        # checked rank and any failing ranks, including on receiver-only groups.
        if not failed and result.status == "measured":
            return replace(result, seconds=seconds)
        owners = [i for i, record in enumerate(records) if record[2]]
        selected = (failed or owners or [0])[0]
        status, reason, _, count = records[selected]
        checks = []
        for offset in range(0, count, 64):
            local = result.checks[offset:offset + 64] if self.rank == selected else ()
            checks.extend(self._records([asdict(check) for check in local])[selected])
        if failed:
            reason = f"Rank {self.ranks[selected]}: {reason or 'Numerical mismatch'}"
        metadata = {**result.metadata, "checked_rank": self.ranks[selected],
                    "failed_ranks": [self.ranks[i] for i in failed]}
        return replace(result, status=status, seconds=seconds, reason=reason, metadata=metadata,
                       checks=tuple(AccuracyCheck(**c) for c in checks))


def _snapshot(values, device, precision=None):
    import torch

    if not isinstance(values, Mapping):
        raise ValueError("Expected named group results")
    snapshot = {}
    for name, value in values.items():
        if (type(name) is not str or not name.strip() or type(value) is not torch.Tensor
                or value.layout != torch.strided or value.device != device or value.is_complex() or value.is_quantized):
            raise ValueError(f"Expected a dense real tensor on {device} for {name!r}")
        if value.is_floating_point() and precision is not None and value.dtype != getattr(torch, precision):
            raise ValueError(f"Reference tensor {name!r} must have dtype {precision}")
        snapshot[name] = value.detach().to("cpu", copy=True)
        if not snapshot[name].isfinite().all().item():
            raise ValueError(f"Nonfinite group result {name!r}")
    return snapshot


def _compare(expected, actual, *, rtol=0., atol=0.):
    import torch

    if expected.keys() != actual.keys():
        return (AccuracyCheck("results", False, "same named group results",
                              {"expected": sorted(expected), "actual": sorted(actual)}),)
    if not expected:
        return (AccuracyCheck("completion", True, "completed without a local payload", {}),)
    checks = []
    for name, value in expected.items():
        other = actual[name]
        if value.is_floating_point() and other.is_floating_point():
            checks.append(compare_tensors(name, value, other, rtol=rtol, atol=atol, allow_mixed_dtype=True))
        else:
            equal = value.dtype == other.dtype and torch.equal(value, other)
            checks.append(AccuracyCheck(name, equal, "exact dtype, shape and value",
                                        {"reference_dtype": str(value.dtype), "actual_dtype": str(other.dtype),
                                         "reference_shape": list(value.shape), "actual_shape": list(other.shape)}))
    return tuple(checks)


def logical_group_outputs(trial, precision):
    """Check one logical rank's outputs on CPU without a distributed runtime."""
    import torch

    cpu = torch.device("cpu")
    try:
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            trial.reset()
            actual = _snapshot(trial.observe(trial.run()), cpu, precision)
            independent = _snapshot(trial.formula(), cpu, precision)
            for check in _compare(independent, actual):
                if not check.passed:
                    raise ValueError(f"Logical reference failed independent check {check.name!r}")
            return actual
    finally:
        trial.close()


class _Local:
    """Use the same trial lifecycle without any distributed calls."""

    rank, ranks, group = 0, (0,), None

    @staticmethod
    def local_step(stage, *, preparing=False):
        return nullcontext()


def group_case(*, operation, baseline, candidates, seed, device, reference_dtype, performance_baseline,
               process_group, conditions, timing_scope, prepare, signatures=None, rtol=0., atol=0.,
               distributed=True, backends=(), devices=("cpu", "cuda"), metrics=()):
    """Build a comparison that borrows an initialized group only when measured."""
    participants = _Participants(process_group, device, dict(signatures or {})) if distributed else _Local()
    anchor = f"{baseline}.{reference_dtype}"
    if anchor in candidates:
        raise ValueError(f"Reference label {anchor!r} conflicts with an implementation")

    @contextmanager
    def open_case(name):
        if distributed:
            participants.connect()
            if backends and participants.backend not in backends:
                raise BenchmarkNotApplicable(f"Supported process group backends: {backends}")
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error

        high = name == anchor
        precision = reference_dtype if high else None
        with ExitStack() as stack:
            with participants.local_step("Preparation", preparing=True):
                if name not in (anchor, baseline, *candidates):
                    raise ValueError(f"Unknown implementation {name!r} for {operation}")
                if not high and device.split(":")[0] not in devices:
                    raise BenchmarkNotApplicable(f"Supported devices: {devices}")
                target = target_device(torch, "cpu" if high else device)
                cuda = target.type == "cuda"
                if cuda:
                    stack.enter_context(torch.cuda.device(target))
                stack.enter_context(torch.inference_mode(False))
                stack.enter_context(torch.set_grad_enabled(not high))
                stack.enter_context(torch.autocast(target.type, enabled=False))
                try:
                    trial = prepare("reference" if high else name, participants.group, target,
                                    participants.rank, len(participants.ranks), precision, seed)
                except ImportError as error:
                    raise BenchmarkUnavailable(str(error)) from error
                if isinstance(trial, str):
                    raise BenchmarkNotApplicable(trial)
                stack.callback(trial.close)
                if high and not callable(trial.formula):
                    raise ValueError("A group reference requires an independent formula")
            sync = (lambda: torch.cuda.synchronize(target)) if cuda else (lambda: None)
            with participants.local_step("Collective setup", preparing=True):
                try:
                    trial.start()
                except ImportError as error:
                    raise BenchmarkUnavailable(str(error)) from error
                sync()
                metadata = {**device_metadata(torch, target), "implementation": name, **trial.metadata}
                json.dumps(metadata, allow_nan=False)
            if distributed:
                # Construction can bind caller-owned buffers or kernels with
                # their own protocol. Vote on startup before exchanging hashes.
                participants.check_agreement(metadata.get("parallel_signature"), "Prepared protocols")
            checked = None

            def reset():
                nonlocal checked
                checked = None
                with participants.local_step("Reset"):
                    trial.reset()
                    sync()

            def reference():
                with participants.local_step("Logical reference"):
                    return trial.run()

            def validate(sample):
                nonlocal checked
                try:
                    observed = _snapshot(trial.observe(sample), target, precision)
                    if high:
                        observed = observed, _snapshot(trial.formula(), target, precision)
                except Exception as error:
                    # Keep local inspection failures on the runner's validation path
                    # so all ranks finish the same samples before reporting them.
                    raise ValueError(f"Group observation failed ({type(error).__name__}: {error})") from error
                checked = sample, observed

            def snapshot(sample):
                if checked is None or checked[0] is not sample:
                    # A separate untimed observation bypasses the runner's validation step.
                    with participants.local_step("Observation"):
                        validate(sample)
                return checked[1]

            count_bytes = getattr(trial, "resource_bytes", None)
            yield PreparedBenchmark(reference if high else trial.run, synchronize=sync, before_each=reset,
                                    validate_sample=validate, snapshot=snapshot, metadata=metadata,
                                    metrics=getattr(trial, "metrics", ()),
                                    resource_bytes=(lambda: count_bytes(checked[1])) if count_bytes and not high else None)
            # Vote only after a normal run. On a transport failure the stack
            # unwinds locally without scheduling another collective.
            with participants.local_step("Cleanup"):
                stack.close()

    return BenchmarkCase(
        name=operation, variable="implementation", reference=anchor, timed_reference=baseline,
        conditions={**conditions, "device": device, "seed": seed, "reference_dtype": reference_dtype,
                    "reference_implementation": baseline, "rtol": rtol, "atol": atol},
        metrics=metrics, timing_scope=timing_scope, prepare=open_case, prepare_reference=lambda: open_case(anchor),
        compare=lambda reference, actual: _compare(reference[0], actual, rtol=rtol, atol=atol),
        compare_reference=lambda reference, actual: _compare(reference[1], actual[0]),
        performance_baseline=performance_baseline, participants=participants if distributed else None,
    )
