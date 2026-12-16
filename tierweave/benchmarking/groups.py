"""Measure completed work on a borrowed process group, without importing its owner."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
import json

from .backends.torch import TORCH_DEVICES, device_metadata, device_scope, supports_bfloat16, target_device
from .backends.torch_distributed import TorchGroup
from .errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .runner import AccuracyCheck, BenchmarkCase, PreparedBenchmark, compare_tensors


class _Participants(TorchGroup):
    """All ranks enter the same preparation, reset and result votes outside timing."""

    def __init__(self, process_group, device, signatures):
        super().__init__(process_group, device)
        self.signatures = signatures

    def agree(self, case, names, warmup, repeats, verify_timed):
        self.connect()
        # Local CUDA ordinals may differ. The operation, logical inputs and
        # entire trial order must match before any implementation is prepared.
        conditions = {**case.conditions, "device": self.device.split(":")[0]}
        selected = [(name, self.signatures.get(name)) for name in names]
        plan = (case.name, case.reference, selected, case.performance_baseline, conditions,
                case.timing_scope, warmup, repeats, verify_timed)
        self.check_agreement(plan, "Benchmark settings or trial order")
        with self.local_step("Device selection", preparing=True):
            self.measurement_target()
        return {"backend": self.backend, "ranks": self.ranks, "group_size": len(self.ranks),
                "sample_duration": "maximum across group ranks"}

    def check_agreement(self, value, label):
        encoded = json.dumps(value, sort_keys=True, allow_nan=False).encode()
        hashes = self.gather(list(sha256(encoded).digest()))
        if any(row != hashes[0] for row in hashes):
            raise ValueError(f"{label} disagree across ranks")

    def _records(self, record):
        # Exchange only bounded JSON diagnostics, never pickled objects or payload tensors.
        data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        lengths = [int.from_bytes(row, "little") for row in self.gather(list(len(data).to_bytes(4, "little")))]
        width = max(lengths)
        if width > 65536:
            raise RuntimeError("Benchmark diagnostics exceed 64 KiB per rank")
        packets = self.gather(list(data.ljust(width)))
        return [json.loads(bytes(row[:size])) for row, size in zip(packets, lengths, strict=True)]

    @contextmanager
    def local_step(self, stage, *, preparing=False, on_exclusion=None):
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
        votes = [row[0] for row in self.gather([code])]
        if any(votes):
            reason = self._records(str(error) if error is not None else "")
            details = ", ".join(f"rank {rank}: {msg}" for rank, msg, vote in zip(self.ranks, reason, votes) if vote)
            failure = {1: BenchmarkNotApplicable, 2: BenchmarkUnavailable, 3: RuntimeError}[max(votes)]
            message = f"{stage} failed on {details}"
            # Only a collectively agreed exclusion can advance to another trial.
            # Every peer must first know that all partially prepared owners closed.
            if on_exclusion is not None and failure is not RuntimeError:
                with self.local_step(f"Cleanup ({message})"):
                    on_exclusion()
            raise failure(message) from error

    def collect_resources(self, report):
        return {"unit": "bytes", "by_rank": dict(zip(map(str, self.ranks), self._records(report), strict=True))}

    def maximum(self, seconds):
        return self.maxima((seconds,))[0]

    def summarize(self, result):
        if result.status in ("not_applicable", "unavailable"):
            return result  # Preparation has already agreed this outcome.
        seconds = result.seconds
        if seconds:
            values = self.maxima(seconds + result.cuda_seconds)
            result = replace(result, cuda_seconds=values[len(seconds):])
            seconds = values[:len(seconds)]
        # Elect one output owner before transferring diagnostics. A complete
        # MoE can have hundreds of parameter checks per participant.
        owner = any(check.name != "completion" for check in result.checks)
        records = self._records((result.status, result.reason, owner, len(result.checks)))
        drift = [i for i, record in enumerate(records) if record[0] == "inconsistent"]
        failed = [i for i, record in enumerate(records) if record[0] in ("mismatch", "inconsistent")]
        # A successful timing pass has no new diagnostics. Keep its preflight's
        # checked rank and any failing ranks, including on receiver-only groups.
        if not failed and result.status == "measured":
            return replace(result, seconds=seconds)
        owners = [i for i, record in enumerate(records) if record[2]]
        selected = (drift or failed or owners or [0])[0]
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


def _validate(values, device, precision=None):
    import torch

    if not isinstance(values, Mapping):
        raise ValueError("Expected named group results")
    observed, finite = {}, {}
    for name, value in values.items():
        if (type(name) is not str or not name.strip() or type(value) is not torch.Tensor
                or value.layout != torch.strided or value.device != device or value.is_complex() or value.is_quantized):
            raise ValueError(f"Expected a dense real tensor on {device} for {name!r}")
        observed[name] = value.detach()
        if value.is_floating_point():
            if precision is not None and value.dtype != getattr(torch, precision):
                raise ValueError(f"Reference tensor {name!r} must have dtype {precision}")
            finite[name] = observed[name].isfinite().all()
    if finite:
        # Transfer all result flags together, even for a module with many gradients.
        flags = torch.stack(tuple(finite.values())).tolist()
        for name, valid in zip(finite, flags, strict=True):
            if not valid:
                raise ValueError(f"Nonfinite group result {name!r}")
    return observed


def _snapshot(values):
    return {name: value.to("cpu", copy=True) for name, value in values.items()}


def _reference_outputs(trial, sample, device, precision):
    # Preserve the logical result before the independent formula can reuse its storage.
    actual = _snapshot(_validate(trial.observe(sample), device, precision))
    return actual, _snapshot(_validate(trial.formula(), device, precision))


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
            actual, independent = _reference_outputs(trial, trial.run(), cpu, precision)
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
    def local_step(stage, *, preparing=False, on_exclusion=None):
        return nullcontext()


def group_case(*, operation, baseline, candidates, seed, device, reference_dtype, performance_baseline,
               process_group, conditions, timing_scope, prepare, signatures=None, rtol=0., atol=0.,
               distributed=True, backends=(), devices=TORCH_DEVICES, metrics=(), requires_bfloat16=False):
    """Build a comparison that borrows an initialized group only when measured."""
    participants = _Participants(process_group, device, dict(signatures or {})) if distributed else _Local()
    anchor = f"{baseline}.{reference_dtype}"
    if anchor in candidates:
        raise ValueError(f"Reference label {anchor!r} conflicts with an implementation")

    @contextmanager
    def open_case(name):
        if distributed:
            participants.connect()
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error

        high = name == anchor
        precision = reference_dtype if high else None
        with ExitStack() as stack:
            with participants.local_step("Preparation", preparing=True, on_exclusion=stack.close):
                if distributed and backends and participants.backend not in backends:
                    raise BenchmarkNotApplicable(f"Supported process group backends: {backends}")
                if name not in (anchor, baseline, *candidates):
                    raise ValueError(f"Unknown implementation {name!r} for {operation}")
                if not high and device.split(":")[0] not in devices:
                    raise BenchmarkNotApplicable(f"Supported devices: {devices}")
                if distributed and not high:
                    target = participants.measurement_target()
                else:
                    target = target_device(torch, "cpu" if high else device)
                sync = stack.enter_context(device_scope(torch, target))
                if not high and requires_bfloat16 and not supports_bfloat16(torch, target):
                    raise BenchmarkNotApplicable(f"{target} does not support BF16")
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
            with participants.local_step("Collective setup", preparing=True, on_exclusion=stack.close):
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
                    observed = (_reference_outputs(trial, sample, target, precision) if high
                                else _validate(trial.observe(sample), target))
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
                if high:
                    return checked[1]
                try:
                    return _snapshot(checked[1])
                except Exception as error:
                    # A peer with a validation failure skips snapshot, so report
                    # this failure with the other checks instead of voting here.
                    detail = f"{type(error).__name__}: {error}"
                    return AccuracyCheck("snapshot", False, "independent CPU copy", {"error": detail[:512]})

            count_bytes = getattr(trial, "resource_bytes", None)

            def resource_bytes():
                return count_bytes(_snapshot(checked[1]))

            try:
                yield PreparedBenchmark(reference if high else trial.run, synchronize=sync, before_each=reset,
                                        validate_sample=validate, snapshot=snapshot, metadata=metadata,
                                        metrics=getattr(trial, "metrics", ()),
                                        resource_bytes=resource_bytes if count_bytes and not high else None)
            finally:
                checked = None
            # Vote only after a normal run. On a transport failure the stack
            # unwinds locally without scheduling another collective.
            with participants.local_step("Cleanup"):
                stack.close()

    def compare(reference, actual):
        if isinstance(actual, AccuracyCheck):
            return (actual,)
        return _compare(reference[0], actual, rtol=rtol, atol=atol)

    return BenchmarkCase(
        name=operation, variable="implementation", reference=anchor, timed_reference=baseline,
        conditions={**conditions, "device": device, "seed": seed, "reference_dtype": reference_dtype,
                    "reference_implementation": baseline, "rtol": rtol, "atol": atol},
        metrics=metrics, timing_scope=timing_scope, prepare=open_case, prepare_reference=lambda: open_case(anchor),
        compare=compare,
        compare_reference=lambda reference, actual: _compare(reference[1], actual[0]),
        performance_baseline=performance_baseline, participants=participants if distributed else None,
    )
