"""Opt-in byte observations for one completed call outside timing.

CUDA peak counters belong to the process on the selected device. Use this
only with exclusive access to the allocator and its peak statistics. Tensor
payloads, arena views, capacities and peaks may overlap. Never sum scopes.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext


def _add(section, counts, prefix=""):
    if not isinstance(counts, Mapping):
        raise TypeError("Resource byte counts must be a mapping")
    for key, value in counts.items():
        if type(key) is not str or not key or key.strip() != key:
            raise ValueError("Resource names must be nonempty trimmed strings")
        if type(value) is not int or value < 0:
            raise ValueError("Resource byte counts must be nonnegative integers")
        name = prefix + key
        if name in section:
            raise ValueError(f"Duplicate resource scope {name!r}")
        section[name] = value


def _cuda_peaks(report, device):
    import torch

    cuda = torch.cuda
    allocator = cuda.get_allocator_backend()
    if allocator != "native":
        report["cuda_peak_scope"] = f"Unavailable for {allocator} allocator"
        return None
    cuda.synchronize(device)
    allocated, reserved = cuda.memory_allocated(device), cuda.memory_reserved(device)
    cuda.reset_peak_memory_stats(device)
    report["cuda_peak_scope"] = "Reset process-wide PyTorch allocator peaks on this device after setup"

    def finish():
        cuda.synchronize(device)
        _add(report["observed"], {
            "cuda.allocated_baseline": allocated, "cuda.reserved_baseline": reserved,
            "cuda.allocated_peak_delta": cuda.max_memory_allocated(device) - allocated,
            "cuda.reserved_peak_delta": cuda.max_memory_reserved(device) - reserved,
        })

    return finish


def measure_resources(prepared, *, device, peak_bytes=None, metadata=None, local_step=None):
    """Run a separate sample, measuring only run through completion on CUDA.

    Owners may report observed tensor sizes, declared capacities and estimates.
    The optional metadata carries earlier named tensor extents. No snapshot or
    independent numerical reference runs as part of resource observation.
    """
    device = str(device)
    report = {"unit": "bytes", "device": device, "observed": {}, "declared": {}, "estimated": {}}
    step = local_step if local_step is not None else nullcontext
    prepared.before_each()
    prepared.synchronize()
    # A rank agreement allocates temporary CUDA tensors. Keep votes out of the
    # peak interval. Defer a local counter error until all ranks finish the call.
    finish = error = None
    if device.split(":")[0] == "cuda":
        try:
            finish = _cuda_peaks(report, device)
        except Exception as exc:
            if local_step is None:
                raise
            error = exc

    # A transport failure propagates without scheduling another collective.
    sample = prepared.run()
    prepared.synchronize()
    with step("Resource observation"):
        if error is not None:
            raise error
        if finish is not None:
            finish()
        if prepared.validate_sample is not None and prepared.validate_sample(sample) is not None:
            raise TypeError("validate_sample must return None or raise a validation error")
        if peak_bytes is not None or prepared.measure_peak_bytes is not None:
            peaks = peak_bytes if peak_bytes is not None else prepared.measure_peak_bytes()
            _add(report["observed"], peaks, "owner_peak.")
        if prepared.resource_bytes is not None:
            sizes = prepared.resource_bytes()
            if not isinstance(sizes, Mapping) or set(sizes) - {"observed", "declared", "estimated"}:
                raise ValueError("Expected observed, declared or estimated resource mappings")
            for source, counts in sizes.items():
                _add(report[source], counts)
        else:
            # Existing module fixtures expose named tensor extents before a
            # run, and may add outputs when correctness snapshots are enabled.
            data = {**(metadata or {}).get("tensor_bytes", {}), **prepared.metadata.get("tensor_bytes", {})}
            _add(report["observed"], data, "tensor.")
    return report


def observe_resources(case, result):
    """Prepare a fresh instance after all timing rounds so probes cannot perturb later samples."""
    participants = case.participants
    prepare = case.prepare_timing or case.prepare
    report = None
    with prepare(result.candidate) as prepared:
        report = measure_resources(prepared, device=case.conditions.get("device", "cpu"),
                                   metadata=result.metadata,
                                   local_step=participants.local_step if participants else None)
    if report is None:
        raise RuntimeError("Resource observation was suppressed by the owner")
    return participants.collect_resources(report) if participants else report
