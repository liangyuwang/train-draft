"""Opt-in byte observations for one completed call outside timing.

CUDA peak counters belong to the process on the selected device. Use this
only with exclusive access to the allocator and its peak statistics. Tensor
payloads, arena views, capacities and peaks may overlap. Never sum scopes.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext

from .backends.torch import prepare_cuda_peaks
from .evidence import changed_conditions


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
    if device.partition(":")[0] == "cuda":
        try:
            declared = prepared.metadata.get("device")
            if metadata is not None and metadata.get("device") != declared:
                raise ValueError("Resource observation conditions changed: device")
            report["device"], report["cuda_peak_scope"], finish = prepare_cuda_peaks(device, declared=declared)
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
            _add(report["observed"], finish())
        if prepared.validate_sample is not None and prepared.validate_sample(sample) is not None:
            raise TypeError("validate_sample must return None or raise a validation error")
        if metadata is not None:
            changed = changed_conditions(metadata, prepared.metadata)
            if changed:
                raise ValueError(f"Resource observation conditions changed: {', '.join(changed)}")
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


def observe_resources(case, result, *, verify_timed=False):
    """Prepare a fresh instance after all timing rounds so probes cannot perturb later samples."""
    participants = case.participants
    prepare = case.timing_factory(verify_timed)
    report = None
    with prepare(result.candidate) as prepared:
        report = measure_resources(prepared, device=case.conditions.get("device", "cpu"),
                                   metadata=result.metadata,
                                   local_step=participants.local_step if participants else None)
    if report is None:
        raise RuntimeError("Resource observation was suppressed by the owner")
    return participants.collect_resources(report) if participants else report
