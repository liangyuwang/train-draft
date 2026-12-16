"""Borrow an initialized group for bounded control packets and duration reductions."""
from __future__ import annotations

from ..errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .torch import target_device


def control_device(torch, backend, group, device):
    """Choose a channel for agreement before accepting a rank's requested target."""
    if backend == "gloo":
        return torch.device("cpu")
    if backend != "nccl":
        raise BenchmarkNotApplicable("Group measurements support Gloo and NCCL")
    bound = getattr(group, "bound_device_id", None)
    if bound is not None:
        return bound
    if device.startswith("cuda:"):
        try:
            return target_device(torch, device)
        except BenchmarkUnavailable:
            # Use the current device only to vote on the invalid request.
            pass
    try:
        return target_device(torch, "cuda")
    except BenchmarkUnavailable as error:
        raise RuntimeError("NCCL agreement requires an available local CUDA device") from error


class TorchGroup:
    """The caller owns initialization, membership and the lifetime of this group."""

    def __init__(self, process_group, device):
        self.process_group = process_group
        self.device = device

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
        self.control = control_device(torch, self.backend, self.group, self.device)

    def measurement_target(self):
        """Validate under a rank vote. A fallback control device never selects a payload device."""
        import torch

        if self.control.type != self.device.partition(":")[0]:
            raise BenchmarkNotApplicable("Group measurements require Gloo on CPU or NCCL on CUDA")
        target = target_device(torch, self.device)
        if target != self.control:
            raise BenchmarkNotApplicable(f"Requested device {target} differs from group device {self.control}")
        return target

    def gather(self, values):
        import torch
        import torch.distributed as dist

        with torch.inference_mode(False):
            source = torch.tensor(values, dtype=torch.uint8, device=self.control)
            outputs = [torch.empty_like(source) for _ in self.ranks]
            dist.all_gather(outputs, source, group=self.group)
            return torch.stack(outputs).cpu().tolist()

    def maxima(self, values):
        import torch
        import torch.distributed as dist

        with torch.inference_mode(False):
            samples = torch.tensor(values, device=self.control, dtype=torch.float64)
            dist.all_reduce(samples, op=dist.ReduceOp.MAX, group=self.group)
            return tuple(samples.tolist())
