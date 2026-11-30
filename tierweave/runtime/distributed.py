"""PyTorch process groups and execution of explicit communication contracts.

PyTorch is imported only by runtime methods. Scheduling and training policy
remain with callers; this module depends only on core contracts.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Mapping, Sequence

from ..core.communication import (
    CommunicationCall, GroupSpec, P2PTransfer, ParallelMesh, validate_manifests, validate_splits,
)
from ..core.graph import Lane, TaskContext


class ProcessGroups:
    """Own subgroup handles created in the SAME order on every world rank."""

    def __init__(self, mesh: ParallelMesh, rank: int, handles: Mapping[str, Any], backend: str) -> None:
        self.mesh = mesh
        self.rank = rank
        self.specs = {spec.name: spec for spec in mesh.groups()}
        self.handles = dict(handles)
        self.backend = backend
        self._closed = False

    @classmethod
    def create(
        cls, mesh: ParallelMesh, *, backend: str = "nccl", warmup: bool = True,
        timeout: timedelta | None = None,
    ) -> ProcessGroups:
        """Caller initializes torch.distributed and binds the CUDA device first.

        Warmup barriers occur only at setup. They initialize NCCL communicators
        so a later subset of PP-group ranks can safely use batched P2P calls.
        """
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed explicitly before creating groups")
        if dist.get_world_size() != mesh.world_size:
            raise ValueError("Distributed world size does not match the mesh")
        rank = dist.get_rank()
        handles: dict[str, Any] = {"world": dist.group.WORLD}
        for spec in mesh.groups():
            if spec.name == "world":
                continue
            kwargs: dict[str, Any] = {"ranks": list(spec.ranks), "backend": backend}
            if timeout is not None:
                kwargs["timeout"] = timeout
            # Every global rank participates, including nonmembers. Never set
            # use_local_synchronization=True for overlapping groups here.
            handles[spec.name] = dist.new_group(**kwargs)
        instance = cls(mesh, rank, handles, backend)
        if warmup:
            for spec in mesh.groups():
                if rank in spec.ranks and spec.size > 1:
                    dist.barrier(group=handles[spec.name])
        return instance

    def local(self, kind: str) -> GroupSpec:
        return self.mesh.group_for_rank(kind, self.rank)

    def resolve(self, name: str) -> tuple[GroupSpec, Any]:
        if self._closed:
            raise RuntimeError("Process groups are closed")
        spec = self.specs[name]
        if self.rank not in spec.ranks:
            raise ValueError(f"Rank {self.rank} is not a member of {name}")
        return spec, self.handles[name]

    def preflight(self, calls: Sequence[CommunicationCall], *, control_group: Any) -> None:
        """Collect and validate plans through an explicit world-sized Gloo group.

        This is a host setup/graph-compilation operation, never a hot-path call.
        The caller owns and creates ``control_group`` on every rank.
        """
        import torch.distributed as dist

        if str(dist.get_backend(control_group)).lower() != "gloo":
            raise ValueError("Preflight requires an explicit Gloo control group")
        if dist.get_world_size(control_group) != self.mesh.world_size:
            raise ValueError("Control group must contain all world ranks")
        gathered: list[Any] = [None] * self.mesh.world_size
        dist.all_gather_object(gathered, (self.rank, tuple(calls)), group=control_group)
        manifests = {rank: manifest for rank, manifest in gathered}
        validate_manifests(tuple(self.specs.values()), manifests)

    def close(self) -> None:
        """Call on all ranks after backend work is drained; does not destroy WORLD."""
        if self._closed:
            return
        import torch.distributed as dist

        for spec in reversed(tuple(self.specs.values())):
            if spec.name != "world" and self.rank in spec.ranks:
                dist.destroy_process_group(self.handles[spec.name])
        self._closed = True


class Communicator:
    """In-place communication primitives for explicitly ordered COMM tasks.

    Operations use SUM, never implicit AVG. Callers own normalization and the
    choice of replica groups.
    NCCL operations may enqueue without host completion; consumers depend on
    the enclosing task completion. All tensors must be contiguous.
    """

    def __init__(self, groups: ProcessGroups) -> None:
        self.groups = groups

    def _prepare(self, context: TaskContext, group: str, *tensors: Any) -> tuple[GroupSpec, Any, Any]:
        if context.lane is not Lane.COMM or context.communication_order is None:
            raise ValueError("Distributed calls require an ordered COMM task")
        import torch.distributed as dist

        spec, handle = self.groups.resolve(group)
        for tensor in tensors:
            if not tensor.is_contiguous():
                raise ValueError("Communication tensors must be contiguous")
        context.retain(*tensors)
        # Calls from multiple groups inside a single action still establish
        # current-stream ordering before entering the next communicator.
        for work in context.works:
            work.wait()
        return spec, handle, dist

    def reduce_to_owner(self, context: TaskContext, tensor: Any, *, group: str, owner: int) -> Any:
        """SUM to a global owner rank. Nonowner tensor contents are unspecified."""
        spec, handle, dist = self._prepare(context, group, tensor)
        if owner not in spec.ranks:
            raise ValueError("Owner is not a member of the reduction group")
        if spec.size > 1:
            context.track_work(dist.reduce(tensor, dst=owner, op=dist.ReduceOp.SUM, group=handle, async_op=True))
        return tensor

    def broadcast(self, context: TaskContext, tensor: Any, *, group: str, owner: int) -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if owner not in spec.ranks:
            raise ValueError("Owner is not a member of the broadcast group")
        if spec.size > 1:
            context.track_work(dist.broadcast(tensor, src=owner, group=handle, async_op=True))
        return tensor

    def all_reduce(self, context: TaskContext, tensor: Any, *, group: str = "world", operation: str = "sum") -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if operation not in {"sum", "max"}:
            raise ValueError("Supported reductions are sum and max")
        if spec.size > 1:
            op = dist.ReduceOp.SUM if operation == "sum" else dist.ReduceOp.MAX
            context.track_work(dist.all_reduce(tensor, op=op, group=handle, async_op=True))
        return tensor

    def all_to_all(
        self, context: TaskContext, output: Any, input: Any, *, group: str,
        input_splits: Sequence[int] | None = None, output_splits: Sequence[int] | None = None,
    ) -> Any:
        spec, handle, dist = self._prepare(context, group, output, input)
        if input.ndim < 1 or output.ndim < 1:
            raise ValueError("All-to-all tensors require a leading split dimension")
        if input.shape[1:] != output.shape[1:] or input.dtype != output.dtype or input.device != output.device:
            raise ValueError("All-to-all input/output tails, dtype, and device must match")
        validate_splits(input_splits, input.shape[0], spec.size)
        validate_splits(output_splits, output.shape[0], spec.size)
        if spec.size == 1:
            if input.shape != output.shape:
                raise ValueError("Single-rank all-to-all shapes must match")
            output.copy_(input)
        else:
            context.track_work(dist.all_to_all_single(
                output, input,
                output_split_sizes=list(output_splits) if output_splits is not None else None,
                input_split_sizes=list(input_splits) if input_splits is not None else None,
                group=handle, async_op=True,
            ))
        return output

    def batch_p2p(self, context: TaskContext, transfers: Sequence[P2PTransfer], *, group: str) -> tuple[Any, ...]:
        """Post matching send/recv batches; all peers are GLOBAL ranks.

        Compile matching peer order on both ends (NCCL does not support tags).
        Use ProcessGroups.create(warmup=True) before subset P2P participation.
        Receives need preallocated tensors with agreed shape and dtype.
        """
        if not transfers:
            raise ValueError("P2P batch cannot be empty")
        tensors = tuple(transfer.tensor for transfer in transfers)
        spec, handle, dist = self._prepare(context, group, *tensors)
        operations = []
        for transfer in transfers:
            if transfer.direction not in {"send", "recv"}:
                raise ValueError("P2P direction must be send or recv")
            if transfer.peer not in spec.ranks or transfer.peer == self.groups.rank:
                raise ValueError("P2P peer must be another member of its group")
            operation = dist.isend if transfer.direction == "send" else dist.irecv
            operations.append(dist.P2POp(operation, transfer.tensor, transfer.peer, group=handle))
        for work in dist.batch_isend_irecv(operations):
            context.track_work(work)
        return tensors
