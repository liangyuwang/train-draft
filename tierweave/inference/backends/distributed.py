"""Bounded all-rank inference agreement over a caller-owned process group.

The engine owns call ordering and cache transactions. This backend only checks
their current descriptors and joins native control collectives before returning.
It neither creates process groups nor runs a worker/request service.
"""
from __future__ import annotations

from hashlib import sha256
from datetime import timedelta
import json
import struct
from typing import Any
from uuid import uuid4

from ...communication.binding import bind_communication
from ...communication.backends.torch_distributed import describe_group_backend
from ...core.communication import GroupSpec
from ...core.graph import Lane, TaskContext
from ...runtime.fused import FusedImplementation
from ...runtime.memory import PinnedPool
from ..contracts import GenerationRows


NATIVE_DISTRIBUTED_FORWARD = "tierweave.inference.native_distributed.forward.v1"
NATIVE_PIPELINE_TRANSFER = "tierweave.inference.pipeline_transfer.v1"
_PACKET_SIZE = 6  # call ordinal, local failure, four signed SHA-256 words
_COMMANDS = ("create", "release", "prefill", "decode", "stop")
_COMMAND_HEADER_SIZE = 7  # ordinal, opcode, bytes, rows, columns, close, failure


def control_storage_bytes(group_size: int) -> int:
    """Persistent agreement payload, independent of native initialization."""
    if type(group_size) is not int or group_size < 1:
        raise ValueError("Control group size must be a positive integer")
    return _PACKET_SIZE * (group_size + 1) * 8


class CommandRejected(RuntimeError):
    """A command failed its completed all-rank vote; transport remains usable."""


def _finish_current_stream(context: TaskContext) -> None:
    """Bundled native operations finish on CPU or join the calling stream.

    Runtime records task completion after this point. This certifies neither
    arbitrary external kernels nor background streams or launch overlap.
    """


def native_distributed_fused_implementations() -> tuple[FusedImplementation, ...]:
    return (FusedImplementation(NATIVE_DISTRIBUTED_FORWARD, _finish_current_stream,
                                lanes=(Lane.COMPUTE,)),
            FusedImplementation(NATIVE_PIPELINE_TRANSFER, _finish_current_stream,
                                lanes=(Lane.COMM,)))


class DistributedInferenceBackend:
    """One prepared control binding and a fixed runtime-owned tensor allocation.

    Every group rank calls ``agree`` in the same order. Descriptors contain only
    JSON values; setup describes the frozen configuration once, while warm calls
    describe only current IDs, positions/lengths, phase and weight version. Tokens
    are the CPU int64 inputs actually submitted to the model. Agreement checks
    every rank's inputs; it never replaces them with a leader's inputs.

    The engine serializes calls and reports local preflight errors through
    ``error``. Execution outcomes must be reported only after runtime completion
    or a confirmed drain, before any cache transaction commits. A failed native
    collective is fail-stop: completion is unconfirmed and storage stays owned.
    """

    def __init__(self, group: GroupSpec, process_group: Any, device_operations: Any) -> None:
        import torch

        self.communication = bind_communication(process_group, group_spec=group,
                                                operations=("all_gather",))
        self.group = group
        self.process_group = self.communication.process_group
        self._dist = self.communication.dist
        self._world = self._dist.group.WORLD
        self._rank = self.communication.local_rank
        self.device = device_operations.device
        if self.device.type not in describe_group_backend(self.communication.backend).devices:
            raise ValueError("Inference control transport must support the execution device")
        self._ordinal = 0
        self._closed = False
        self._transport_error: BaseException | None = None
        templates = {"input": torch.empty(_PACKET_SIZE, dtype=torch.int64, device="meta"),
                     "output": torch.empty((group.size, _PACKET_SIZE),
                                           dtype=torch.int64, device="meta")}
        capacity = control_storage_bytes(group.size)
        with torch.inference_mode(False), torch.no_grad():
            self._storage = PinnedPool(capacity, pin=False, device=self.device).allocate(templates)
        self._input = self._storage.tensors["input"]
        self._output = self._storage.tensors["output"]
        self._outputs = tuple(self._output.unbind(0))
        self._commands = None
        self._command_limits = None
        self._command_communication = None
        self._command_store = None
        self._command_prefix = None
        self._command_count = 0

    @property
    def nbytes(self) -> int:
        return (0 if self._closed else self._storage.nbytes
                + (0 if self._commands is None else self._commands.nbytes))

    @property
    def rank(self) -> int:
        """Prepared rank within the borrowed group."""
        return self._rank

    @property
    def failed(self) -> bool:
        """Whether a native control operation has unconfirmed completion."""
        return self._transport_error is not None

    @property
    def command_identity_budget(self) -> int:
        """Additive byte budget for a nonempty list of sequence identities."""
        if self._command_limits is None:
            raise RuntimeError("Prepare serving command buffers first")
        # The opening bracket is fixed. Each string includes its own
        # delimiter, either a comma or the closing bracket.
        return self._command_limits[2] - 1

    def command_identity_cost(self, sequence_id: str) -> int:
        """Check a single identity at admission and return its batch cost."""
        return len(self._encode_command_ids((sequence_id,))) - 1

    def _encode_command_ids(self, ids: tuple[str, ...]) -> bytes:
        if self._command_limits is None:
            raise RuntimeError("Prepare serving command buffers first")
        maximum_bytes = self._command_limits[2]
        if sum(map(len, ids)) > maximum_bytes:
            raise ValueError("Command identity metadata exceeds its byte capacity")
        try:
            encoded = json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("Command identities must be valid UTF-8 text") from error
        if len(encoded) > maximum_bytes:
            raise ValueError("Command identity metadata exceeds its byte capacity")
        return encoded

    def check(self) -> None:
        """Native group membership is immutable; only its registration is live."""
        if self._closed:
            raise RuntimeError("Distributed inference backend is closed")
        if self._transport_error is not None:
            raise RuntimeError("Distributed inference transport failed; rebuild the engine") from self._transport_error
        if not self._dist.is_initialized() or self._dist.group.WORLD is not self._world:
            raise RuntimeError("Inference process-group lifecycle changed; rebuild the engine")
        if self._dist.get_rank(self.process_group) != self._rank:
            raise RuntimeError("Inference process group is no longer registered on this rank")

    def validate_context(self, context: TaskContext, *, signature: str) -> None:
        contract = context.fused
        if (context.lane is not Lane.COMPUTE or context.communication_order is None
                or contract is None or contract.protocol != NATIVE_DISTRIBUTED_FORWARD
                or contract.group != self.group.name or contract.signature != signature
                or contract.ordering != "completion"):
            raise ValueError("Native distributed inference requires its prepared compute communication contract")
        self.check()
        context.retain(self, self.process_group)

    def agree(self, stage: str, descriptor: Any = (), *, tokens: Any = None,
              error: BaseException | None = None) -> None:
        """Collectively reject a local error or differing call metadata/inputs.

        Serialization/token validation failures also enter the vote. Descriptors
        never retain model objects and no object collective or pickle is used.
        The fixed buffer is reused after the gathered values reach the host,
        which confirms completion of the control operation on CUDA as well.
        """
        import torch

        self.check()
        digest_words = (0, 0, 0, 0)
        if error is None:
            try:
                if not isinstance(stage, str) or not stage:
                    raise ValueError("Agreement stage must be a nonempty string")
                shape = None
                if tokens is not None:
                    if (not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu"
                            or tokens.dtype != torch.int64 or tokens.ndim != 2):
                        raise ValueError("Agreement tokens must be a CPU int64 [batch, query] tensor")
                    shape = tuple(tokens.shape)
                digest = sha256(json.dumps((stage, descriptor, shape), ensure_ascii=True,
                                           allow_nan=False, separators=(",", ":")).encode("ascii"))
                if tokens is not None:
                    values = tokens.reshape(-1).tolist()
                    digest.update(struct.pack(f"<{len(values)}q", *values))
                digest_words = struct.unpack("<4q", digest.digest())
            except BaseException as cause:
                error = cause
        packet = (self._ordinal, int(error is not None), *digest_words)
        # Temporary CPU input dies only after the synchronous copy. The retained
        # device control storage and rank views have one explicit runtime owner.
        try:
            with torch.no_grad():
                self._input.copy_(torch.tensor(packet, dtype=torch.int64, device="cpu"))
                self.communication.all_gather(self._outputs, self._input)
                rows = self._output.cpu().tolist()
        except BaseException as cause:
            self._transport_error = cause
            raise
        self._ordinal += 1
        failed = [rank for rank, row in zip(self.group.ranks, rows) if row[1]]
        if failed:
            raise RuntimeError(f"Distributed inference {stage} failed on ranks {failed}") from error
        different = [rank for rank, row in zip(self.group.ranks, rows) if row != rows[0]]
        if different:
            raise RuntimeError(
                f"Distributed inference {stage} differs from rank {self.group.ranks[0]} "
                f"on ranks {different}; every rank must submit the same call and inputs")

    def prepare_commands(self, max_batch_size: int, max_query_length: int, *,
                         control_store: Any, max_tokens: int | None = None,
                         metadata_bytes: int = 64 << 10,
                         admission_error: BaseException | None = None) -> None:
        """Collectively prepare bounded leader-command storage for serving.

        The serving scheduler owns command order; group-local rank zero is its
        only producer. Storage belongs to this backend until engine close and
        may be reused by later serving sessions with the same bounds. The leader
        supplies its scheduler's token budget; followers receive that budget.
        Local serving admission errors join the same initial setup vote.
        All native work uses the existing group and communication registry.
        """
        import torch

        error, storage, binding = admission_error, None, None
        limits = (max_batch_size, max_query_length, metadata_bytes)
        try:
            if any(type(value) is not int or value < 1 for value in limits):
                raise ValueError("Serving command bounds must be positive integers")
            if metadata_bytes < 2:
                raise ValueError("Serving metadata capacity must accommodate an empty identity list")
            if any(not callable(getattr(control_store, name, None))
                   for name in ("set", "wait", "delete_key")):
                raise TypeError("Serving requires a shared caller-owned distributed Store")
            if self.rank == 0:
                if type(max_tokens) is not int or not 0 < max_tokens < 2**63:
                    raise ValueError("The serving leader must supply a positive int64 token budget")
            elif max_tokens is not None:
                raise ValueError("Only the serving leader supplies the token budget")
            if self._command_limits is not None and limits != self._command_limits[:3]:
                raise ValueError("Prepared serving command bounds changed; rebuild the engine")
            binding = self._command_communication or bind_communication(
                self.process_group, group_spec=self.group, operations=("broadcast",))
        except BaseException as cause:
            error = cause
        self.agree("serving.setup", ("commands.v2", limits), error=error)
        # Setup is collective. Reuse the small agreement buffer to distribute
        # the scheduling budget and a fresh Store namespace before allocation.
        try:
            with torch.inference_mode(False), torch.no_grad():
                packet = self._input[:3]
                if self.rank == 0:
                    packet.copy_(torch.tensor((max_tokens, *struct.unpack("<2q", uuid4().bytes)),
                                               dtype=torch.int64, device="cpu"))
                binding.broadcast(packet, src=self.group.ranks[0])
                max_tokens, *nonce = packet.cpu().tolist()
        except BaseException as cause:
            self._transport_error = cause
            raise
        limits = (*limits, max_tokens)
        try:
            if max_tokens < 1:
                raise ValueError("The serving token budget must be positive")
            if self._command_limits is not None and limits != self._command_limits:
                raise ValueError("Prepared serving command bounds changed; rebuild the engine")
            if self._commands is None:
                templates = {
                    "header": torch.empty(_COMMAND_HEADER_SIZE, dtype=torch.int64, device="meta"),
                    "metadata": torch.empty(metadata_bytes + max_batch_size, dtype=torch.uint8, device="meta"),
                    "tokens": torch.empty(max_tokens, dtype=torch.int64, device="meta"),
                }
                capacity = _COMMAND_HEADER_SIZE * 8 + metadata_bytes + max_batch_size + max_tokens * 8
                with torch.inference_mode(False), torch.no_grad():
                    storage = PinnedPool(capacity, pin=False, device=self.device).allocate(templates)
        except BaseException as cause:
            error = cause
        try:
            self.agree("serving.storage", limits, error=error)
        except BaseException:
            if storage is not None:
                storage.release()
            raise
        if storage is not None:
            self._commands, self._command_communication = storage, binding
            self._command_limits = limits
        self._command_prefix = "tierweave.inference/" + struct.pack("<2q", *nonce).hex()
        self._command_store = control_store
        self._command_count = 0

    def exchange_command(self, operation: str | None = None, sequence_ids: Any = (),
                         tokens: Any = None, *, output_rows: GenerationRows | None = None,
                         close_engine: bool = False) -> tuple[Any, ...]:
        """Broadcast one leader command and return private CPU invocation inputs.

        Followers call without arguments. A bad command is rejected collectively
        without poisoning transport, so the scheduler can still send cleanup and
        stop commands. Native failures remain fail-stop. The caller serializes
        command exchange with engine execution; no payload survives this call in
        the backend except reusable, bounded scratch storage.
        """
        import torch

        self.check()
        if self._commands is None:
            raise RuntimeError("Prepare serving command buffers on every rank first")
        maximum_batch, maximum_query, maximum_bytes, maximum_tokens = self._command_limits
        error, encoded, source = None, b"", None
        header = (self._ordinal, 0, 0, 0, 0, 0, 1)
        if self.rank == 0:
            try:
                if operation not in _COMMANDS:
                    raise ValueError("Unknown serving command")
                if isinstance(sequence_ids, (str, bytes)):
                    raise TypeError("Command sequence identities must be a sequence")
                ids = tuple(sequence_ids)
                if (len(ids) > maximum_batch or any(type(value) is not str or not value
                        or value.strip() != value for value in ids)):
                    raise ValueError("Command identities exceed their declared bounds")
                encoded = self._encode_command_ids(ids)
                if type(close_engine) is not bool or close_engine and operation != "stop":
                    raise ValueError("Only stop commands may close the engine")
                if operation in ("create", "release") and len(ids) != 1:
                    raise ValueError("Create/release commands require one sequence identity")
                if operation == "stop" and ids:
                    raise ValueError("Stop commands have no sequence identities")
                rows = columns = 0
                if operation in ("prefill", "decode"):
                    if (not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu"
                            or tokens.dtype != torch.int64 or tokens.ndim != 2
                            or tokens.shape[0] != len(ids) or not 0 < len(ids) <= maximum_batch
                            or not 0 < tokens.shape[1] <= maximum_query
                            or tokens.numel() > maximum_tokens
                            or operation == "decode" and tokens.shape[1] != 1):
                        raise ValueError("Command tokens must be bounded CPU int64 [batch, query]")
                    source = tokens.clone().contiguous()
                    rows, columns = source.shape
                elif tokens is not None or output_rows is not None:
                    raise ValueError("Only prefill/decode commands carry tokens or output rows")
                identity_bytes = len(encoded)
                if rows:
                    if not isinstance(output_rows, GenerationRows):
                        raise ValueError("Generation commands require output row selections")
                    output_rows.validate(rows)
                    modes = bytearray(rows)
                    for index in output_rows.greedy:
                        modes[index] = 1
                    for index in output_rows.sample:
                        modes[index] = 2
                    encoded += modes
                header = (self._ordinal, _COMMANDS.index(operation), identity_bytes, rows, columns,
                          int(close_engine), 0)
            except Exception as cause:
                error = cause
        elif (operation is not None or type(sequence_ids) is not tuple or len(sequence_ids) != 0
                or tokens is not None or output_rows is not None or close_engine is not False):
            error = ValueError("Only the serving leader may submit commands")

        buffers = self._commands.tensors
        notification = f"{self._command_prefix}/{self._command_count}"
        try:
            # Idle workers wait on CPU in the caller's public Store, not inside
            # an NCCL/Gloo collective. Tool waits do not consume a GPU or the
            # model process group's communication timeout.
            if self.rank == 0:
                self._command_store.set(notification, b"1")
            else:
                self._command_store.wait([notification], timedelta(days=1))
            # Gloo workers may write outside the caller's InferenceMode context.
            with torch.inference_mode(False), torch.no_grad():
                if self.rank == 0:
                    buffers["header"].copy_(torch.tensor(header, dtype=torch.int64, device="cpu"))
                self._command_communication.broadcast(buffers["header"], src=self.group.ranks[0])
                received = tuple(buffers["header"].cpu().tolist())
                ordinal, opcode, size, rows, columns, close, rejected = received
                if rejected:
                    if error is None:
                        error = ValueError("The serving leader rejected its command")
                else:
                    # The row modes share the identity broadcast. Each row
                    # adds one byte, independent of the JSON identity capacity.
                    metadata = buffers["metadata"][:size + rows]
                    token_view = buffers["tokens"][:rows * columns]
                    if self.rank == 0:
                        metadata.copy_(torch.tensor(list(encoded), dtype=torch.uint8, device="cpu"))
                        if source is not None:
                            token_view.copy_(source.reshape(-1))
                    self._command_communication.broadcast(metadata, src=self.group.ranks[0])
                    if rows:
                        self._command_communication.broadcast(token_view, src=self.group.ranks[0])
                    payload = bytes(metadata.cpu().tolist())
                    # CPU also copies: a later command must not mutate an input
                    # retained by a live engine invocation or its caller.
                    current_tokens = token_view.reshape(rows, columns).cpu().clone() if rows else None
        except BaseException as cause:
            self._transport_error = cause
            raise
        try:
            if not rejected:
                if (ordinal != self._ordinal or not 0 <= opcode < len(_COMMANDS)
                        or not 0 <= size <= maximum_bytes or not 0 <= rows <= maximum_batch
                        or not 0 <= columns <= maximum_query or rows * columns > maximum_tokens
                        or close not in (0, 1)):
                    raise ValueError("Serving command header differs from its prepared bounds")
                ids = tuple(json.loads(payload[:size].decode("utf-8")))
                if rows:
                    modes = payload[size:]
                    if len(modes) != rows or any(mode > 2 for mode in modes):
                        raise ValueError("Invalid serving output row selection")
                    output_rows = GenerationRows(tuple(i for i, mode in enumerate(modes) if mode == 1),
                                                 tuple(i for i, mode in enumerate(modes) if mode == 2))
        except Exception as cause:
            error = cause
        vote_ordinal = self._ordinal
        try:
            self.agree("serving.command", received, error=error)
        except Exception as cause:
            if not self.failed and self._ordinal == vote_ordinal + 1:
                raise CommandRejected(str(cause)) from cause
            raise
        finally:
            if not self.failed and self._ordinal == vote_ordinal + 1:
                # The completed vote proves every follower consumed the
                # notification. Both success and rejected commands retire it.
                self._command_count += 1
                if self.rank == 0:
                    try:
                        self._command_store.delete_key(notification)
                    except BaseException as cause:
                        self._transport_error = cause
                        raise
        return _COMMANDS[opcode], ids, current_tokens, output_rows, bool(close)

    def close(self) -> None:
        """Release only owned control tensors, without touching the borrowed group."""
        if self._closed:
            return
        if self._transport_error is not None:
            raise RuntimeError("Control completion is unconfirmed; inference buffers remain retained") from self._transport_error
        self._outputs = ()
        self._input = self._output = None
        self._storage.release()
        if self._commands is not None:
            self._commands.release()
            self._commands = self._command_communication = None
        self._command_store = self._command_prefix = None
        self._closed = True


__all__ = ("CommandRejected", "DistributedInferenceBackend", "NATIVE_DISTRIBUTED_FORWARD",
           "NATIVE_PIPELINE_TRANSFER", "native_distributed_fused_implementations", "control_storage_bytes")
