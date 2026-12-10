"""Compile functional blocks and offload lifetimes into an existing task graph.

This is a graph compiler, not a runtime callback or nested executor. Both the
single-stage engine and the PP 1F1B compiler use the same implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ...core.graph import Lane, Task, TaskContext, TaskGraph
from ...core.task_values import TaskValue
from ..adapters.contracts import Invocation
from ...core.communication import CommunicationCall
from ...runtime.parameter_layout import split_packed
from ...runtime.weights import Residency, lease_owns_storage
from ...runtime.backends.device import IncompleteNativeCompletion, device_operations_for
from ..state.store import ParameterStore
from .bindings import require_step_bindings


@dataclass(slots=True)
class _ResidentForward:
    """One ordinary retain invocation owns its reader through backward completion."""

    record: Any
    lease: Any

    @property
    def output(self) -> Any:
        return self.record.output


class _GradientPacket:
    """One backward's sink; offloaded gradients stay in their produced dtype."""

    def __init__(
        self, store: ParameterStore, keys: tuple[str, ...], cpu_keys: tuple[str, ...], lease: Any,
    ) -> None:
        self.store = store
        self.keys = frozenset(keys)
        # None still retires this backward's contribution to a shared key.
        self.gradients: dict[str, Any] = dict.fromkeys(cpu_keys)
        self.lease = lease

    def parameter_version(self, key: str) -> int:
        return self.store.parameter_version(key)

    def accumulate(self, key: str, gradient: Any) -> None:
        if key not in self.keys:
            raise ValueError("A backward may only contribute its declared parameter keys")
        if key not in self.gradients:
            self.store.accumulate(key, gradient)
        elif gradient is not None:
            value = gradient.detach()
            if value.numel() and lease_owns_storage(self.lease, value):
                # Weight slots retire after backward, independently of D2H.
                # Copy only a custom adapter's escaping weight alias.
                value = value.clone()
            previous = self.gradients[key]
            # FunctionalBlock contributes once. Adapters may contribute the
            # same key repeatedly without mutating an autograd-owned tensor.
            self.gradients[key] = value if previous is None else previous.float() + value.float()

    def accumulate_packed(self, layout: Any, gradient: Any) -> None:
        """Keep one canonical contribution intact through accumulation or D2H."""
        registered = getattr(self.store, "parameter_layout_by_name", None)
        configured = (layout in self.store.parameter_layouts if registered is None
                      else registered.get(layout.name) == layout)
        if not layout.key_set.issubset(self.keys) or not configured:
            raise ValueError("A backward may only contribute its declared physical parameter layout")
        cpu = layout.key_set.intersection(self.gradients)
        if not cpu:
            self.store.accumulate_packed(layout, gradient)
            return
        if cpu != layout.key_set:
            raise ValueError("A physical gradient layout cannot mix device and CPU accumulation")
        if gradient is None:
            return
        value = gradient.detach()
        if lease_owns_storage(self.lease, value):
            value = value.clone()
        logical = split_packed(value, layout)
        if all(self.gradients[key] is None for key in layout.keys):
            self.gradients.update(logical)
        else:
            # Preserve repeated-submission semantics for custom adapters.
            for key, contribution in logical.items():
                self.accumulate(key, contribution)


@dataclass
class RankLoweringContext:
    """One rank's compiler state, shared explicitly by all of its chunk views.

    Admission queues, old-version readers and retained-cache lifetime belong
    here. A chunk never allocates its own copy of these structures. Saved
    records, targets and local retirement IDs remain on the chunk lowerer.
    """

    store: ParameterStore
    microbatches: int
    batches: tuple[Any, ...]
    version: int
    prefix: str
    prefetch_depth: int
    grad_transfer_window: int
    retained_keys: tuple[str, ...]
    loss_fn: Callable[[Any, Any], Any] | None
    loss_scale: float
    capture_external_stream: bool
    dynamic_step: bool
    expected_retirements: int
    graph: TaskGraph | None = field(default=None, init=False)
    last_backward: dict[str, str] = field(default_factory=dict, init=False)
    reader_releases: dict[str, list[str]] = field(init=False)
    retained_reader_releases: list[str] = field(default_factory=list, init=False)
    cleanup: list[str] = field(default_factory=list, init=False)
    loss_copies: list[str] = field(default_factory=list, init=False)
    retirement_ids: dict[int | tuple[int, int], str] = field(default_factory=dict, init=False)
    operation_releases: list[str] = field(default_factory=list, init=False)
    gradient_releases: list[str] = field(default_factory=list, init=False)
    last_cpu_accumulation: dict[str, str] = field(default_factory=dict, init=False)
    phase_tasks: dict[tuple[int, str, str], str] = field(default_factory=dict, init=False)
    retained_load: str | None = field(default=None, init=False)
    retained_input_release: str | None = field(default=None, init=False)
    device_operations: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.reader_releases = {key: [] for key in self.store.entries}

    @property
    def begin_id(self) -> str:
        return f"{self.prefix}/begin"

    def version_for(self, ctx: TaskContext) -> int:
        return require_step_bindings(ctx).version if self.dynamic_step else self.version

    def add(
        self, name: str, lane: Lane, action: Callable[[TaskContext], Any],
        dependencies: Sequence[str] = (), *, priority: int = 0, seconds: float = 0,
        prefix: str | None = None, public: bool = False,
    ) -> str:
        if self.graph is None:
            raise RuntimeError("Call setup before lowering stage operations")
        key = name if public else f"{prefix or self.prefix}/{name}"
        self.graph.add(Task(key, lane, action, tuple(dict.fromkeys(dependencies)),
                            priority=priority, estimated_seconds=seconds))
        return key

    def setup(self, graph: TaskGraph) -> None:
        if self.graph is not None:
            if self.graph is not graph:
                raise ValueError("All virtual pipeline chunks must share one task graph")
            return
        self.device_operations = device_operations_for(self.store)
        self.graph = graph
        external_event = None
        record_event = self.device_operations.record_external_event
        wait_event = self.device_operations.wait_external_event
        if not self.dynamic_step and self.capture_external_stream and record_event is not None:
            external_event = record_event()

        def begin(ctx: TaskContext) -> None:
            event = require_step_bindings(ctx).external_event if self.dynamic_step else external_event
            if event is not None:
                wait_event(event, ctx)
            self.store.begin_step(self.version_for(ctx))

        self.add(self.begin_id, Lane.COMPUTE, begin, public=True)
        if self.retained_keys:
            staged = self.add("retained_weights/stage", Lane.CPU,
                lambda ctx: self.store.stage_retained_weights(self.version_for(ctx)), (self.begin_id,))
            self.retained_load = self.add("retained_weights/load", Lane.H2D,
                lambda ctx: self.store.load_retained_weights(ctx.get(staged), ctx), (staged,))
            self.retained_input_release = self.add("retained_weights/input_release", Lane.CPU,
                lambda ctx: ctx.get(staged).release(), (staged, self.retained_load), priority=20)
            self.cleanup.append(self.retained_input_release)

    def retire(self, stage: int | None, microbatch: int, task_id: str) -> None:
        key = microbatch if stage is None else (stage, microbatch)
        if key in self.retirement_ids:
            raise ValueError("A chunk microbatch can only retire once")
        self.retirement_ids[key] = task_id
        self.cleanup.append(task_id)
        if self.retained_keys and len(self.retirement_ids) == self.expected_retirements:
            readers = tuple(task for key in self.retained_keys for task in self.reader_releases[key])
            self.cleanup.append(self.add("retained_weights/release", Lane.CPU,
                lambda ctx: self.store.release_retained_weights(),
                (self.retained_load, self.retained_input_release, *readers), priority=20))


class _ChunkLowerer:
    """Chunk-local autograd records over one explicit rank lowering context."""

    def __init__(
        self, context: RankLoweringContext, invocations: Sequence[Invocation], *,
        prefix: str, has_loss: bool, stage: int | None = None,
    ) -> None:
        self.rank_context = context
        self.invocations = tuple(invocations)
        self.prefix = prefix
        self.has_loss = has_loss
        self._chunk_stage = stage
        self._setup_complete = False
        self.first_forward_ids: dict[int, str] = {}
        self._local_retirement_ids: dict[int, str] = {}
        self._records: dict[int, list[str]] = {}
        self._targets: dict[int, str] = {}
        self._microbatch_cleanup: dict[int, list[str]] = {}
        self._retained_leases: dict[tuple[int, int], str | None] = {}

    @property
    def store(self) -> ParameterStore:
        return self.rank_context.store

    @property
    def graph(self) -> TaskGraph | None:
        return self.rank_context.graph

    @property
    def begin_id(self) -> str:
        return self.rank_context.begin_id

    @property
    def last_backward(self) -> dict[str, str]:
        return self.rank_context.last_backward

    @property
    def reader_releases(self) -> dict[str, list[str]]:
        return self.rank_context.reader_releases

    @property
    def retained_reader_releases(self) -> list[str]:
        return self.rank_context.retained_reader_releases

    @property
    def cleanup(self) -> list[str]:
        return self.rank_context.cleanup

    @property
    def loss_copies(self) -> list[str]:
        return self.rank_context.loss_copies

    @property
    def retirement_ids(self) -> dict[int | tuple[int, int], str]:
        return (self.rank_context.retirement_ids if self._chunk_stage is None
                else self._local_retirement_ids)

    def _add(
        self, name: str, lane: Lane, action: Callable[[TaskContext], Any],
        dependencies: Sequence[str] = (), *, priority: int = 0, seconds: float = 0,
        public: bool = False,
    ) -> str:
        return self.rank_context.add(name, lane, action, dependencies, priority=priority,
                                     seconds=seconds, prefix=self.prefix, public=public)

    def _check_graph(self, graph: TaskGraph) -> None:
        if not self._setup_complete or graph is not self.graph:
            raise ValueError("A stage lowerer belongs to exactly one task graph")

    def _version(self, ctx: TaskContext) -> int:
        return self.rank_context.version_for(ctx)

    def setup(self, graph: TaskGraph) -> None:
        if self._setup_complete:
            raise RuntimeError("A stage lowerer cannot be compiled twice")
        self.rank_context.setup(graph)
        self._setup_complete = True

    def _copy_payload(
        self, name: str, microbatch: int, field: str, dependencies: Sequence[str],
        *, output_id: str | None = None,
    ) -> str:
        stage_input = self.rank_context.device_operations.stage_input
        copy_input = self.rank_context.device_operations.copy_input

        def stage(ctx: TaskContext) -> Any:
            batches = require_step_bindings(ctx).batches if self.rank_context.dynamic_step else self.rank_context.batches
            payload = getattr(batches[microbatch], field)
            if field == "input" and payload is None:
                raise ValueError("The first pipeline stage needs each microbatch input")
            return stage_input(payload)

        staged = self._add(f"{name}_stage", Lane.CPU, stage, (self.begin_id, *dependencies))

        def copy(ctx: TaskContext) -> Any:
            value = ctx.get(staged)
            ctx.retain(value)
            return copy_input(value)

        return self._add(output_id or name, Lane.H2D, copy, (staged, self.begin_id), public=output_id is not None)

    def input(self, graph: TaskGraph, task_id: str, microbatch: int, dependencies: Sequence[str]) -> None:
        self._check_graph(graph)
        # Tensor validation occurs in the runtime action to keep compilation
        # available with metadata-only test descriptors.
        if not self.rank_context.dynamic_step and self.rank_context.batches[microbatch].input is None:
            raise ValueError("The first pipeline stage needs each microbatch input")
        self._copy_payload(f"mb{microbatch}/input", microbatch, "input", dependencies, output_id=task_id)

    def _weight_window(self) -> tuple[str, ...]:
        releases = self.rank_context.operation_releases
        depth = self.rank_context.prefetch_depth
        return (self.begin_id, releases[-depth]) if len(releases) >= depth else (self.begin_id,)

    def _weights(self, name: str, keys: tuple[str, ...]) -> tuple[str | None, str]:
        # The working set is the invocation's complete key set, which may span
        # multiple buckets. Weight views keep parameter identity and shape;
        # bucket layout only changes their backing storage and transfer slots.
        dependencies = self._weight_window()
        retained = self.rank_context.retained_keys
        retained_load = self.rank_context.retained_load
        acquire = getattr(self.store, "acquire_weights", None)
        if callable(acquire) and all(self.store.entries[key].spec.residency is Residency.RESIDENT
                                     or key in retained for key in keys):
            if retained_load is not None and any(key in retained for key in keys):
                dependencies += (retained_load,)
            # The lane preserves device-event dependencies without a CPU wait;
            # the action only acquires readers and performs no transfer/allocation.
            loaded = self._add(f"{name}/load", Lane.H2D,
                               lambda ctx: acquire(keys, self._version(ctx)), dependencies)
            return None, loaded
        staged = self._add(f"{name}/stage", Lane.CPU,
                           lambda ctx: self.store.stage_weights(keys, self._version(ctx)), dependencies)
        loaded = self._add(f"{name}/load", Lane.H2D,
                           lambda ctx: self.store.load_weights(ctx.get(staged), ctx),
                           (staged, *((self.rank_context.retained_load,) if any(key in self.rank_context.retained_keys for key in keys) else ())))
        return staged, loaded

    def _release_staging(self, name: str, microbatch: int, staged: str | None,
                         loaded: str | None, computed: str) -> str:
        """Retire a retain forward's transfer window, without ending its reader.

        All its weights are resident or in the separate step cache. No transient
        device-weight slot survives this forward operation.
        """
        if staged is None:
            # There is no transfer lease to retire. Preserve the existing
            # prefetch/admission boundary using the actual compute completion.
            self.rank_context.operation_releases.append(computed)
            return computed
        released = self._add(f"{name}/input_release", Lane.CPU,
                             lambda ctx: ctx.get(staged).release(), (staged, loaded, computed), priority=20)
        self.rank_context.operation_releases.append(released)
        self.cleanup.append(released)
        self._microbatch_cleanup.setdefault(microbatch, []).append(released)
        return released

    def _resident_forward(self, block: Any, source: Any, keys: tuple[str, ...], version: int,
                          first: bool) -> _ResidentForward:
        lease = self.store.acquire_weights(keys, version)
        try:
            value = source if first else source.output
            return _ResidentForward(block.forward(value, lease, version), lease)
        except IncompleteNativeCompletion as error:
            error.retain((self.store, lease))
            raise
        except BaseException:
            # Only ordinary forwards enter here. A partially launched forward
            # may still be reading its weights even though there is no record.
            complete = self.rank_context.device_operations.complete_external_event
            if complete is not None:
                complete(resources=(self.store, lease))
            self.store.release_weights(lease)
            raise

    def _release(
        self, name: str, microbatch: int, keys: tuple[str, ...], staged: str | None,
        loaded: str, computed: str,
    ) -> str:
        def release(ctx: TaskContext) -> None:
            self.store.release_weights(ctx.get(loaded))
            if staged is not None:
                ctx.get(staged).release()

        dependencies = (loaded, computed) if staged is None else (staged, loaded, computed)
        released = self._add(f"{name}/release", Lane.CPU, release, dependencies, priority=20)
        self.rank_context.operation_releases.append(released)
        self.cleanup.append(released)
        self._microbatch_cleanup.setdefault(microbatch, []).append(released)
        for key in keys:
            self.reader_releases[key].append(released)
        return released

    def forward(
        self, graph: TaskGraph, task_id: str, microbatch: int, input_id: str,
        dependencies: Sequence[str],
    ) -> None:
        self._check_graph(graph)
        if microbatch in self._records:
            raise ValueError("A microbatch forward can only be lowered once")
        if self.has_loss:
            # Target staging overlaps this stage's forward, while the incoming
            # activation/previous-operation gate bounds target allocation ahead.
            self._targets[microbatch] = self._copy_payload(
                f"mb{microbatch}/target", microbatch, "target",
                (input_id, *dependencies),
            )
        records: list[str] = []
        for index, call in enumerate(self.invocations):
            name = f"mb{microbatch}/f{index}"
            keys = call.block.parameter_keys
            declared = call.plan.contract("forward") is not None
            if (call.activation_policy == "retain" and not declared
                    and callable(getattr(self.store, "acquire_weights", None))
                    and all(self.store.entries[key].spec.residency is Residency.RESIDENT for key in keys)):
                # The forward itself can acquire this reader. Preserve the
                # same admission window; streamed weights keep their DMA lane.
                staged = loaded = None
                weight_deps = self._weight_window()
            else:
                staged, loaded = self._weights(name, keys)
                weight_deps = (loaded,)
            source = input_id if index == 0 else records[-1]

            def forward(ctx: TaskContext, block=call.block, src=source, load=loaded, first=index == 0,
                        declared=declared, keys=keys) -> Any:
                value = ctx.get(src)
                if load is None:
                    return self._resident_forward(block, value, keys, self._version(ctx), first)
                value = value if first else value.output
                if declared:
                    return block.forward(value, ctx.get(load), self._version(ctx), context=ctx)
                return block.forward(value, ctx.get(load), self._version(ctx))

            deps = (*weight_deps, source, *(dependencies if index == 0 else ()))
            computed = self._add(name, Lane.COMPUTE, forward, deps, seconds=call.forward_seconds)
            self.rank_context.phase_tasks[microbatch, call.id, "forward"] = computed
            records.append(computed)
            if call.activation_policy == "retain":
                self._retained_leases[microbatch, index] = loaded
                self._release_staging(name, microbatch, staged, loaded, computed)
            else:
                self._release(name, microbatch, call.block.parameter_keys, staged, loaded, computed)
        self._records[microbatch] = records
        self.first_forward_ids[microbatch] = records[0]
        self._add(task_id, Lane.COMPUTE, lambda ctx: ctx.get(records[-1]).output,
                  (records[-1],), public=True)

    def loss_gradient(self, graph: TaskGraph, task_id: str, microbatch: int, output_id: str) -> None:
        self._check_graph(graph)
        if not self.has_loss or microbatch not in self._targets:
            raise ValueError("Only a stage with a loss adapter can lower loss gradients")
        target_id = self._targets[microbatch]

        def loss(ctx: TaskContext) -> tuple[Any, Any]:
            import torch

            bindings = require_step_bindings(ctx) if self.rank_context.dynamic_step else None
            loss_fn = bindings.loss_fn if bindings is not None else self.rank_context.loss_fn
            loss_scale = bindings.loss_scale if bindings is not None else self.rank_context.loss_scale
            if loss_fn is None:
                raise ValueError("Only a stage with a loss adapter can lower loss gradients")
            with torch.enable_grad():
                activation = ctx.get(output_id).detach().requires_grad_(True)
                value = loss_fn(activation, ctx.get(target_id))
                if not isinstance(value, torch.Tensor) or value.numel() != 1:
                    raise ValueError("loss_fn must return one scalar Tensor")
                scaled = value * loss_scale
                gradient, = torch.autograd.grad(scaled, activation)
            return gradient, scaled.detach()

        loss_id = self._add(f"mb{microbatch}/loss", Lane.COMPUTE, loss, (output_id, target_id))
        copy_scalar_to_host = self.rank_context.device_operations.copy_scalar_to_host

        def copy_loss(ctx: TaskContext) -> Any:
            return copy_scalar_to_host(ctx.get(loss_id)[1], ctx)

        self.loss_copies.append(self._add(f"mb{microbatch}/loss_host", Lane.D2H, copy_loss, (loss_id,)))
        self._add(task_id, Lane.COMPUTE, TaskValue(loss_id, item=0), (loss_id,), public=True)

    def backward(
        self, graph: TaskGraph, task_id: str, microbatch: int, gradient_id: str,
        dependencies: Sequence[str],
    ) -> str:
        self._check_graph(graph)
        if microbatch not in self._records or microbatch in self.retirement_ids:
            raise ValueError("Backward requires an unmatched forward invocation")
        upstream = gradient_id
        for index in reversed(range(len(self.invocations))):
            call = self.invocations[index]
            name = f"mb{microbatch}/b{index}"
            keys = call.block.parameter_keys
            cpu_keys = tuple(key for key in keys
                             if self.store.entries[key].spec.gradient_residency == "cpu")
            reserved = None
            if cpu_keys:
                slot_deps = [self.begin_id]
                if len(self.rank_context.gradient_releases) >= self.rank_context.grad_transfer_window:
                    slot_deps.append(self.rank_context.gradient_releases[-self.rank_context.grad_transfer_window])
                # Admit before backward produces gradients. This bounds GPU
                # sources as well as host receives, independently of weights.
                reserved = self._add(f"{name}/gradient_reserve", Lane.CPU,
                    lambda ctx, keys=cpu_keys: self.store.reserve_gradient_transfer(keys, self._version(ctx)),
                    slot_deps)
            retained = call.activation_policy == "retain"
            if retained:
                loaded = self._retained_leases[microbatch, index]
            else:
                staged, loaded = self._weights(name, call.block.parameter_keys)
            record = self._records[microbatch][index]

            def backward(ctx: TaskContext, block=call.block, rid=record, load=loaded, grad=upstream,
                         keys=keys, cpu_keys=cpu_keys,
                         declared=call.plan.contract("backward") is not None) -> Any:
                state = ctx.get(rid)
                if load is None:
                    state, lease = state.record, state.lease
                else:
                    lease = ctx.get(load)
                sink = _GradientPacket(self.store, keys, cpu_keys, lease) if cpu_keys else self.store
                input_gradient = (block.backward(state, ctx.get(grad), lease, sink, context=ctx)
                                  if declared else block.backward(state, ctx.get(grad), lease, sink))
                # A mutable pair lets DMA detach its gradients independently
                # of the input-gradient reference passed to the previous block.
                return [input_gradient, sink.gradients] if cpu_keys else input_gradient

            weight_deps = (loaded,) if loaded is not None else ()
            deps = (*weight_deps, record, upstream,
                    *((reserved,) if reserved is not None else ()),
                    *(dependencies if index == len(self.invocations) - 1 else ()))
            # The final producer already returns the stage's input gradient.
            # Give it the public boundary ID instead of scheduling an identity
            # task (and a device event) solely to forward that value.
            boundary = index == 0
            computed = self._add(task_id if boundary and not cpu_keys else name,
                Lane.COMPUTE, backward, deps, seconds=call.backward_seconds,
                public=boundary and not cpu_keys)
            self.rank_context.phase_tasks[microbatch, call.id, "backward"] = computed
            upstream = computed
            for key in keys:
                self.last_backward[key] = computed
            if cpu_keys:
                upstream = self._add(task_id if boundary else f"{name}/input_gradient", Lane.COMPUTE,
                    TaskValue(computed, item=0), (computed,), public=boundary)
                def copy_gradients(ctx: TaskContext, source=computed, lease=reserved) -> Any:
                    result = ctx.get(source)
                    packet, result[1] = result[1], {}
                    # Source references belong to this DMA completion only;
                    # neither PP input-grad consumers nor CPU adds retain them.
                    ctx.retain(packet)
                    return self.store.copy_gradients_to_cpu(packet, ctx.get(lease), ctx)

                copied = self._add(f"{name}/gradient_copy", Lane.D2H, copy_gradients, (computed, reserved))
                previous = tuple(self.rank_context.last_cpu_accumulation[key] for key in cpu_keys
                                 if key in self.rank_context.last_cpu_accumulation)
                accumulated = self._add(f"{name}/gradient_accumulate", Lane.CPU,
                    lambda ctx, source=copied: self.store.accumulate_cpu_gradients(ctx.get(source)),
                    (copied, *previous), priority=20)
                # The store releases the receive slot after accumulation. These
                # tasks do not hold activation/weight readers or PP input grads.
                self.rank_context.gradient_releases.append(accumulated)
                self.cleanup.append(accumulated)
                for key in cpu_keys:
                    self.last_backward[key] = accumulated
                    self.rank_context.last_cpu_accumulation[key] = accumulated
            if retained:
                def release_retained(ctx: TaskContext, rid=record, load=loaded) -> None:
                    # Both cleanups become ready at backward completion. Keep
                    # saved-state release before reader release, including on
                    # failure: publication must not pass a failed record cleanup.
                    state = ctx.get(rid)
                    if load is None:
                        state, lease = state.record, state.lease
                    else:
                        lease = ctx.get(load)
                    state.release()
                    self.store.release_weights(lease)

                reader_release = self._add(f"{name}/release", Lane.CPU,
                    release_retained, (record, computed, *weight_deps), priority=20)
                self.cleanup.append(reader_release)
                self._microbatch_cleanup.setdefault(microbatch, []).append(reader_release)
                self.retained_reader_releases.append(reader_release)
                for key in call.block.parameter_keys:
                    self.reader_releases[key].append(reader_release)
            else:
                released = self._add(f"{name}/record_release", Lane.CPU,
                    lambda ctx, rid=record: ctx.get(rid).release(), (record, computed), priority=20)
                self.cleanup.append(released)
                self._microbatch_cleanup.setdefault(microbatch, []).append(released)
                self._release(name, microbatch, call.block.parameter_keys, staged, loaded, computed)
        retired = self._add(f"mb{microbatch}/retired", Lane.CPU, TaskValue(),
                            (task_id, *self._microbatch_cleanup[microbatch]), priority=20)
        if self._chunk_stage is not None:
            self._local_retirement_ids[microbatch] = retired
        self.rank_context.retire(self._chunk_stage, microbatch, retired)
        return retired


class FunctionalStageLowerer:
    """Coordinate chunk compilers over one rank-wide resource context.

    Ordinary PP delegates the stage-lowering API to one owned chunk. For VPP,
    ``chunks`` partitions the flat invocation list and ``chunk_lowerers`` exposes
    the individual compilers. Only chunks own autograd records; this coordinator
    exposes aggregate update dependencies and binds module protocols once.
    """

    def __init__(
        self, store: ParameterStore, invocations: Sequence[Invocation], batches: Sequence[Any],
        *, version: int, prefetch_depth: int, loss_fn: Callable[[Any, Any], Any] | None,
        loss_scale: float = 1.0, prefix: str | None = None, capture_external_stream: bool = True,
        retained_keys: Sequence[str] = (), grad_transfer_window: int = 2,
        dynamic_step: bool = False,
        chunks: Mapping[int, Sequence[Invocation]] | None = None,
    ) -> None:
        if prefetch_depth < 1:
            raise ValueError("Prefetch depth must be positive")
        if type(grad_transfer_window) is not int or grad_transfer_window < 1:
            raise ValueError("Gradient transfer window must be a positive integer")
        if not isinstance(capture_external_stream, bool):
            raise TypeError("capture_external_stream must be a bool")
        if not isinstance(dynamic_step, bool):
            raise TypeError("dynamic_step must be a bool")
        prefix = prefix or f"step{version}"
        self.rank_context = RankLoweringContext(
            store=store, microbatches=len(batches), batches=() if dynamic_step else tuple(batches),
            version=version, prefix=prefix, prefetch_depth=prefetch_depth,
            grad_transfer_window=grad_transfer_window, retained_keys=tuple(dict.fromkeys(retained_keys)),
            loss_fn=None if dynamic_step else loss_fn, loss_scale=1.0 if dynamic_step else loss_scale,
            capture_external_stream=capture_external_stream, dynamic_step=dynamic_step,
            expected_retirements=len(batches),
        )
        self.invocations = tuple(invocations)
        self.prefix = prefix
        self.has_loss = loss_fn is not None
        self._ordinary_chunk: _ChunkLowerer | None = None
        self.chunk_lowerers: Mapping[int, _ChunkLowerer] = MappingProxyType({})
        if chunks is None:
            self._ordinary_chunk = _ChunkLowerer(self.rank_context, self.invocations,
                                                 prefix=prefix, has_loss=self.has_loss)
        else:
            self._configure_chunks(chunks)

    def _configure_chunks(self, chunks: Mapping[int, Sequence[Invocation]]) -> None:
        if not isinstance(chunks, Mapping) or not chunks:
            raise ValueError("chunks must map logical stages to nonempty invocation sequences")
        if any(type(stage) is not int or stage < 0 for stage in chunks):
            raise ValueError("Chunk stages must be nonnegative integers")
        ordered = {stage: tuple(chunks[stage]) for stage in sorted(chunks)}
        flattened = tuple(call for calls in ordered.values() for call in calls)
        if (any(not calls for calls in ordered.values())
                or len(flattened) != len(self.invocations)
                or any(left is not right for left, right in zip(flattened, self.invocations))
                or len({call.id for call in flattened}) != len(flattened)):
            raise ValueError("Chunks must partition the ordered invocations exactly once")
        parameter_stages: dict[str, int] = {}
        for stage, calls in ordered.items():
            for call in calls:
                for key in call.block.parameter_keys:
                    if parameter_stages.setdefault(key, stage) != stage:
                        raise ValueError("Shared parameters across virtual pipeline chunks are unsupported")
        last_stage = max(ordered)
        self.chunk_lowerers = MappingProxyType({stage: _ChunkLowerer(
            self.rank_context, calls, prefix=f"{self.prefix}/chunk{stage}",
            has_loss=self.has_loss and stage == last_stage, stage=stage,
        ) for stage, calls in ordered.items()})
        self.rank_context.expected_retirements = self.rank_context.microbatches * len(ordered)

    @property
    def store(self) -> ParameterStore:
        return self.rank_context.store

    @property
    def graph(self) -> TaskGraph | None:
        return self.rank_context.graph

    @property
    def begin_id(self) -> str:
        return self.rank_context.begin_id

    @property
    def last_backward(self) -> dict[str, str]:
        return self.rank_context.last_backward

    @property
    def reader_releases(self) -> dict[str, list[str]]:
        return self.rank_context.reader_releases

    @property
    def retained_reader_releases(self) -> list[str]:
        return self.rank_context.retained_reader_releases

    @property
    def cleanup(self) -> list[str]:
        return self.rank_context.cleanup

    @property
    def loss_copies(self) -> list[str]:
        return self.rank_context.loss_copies

    @property
    def retirement_ids(self) -> dict[int | tuple[int, int], str]:
        return self.rank_context.retirement_ids

    @property
    def batches(self) -> tuple[Any, ...]:
        return self.rank_context.batches

    @property
    def loss_fn(self) -> Callable[[Any, Any], Any] | None:
        return self.rank_context.loss_fn

    def _single_chunk(self) -> _ChunkLowerer:
        if self._ordinary_chunk is None:
            raise ValueError("Lower virtual pipeline operations through chunk_lowerers")
        return self._ordinary_chunk

    @property
    def first_forward_ids(self) -> Mapping[int, str]:
        # The rank facade has no single first-forward map in VPP mode. Preserve
        # the ordinary API while chunk callers use their own maps.
        return (self._ordinary_chunk.first_forward_ids if self._ordinary_chunk is not None
                else MappingProxyType({}))

    def setup(self, graph: TaskGraph) -> None:
        if self._ordinary_chunk is not None:
            self._ordinary_chunk.setup(graph)
        else:
            if self.graph is not None:
                raise RuntimeError("A stage lowerer cannot be compiled twice")
            self.rank_context.setup(graph)

    def input(self, graph: TaskGraph, task_id: str, microbatch: int, dependencies: Sequence[str]) -> None:
        self._single_chunk().input(graph, task_id, microbatch, dependencies)

    def forward(
        self, graph: TaskGraph, task_id: str, microbatch: int, input_id: str,
        dependencies: Sequence[str],
    ) -> None:
        self._single_chunk().forward(graph, task_id, microbatch, input_id, dependencies)

    def loss_gradient(self, graph: TaskGraph, task_id: str, microbatch: int, output_id: str) -> None:
        self._single_chunk().loss_gradient(graph, task_id, microbatch, output_id)

    def backward(
        self, graph: TaskGraph, task_id: str, microbatch: int, gradient_id: str,
        dependencies: Sequence[str],
    ) -> str:
        return self._single_chunk().backward(graph, task_id, microbatch, gradient_id, dependencies)

    def bind_communication(
        self, graph: TaskGraph, orders: Mapping[tuple[int, int, str, str], int],
    ) -> tuple[CommunicationCall, ...]:
        """Bind globally ordered module contracts across all owned chunks.

        The unbound graph is only an intermediate compiler result. Fused phases
        remain whole actions; a backward contract includes any replay it does.
        """
        calls = []
        for call in self.invocations:
            for phase in ("forward", "backward"):
                contract = call.plan.contract(phase)
                if contract is None:
                    continue
                resources = getattr(call.communication, f"{phase}_resources")
                for microbatch in range(self.rank_context.microbatches):
                    order = orders[self.store.rank, microbatch, call.id, phase]
                    task_id = self.rank_context.phase_tasks[microbatch, call.id, phase]
                    graph.tasks[task_id] = replace(graph.tasks[task_id], fused=contract,
                                                  resources=resources, communication_order=order)
                    calls.append(CommunicationCall(order, contract.group, "fused", (), "fused", fused=contract))
        graph.fused_certificate = None
        return tuple(sorted(calls, key=lambda call: call.order))
