"""Collective plan selection, capability agreement and graph certification.

Navigation: _select_distributed_plan is the per-step control protocol;
_certify_pipeline validates complete rank graphs; the two _resolve_cached_*
methods install agreed queue and collective-batch policies before execution.
This private method group uses the one TrainingEngine state and imports no
concrete engine. Tensor batch projection remains in coalescing.py."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Sequence
from ...core.graph import TaskGraph
from ...communication.backends.nccl import communication_validation
from ...compiler.validation import describe_rank_graph, validate_joint_graphs
from ..compilation.contracts import CompiledStep
from .coalescing import apply_batches, batch_manifests, negotiate_batches
from .plans import _CachedStep


_NO_VALIDATION_SCOPE = nullcontext()


class _CommunicationOperations:
    """Private methods sharing TrainingEngine ownership and lifecycle."""

    def _graph_signature(self, plan: CompiledStep) -> Any:
        """Ignore only the advancing step prefix, never changes to graph edges."""
        description = describe_rank_graph(plan.graph)
        old_prefix = f"step{self.version}/"

        def canonical(value: Any) -> Any:
            if isinstance(value, str):
                return "step/" + value[len(old_prefix):] if value.startswith(old_prefix) else value
            if isinstance(value, dict):
                return {canonical(key): canonical(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return tuple(canonical(item) for item in value)
            return value

        return canonical((dict(description.dependencies), dict(description.communication_tasks),
                          dict(description.communication_domains),
                          dict(description.communication_queues), description.communication_concurrency,
                          dict(description.launch_dependencies), dict(description.fused_tasks),
                          dict(description.coalesced_tasks),
                          description.scheduling, self.slot_layouts(), self._activation_signature,
                          self.retained_keys, self.config.max_retained_bytes, self._block_signature,
                          self._offload_signature,
                          getattr(self.communicator, "selection_signature", ()),
                          tuple(layout.signature for layout in getattr(self.store, "parameter_layouts", ()))))

    def _certify_pipeline(
        self, plan: CompiledStep | None, control_group: Any, *, error: Exception | None = None,
    ) -> None:
        """Exchange setup errors and certify graphs before any rank launches work."""
        import torch.distributed as dist

        mesh = self._mesh
        if str(dist.get_backend(control_group)).lower() != "gloo" or dist.get_world_size(control_group) != mesh.world_size:
            raise ValueError("Distributed graph certification requires a world-sized Gloo control group")
        description = None
        recipes = {}
        try:
            if error is not None:
                raise error
            if plan is None:
                raise ValueError("Missing compiled training plan")
            description = describe_rank_graph(plan.graph)
            self._validate_backend(plan.graph)
            if getattr(self.store, "sliced_plan", None) is not None:
                # A group or parameter name can itself contain a slash.
                recipes = {(t.group, t.id): t.recipe_digest for t in plan.joint_plan.owner_transfers
                           if self.store.rank in t.ranks}
        except Exception as failure:
            error = failure
        packet = (self.store.rank, self.version,
                  None if error is not None else plan.certificate,
                  None if error is not None else plan.manifest,
                  None if error is not None else description,
                  None if error is None else f"{type(error).__name__}: {error}")
        if recipes:
            packet += (recipes,)
        packets: list[Any] = [None] * mesh.world_size
        dist.all_gather_object(packets, packet, group=control_group)
        if {item[0] for item in packets} != set(range(mesh.world_size)):
            raise ValueError("Pipeline certification did not receive every rank")
        errors = [f"rank {item[0]}: {item[5]}" for item in packets if item[5] is not None]
        if errors:
            raise RuntimeError("Distributed training setup failed: " + "; ".join(errors)) from error
        if any(item[1] != self.version or item[2] != plan.certificate for item in packets):
            raise ValueError("Ranks disagree on pipeline metadata, versions or gradient policy")
        if getattr(self.store, "sliced_plan", None) is not None:
            # Each stage knows just its own keys. Every rank checks all groups
            # so a disagreement on one stage stops the entire pipeline.
            by_rank = {item[0]: item[6] for item in packets}
            for transfer in plan.joint_plan.owner_transfers:
                digests = {by_rank[rank].get((transfer.group, transfer.id)) for rank in transfer.ranks}
                if len(digests) != 1 or not next(iter(digests)):
                    raise ValueError(f"Ranks disagree on optimizer settings for {transfer.id!r}")
        validate_joint_graphs(mesh, {item[0]: item[4] for item in packets},
                             {item[0]: item[3] for item in packets})

    def _validate_backend(self, graph: TaskGraph) -> None:
        """Surface local admission errors in the control exchange, including hits."""
        backend = self.executor.backend
        fused, coalesced, queues, resources = graph.execution_features()
        if (fused or coalesced or (graph.communication_concurrency and queues)) and not all(
            callable(getattr(backend, name, None))
            for name in ("validate_graph", "acquire_execution", "release_execution")
        ):
            raise ValueError("Concurrent communication requires a validating backend with execution ownership")
        policy = graph.scheduling
        if policy is not None and (dict(policy.capacities) != dict(self.executor.capacities)
                                  or policy.max_in_flight != self.executor.max_in_flight):
            raise ValueError("Executor limits differ from the scheduling policy")
        for name, amount in resources.items():
            if amount > self.executor.capacities.get(name, 0):
                raise ValueError(f"Graph exceeds executor resource capacity for {name!r}")
        validate = getattr(backend, "validate_graph", None)
        if callable(validate):
            validate(graph)

    def _communication_offer(self) -> tuple[bool, str]:
        prepare = getattr(self.communicator, "prepare_communication", None)
        if callable(prepare):
            prepare()
        backend = self.executor.backend
        probe = getattr(backend, "communication_capability", None)
        configure = getattr(backend, "configure_communication", None)
        if not callable(probe) or not callable(configure):
            return False, "Backend does not provide a verified concurrent communication protocol"
        capability = probe(self.communicator.groups)
        if type(capability.supported) is not bool or not isinstance(capability.reason, str):
            raise ValueError("Backend returned invalid communication capability metadata")
        return capability.supported, capability.reason

    def _coalescing_offer(self, settings: tuple[str, int, int]) -> tuple[bool, str, tuple[Any, ...]]:
        if settings[0] == "off":
            return False, "Collective coalescing is disabled", ()
        probe = getattr(self.communicator, "coalescing_capability", None)
        configure = getattr(self.communicator, "configure_coalescing", None)
        if not callable(probe) or not callable(configure):
            return False, "Communicator has no verified collective coalescing protocol", ()
        capability = probe(self.store.device)
        if (type(capability.supported) is not bool or not isinstance(capability.reason, str)
                or not isinstance(capability.signature, tuple) or not isinstance(capability.compatibility, tuple)):
            raise ValueError("Invalid collective coalescing capability metadata")
        snapshot = capability.signature
        if self._coalescing_capability_snapshot is not None and snapshot != self._coalescing_capability_snapshot:
            raise ValueError("Coalescing capability changed after initialization; rebuild collectively")
        self._coalescing_capability_snapshot = snapshot
        if getattr(self.communicator, "_coalescing_configuration", None) is not None:
            self.communicator.validate_coalescing(self.store.device)
        return capability.supported, capability.reason, capability.compatibility

    def _resolve_cached_coalescing(
        self, cached: _CachedStep, packets: Sequence[Any], control_group: Any,
        *, error: Exception | None = None,
    ) -> Exception | None:
        """Resolve whole-world batch boundaries before final certification."""
        settings = cached.template.coalescing_settings
        mode = settings[0]
        if mode == "off":
            self._coalescing_report = MappingProxyType({
                "requested": "off", "selected": "off", "candidates": 0, "batches": 0, "reasons": (),
            })
            cached.coalescing_resolved = True
            return error
        offers = [item[9] for item in packets]
        supported = all(offer[0] for offer in offers)
        reasons = tuple(f"rank {item[0]}: {item[9][1]}" for item in packets if not item[9][0])
        if supported and len({offer[2] for offer in offers}) != 1:
            supported = False
            reasons = ("Ranks have different collective coalescing implementations",)
        generations = {item[4] for item in packets}
        resolve = (not all(item[10] for item in packets) or None in generations or len(generations) != 1)
        if resolve:
            original = cached.uncoalesced_template or cached.template
            cached.uncoalesced_template = original
            cached.certified_version = None
            try:
                if supported:
                    try:
                        self.communicator.configure_coalescing(self.store.device, enabled=True)
                    except Exception as failure:
                        error = failure if error is None else error
                    original, selected, manifests = negotiate_batches(
                        original, self._mesh, self.store.rank, control_group, error=error,
                    )
                    cached.uncoalesced_template = original
                    resolved = apply_batches(original, selected[self.store.rank], self.communicator)
                    if resolved.joint_plan is not None:
                        resolved = replace(resolved, joint_plan=replace(
                            resolved.joint_plan, manifests=batch_manifests(manifests, selected)))
                    cached.template = resolved
                else:
                    cached.template = original
                cached.signature = cached.template.graph.execution_signature()
                cached.coalescing_resolved = True
            except Exception as failure:
                error = failure if error is None else error
        plan = cached.template
        self._coalescing_report = MappingProxyType({
            "requested": mode, "selected": mode if supported else "off",
            "candidates": len(plan.coalescing_candidates), "batches": len(plan.coalescing_batches),
            "reasons": reasons,
        })
        return error

    def _resolve_cached_communication(self, cached: _CachedStep) -> None:
        """Install the agreed mode before certification, never during execution."""
        mode = self._communication_concurrency
        if mode is None or cached.template.graph.communication_concurrency == mode:
            return
        graph = cached.template.graph.copy()
        graph.communication_concurrency = mode
        graph.fused_certificate = None
        pipeline_plan = cached.template.pipeline_plan
        if pipeline_plan is not None:
            pipeline_graph = pipeline_plan.graph.copy()
            pipeline_graph.communication_concurrency = mode
            pipeline_graph.fused_certificate = None
            pipeline_plan = replace(pipeline_plan, graph=pipeline_graph)
        cached.template = replace(cached.template, graph=graph, pipeline_plan=pipeline_plan)
        cached.signature = graph.execution_signature()
        cached.certified_version = None

    def _select_distributed_plan(
        self, cached: _CachedStep | None, phase: str, microbatches: int,
        control_group: Any, error: Exception | None,
        *, behavior_signature: tuple[Any, ...] = (),
    ) -> None:
        """Small per-step consensus, followed by joint certification if needed.

        Cache hits and misses use the same control exchange. Matching local
        cache entries must also share a joint certification generation: graphs
        previously certified in different combinations cannot be mixed silently.
        """
        import torch.distributed as dist

        mesh = self._mesh
        if str(dist.get_backend(control_group)).lower() != "gloo" or dist.get_world_size(control_group) != mesh.world_size:
            raise ValueError("Plan selection requires a world-sized Gloo control group")
        offer = (False, "Capability could not be established")
        coalescing_offer = (False, "Capability could not be established", ())
        settings = (("off", 8, 1048576) if cached is None else cached.template.coalescing_settings)
        selection_signature = getattr(self.communicator, "selection_digest", None)
        if selection_signature is None:
            selection_signature = getattr(self.communicator, "selection_signature", ())
        try:
            if error is None:
                # Only overlapping checks in this rank's local preflight share
                # native readings. Configuration and execution follow agreement.
                scope = _NO_VALIDATION_SCOPE
                if self._communication_concurrency or settings[0] != "off":
                    device = getattr(self.store, "device", None)
                    if getattr(device, "type", device) != "cpu":
                        scope = communication_validation()
                with scope:
                    offer = self._communication_offer()
                    shard_calls = getattr(cached, "shard_collectives", ())
                    if shard_calls:
                        self.communicator.validate_shard_collectives(
                            shard_calls, execution_device=getattr(self.executor.backend, "device", self.store.device))
                    # A one-rank shard group has no AG/RS, but its column
                    # still needs a compatible device SUM route.
                    sliced = getattr(self.store, "sliced_plan", None)
                    hybrid = sliced.transfers[0].hybrid if sliced is not None else None
                    if hybrid is not None and hybrid.copies > 1:
                        self.communicator.validate_all_reduce(
                            hybrid.replica_for(self.store.rank), dtype="float32", reduction="sum",
                            execution_device=getattr(self.executor.backend, "device", self.store.device))
                    coalescing_offer = self._coalescing_offer(settings)
                    if (self._communication_offer_snapshot is not None
                            and offer != self._communication_offer_snapshot):
                        raise ValueError("Communication capability changed after initialization; rebuild collectively")
                    if self._communication_concurrency is not None and cached is not None:
                        self._validate_backend(cached.template.graph)
        except Exception as failure:
            error = failure
        packet = (self.store.rank, self.version, phase, microbatches,
                  None if cached is None else cached.certified_version,
                  None if error is None else f"{type(error).__name__}: {error}",
                  offer, self._communication_concurrency, settings, coalescing_offer,
                  False if cached is None else cached.coalescing_resolved,
                  behavior_signature, selection_signature)
        packets: list[Any] = [None] * mesh.world_size
        dist.all_gather_object(packets, packet, group=control_group)
        if {item[0] for item in packets} != set(range(mesh.world_size)):
            raise ValueError("Plan selection did not receive every rank")
        errors = [f"rank {item[0]}: {item[5]}" for item in packets if item[5] is not None]
        if errors:
            raise RuntimeError("Distributed plan selection failed: " + "; ".join(errors)) from error
        if any(item[1:4] != packet[1:4] for item in packets):
            raise ValueError("Ranks selected different versions, phases or microbatch counts")
        if any(item[11] != behavior_signature for item in packets):
            raise ValueError("Ranks disagree on declared step behavior or control values")
        if any(item[12] != selection_signature for item in packets):
            raise ValueError("Ranks disagree on communication implementation selections")
        if any(item[8] != settings for item in packets):
            raise ValueError("Ranks disagree on collective coalescing settings")
        if cached is None:
            raise RuntimeError("Missing training template after plan selection")
        modes = {item[7] for item in packets}
        if len(modes) != 1:
            raise ValueError("Ranks disagree on communication policy initialization")
        configuration_error = None
        initializing = self._communication_concurrency is None
        if initializing:
            self._communication_concurrency = all(item[6][0] for item in packets)
            self._communication_offer_snapshot = offer
            self._communication_reasons = tuple(
                f"rank {item[0]}: {item[6][1]}" for item in sorted(packets, key=lambda item: item[0])
                if not item[6][0]
            )
            configure = getattr(self.executor.backend, "configure_communication", None)
            try:
                if callable(configure):
                    configure(self.communicator.groups, concurrent=self._communication_concurrency)
            except Exception as failure:
                configuration_error = failure
        self._resolve_cached_communication(cached)
        configuration_error = self._resolve_cached_coalescing(
            cached, packets, control_group, error=configuration_error,
        )
        generations = {item[4] for item in packets}
        if (configuration_error is not None or initializing or cached.certified_version is None
                or None in generations or len(generations) != 1):
            self._certify_pipeline(cached.template, control_group, error=configuration_error)
            cached.certified_version = self.version
