"""Prepare replicated optimizer calculations at a coordinated drained boundary.

Training selects the nonduplicated source copy and the declared phase. Runtime
owns native artifacts and transport. No collective or compilation is permitted
on a prepared replica's optimizer-task path.
"""
from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from ...runtime.memory import AllocationRecipe, PinnedPool
from ...runtime.backends.compilation import (
    compile_environment, prepare_compile_options, require_compile_artifact_support, run_compile_validation,
)
from ..optimizers.registry import get_optimizer
from ..optimizers.compiled import CompiledOptimizerMath
from ..optimizers.runtime import resolve_optimizer_config
from .optimizer_tasks import _task_math_gradient
from .snapshots import _tensor_fingerprint


class _OptimizerCompilation:
    """Implementation fragment sharing the ParameterStore's state and lock."""

    def _prepare_optimizer_compilation(self, plan: Any, options: Any) -> None:
        self._optimizer_compile_options = None if options is None else prepare_compile_options(options)
        boundaries, groups, local = set(), [], False
        for bucket in plan.buckets:
            if len(bucket.owner_ranks) > 1 and not self.optimizer_task_keys.intersection(bucket.keys):
                boundary = ("bucket", bucket.id)
                source = min(bucket.optimizer_owners, key=lambda item: item.group.ranks).owner_rank
                groups.append((source, tuple((rank, boundary) for rank in bucket.owner_ranks)))
                boundaries.add(boundary)
                boundaries.update(("parameter", key) for key in bucket.keys)
                local |= self.rank in bucket.owner_ranks
        copies = {}
        for task in self.optimizer_tasks.values():
            copies.setdefault(task.replica_key, []).append(task)
        for tasks in copies.values():
            if len(tasks) > 1:
                source = min(tasks, key=lambda task: (task.copy_index, task.group.ranks)).host_rank
                members = tuple((task.host_rank, ("task", task.id)) for task in tasks)
                groups.append((source, members))
                boundaries.update(boundary for _, boundary in members)
                local |= any(rank == self.rank for rank, _ in members)
        self._replicated_optimizer_boundaries = frozenset(boundaries)
        self._optimizer_artifact_groups = tuple(groups)
        self._optimizer_artifact_buckets = {bucket.id: bucket for bucket in plan.buckets}
        if local and options is not None:
            self._replicated_optimizer_compile_options = prepare_compile_options(options, fixed_choices=True)
            self._optimizer_compile_environment = compile_environment(
                self.device, backend=self._replicated_optimizer_compile_options["backend"],
                options=self._replicated_optimizer_compile_options.get("options"))
            require_compile_artifact_support()

    def _optimizer_compile_record(self, boundary: Any, tensors: tuple[Any, ...]) -> Any:
        if (boundary not in self._replicated_optimizer_boundaries
                or self._replicated_optimizer_compile_options is None):
            return None
        geometry = tuple((tuple(value.shape), str(value.dtype), tuple(value.stride()),
                          value.storage_offset(), value.device.type) for value in tensors)
        return self._replicated_optimizer_compile_options, self._optimizer_compile_environment, geometry

    def _optimizer_static_controls(self) -> tuple[str, ...]:
        if self._replicated_optimizer_compile_options is None:
            return ()
        configs = {id(entry.spec.optimizer): entry.spec.optimizer for entry in self.entries.values()}
        configs.update((id(state.task.optimizer), state.task.optimizer) for state in self.optimizer_unit_states.values())
        return tuple(sorted({control for config in configs.values()
            for field, control in getattr(config, "bindings", ())
            if field not in (get_optimizer(config).compile_dynamic_fields(config) or ())}))

    def _admit_optimizer_artifact_groups(self, packets: list[Any]) -> None:
        active = []
        for source, members in self._optimizer_artifact_groups:
            boundary = next(boundary for rank, boundary in members if rank == source)
            kind, key = boundary
            record = (packets[source][0][self._optimizer_artifact_buckets[key].keys[0]][2]
                      if kind == "bucket" else packets[source][1][key][1])
            if record is not None:
                active.append((source, members))
        self._optimizer_artifact_groups = tuple(active)
        self._optimizer_artifact_controls = tuple(sorted({name for packet in packets for name in packet[2]}))

    def _optimizer_sample(self, boundary: Any, mode: str, context: Any, scratch: ExitStack) -> Any:
        """One independent bucket/task sample, released before preparing another."""
        import torch

        def buffers(templates, device, *, packed):
            recipe = AllocationRecipe.from_templates(templates)
            if not recipe.nbytes:
                return {}
            pool = PinnedPool(recipe.nbytes, pin=False, device=device)
            if packed:
                pool.prepare("sample", dict(recipe.required), 1, persistent=False)
            batch = pool.allocate_recipe(recipe, group="sample" if packed else None)
            scratch.callback(batch.release)
            for tensor in batch.tensors.values():
                tensor.fill_(.25)
            return batch.tensors

        kind, key = boundary
        if kind == "task":
            task = self.optimizer_tasks[key]
            config = resolve_optimizer_config(task.optimizer, context)
            gradient = _task_math_gradient(torch.full(task.shape, .125, dtype=torch.float32, device=self.device), task)
            # Custom task initializers may return strided or aliased state.
            # Recreate its metadata on independent storage, without invoking the
            # initializer or reading live values. Match compute_task's transfer
            # afterward: .to(device) may preserve aliases or make separate copies.
            storage_groups = {}
            for name, value in self.optimizer_unit_states[key].states.items():
                storage_groups.setdefault(value.untyped_storage()._cdata, []).append((name, value))
            samples, views = {}, {}
            for members in storage_groups.values():
                first = members[0][1]
                start = min(value.storage_offset() for _, value in members)
                end = max(value.storage_offset() + (1 + sum((size - 1) * stride
                    for size, stride in zip(value.shape, value.stride())) if value.numel() else 0)
                    for _, value in members)
                storage = torch.full((end - start,), .25, dtype=first.dtype, device=first.device)
                for name, value in members:
                    if id(value) not in views:
                        views[id(value)] = storage.as_strided(value.shape, value.stride(),
                                                             value.storage_offset() - start)
                    samples[name] = views[id(value)]
            states = {name: samples[name].to(device=self.device, non_blocking=True)
                      for name in self.optimizer_unit_states[key].states}
            requests, targets = [(gradient, states, config, 1)], None
        else:
            bucket = self.buckets[key]
            cpu = mode == "prepare"
            device = "cpu" if cpu else self.device
            # Preserve packed parameter relationships within this bucket without
            # allocating the unrelated prefix of a persistent model arena.
            gradients = torch.full((bucket.numel,), .125, device=device,
                dtype=getattr(torch, bucket.grad_storage_dtype) if mode != "finish" else torch.float32)
            recipe = self._optimizer_bucket_recipe(bucket)
            component = bucket.master_weight_residency == "device" or bucket.optimizer_state_residency == "device"
            pool = self.weights.device_pool is not None
            # State arenas omit parameters that do not use a field. Preserve
            # their actual relative regions, not the gradient bucket offsets.
            # Only this bucket's spans are allocated; unrelated arena prefixes
            # and suffixes remain outside preparation scratch.
            persistent, state_regions = {}, {}
            if mode != "finish" and (cpu or bucket.optimizer_state_residency == "device"):
                for member in bucket.keys:
                    for name in self.entries[member].optimizer_state:
                        buffer, region = self.layout_plan.region(member, "state", name)
                        state_regions.setdefault(buffer.id, []).append((member, name, region))
                for regions in state_regions.values():
                    start = min(region.offset_elements for _, _, region in regions)
                    end = max(region.offset_elements + region.numel for _, _, region in regions)
                    storage = torch.full((end - start,), .25, dtype=torch.float32, device=device)
                    for member, name, region in regions:
                        persistent[member, name] = storage.narrow(
                            0, region.offset_elements - start, region.numel).view(region.shape)
            # Staged component fields and candidates retain the runtime's typed
            # slot recipe, including its separate input/output allocations.
            staged = buffers(recipe.component_in, device, packed=pool) if component else {}
            requests, targets = [], None if cpu else []
            calculations = []
            for region in bucket.regions:
                config = resolve_optimizer_config(self.entries[region.key].spec.optimizer, context)
                plan = get_optimizer(config).plan(region.shape, config)
                if mode != "finish" or plan.has_cpu_transform:
                    calculations.append((region, config, plan))
            if mode == "finish":
                payloads, templates = {}, {}
                for region, _, plan in calculations:
                    payloads[region.key] = torch.empty(region.shape, device="meta",
                        dtype=getattr(torch, plan.phases[plan.cpu_offload_boundary].input_dtype))
                    templates[region.key] = torch.empty(region.shape, device="meta",
                        dtype=getattr(torch, plan.phases[-1].output_dtype))
                outputs = buffers(templates, device, packed=pool)
                staged = buffers(payloads, device, packed=pool)
            else:
                outputs = {} if cpu else buffers(recipe.component_out if component else recipe.outgoing,
                                                 device, packed=pool)
                incoming = buffers(recipe.incoming, device, packed=pool) if not component and not cpu else {}
            for region, config, plan in calculations:
                def view(value):
                    return value.narrow(0, region.offset_elements, region.numel).view(region.shape)
                gradient = (staged[region.key] if mode == "finish" else
                            staged[f"gradient:{region.key}"] if component and bucket.gradient_residency == "cpu"
                            else view(gradients))
                states = ({} if mode == "finish" else {
                    name: staged[f"state:{region.key}:{name}"] if component and bucket.optimizer_state_residency == "cpu"
                    else persistent[region.key, name] if cpu or bucket.optimizer_state_residency == "device"
                    else view(incoming[name]) for name in plan.state_names})
                requests.append((gradient, states, config, 1))
                if targets is not None:
                    direction = (outputs[region.key] if mode == "finish" else
                                 outputs[f"direction:{region.key}"] if component else view(outputs["direction"]))
                    targets.append((direction, {name: outputs[f"state:{region.key}:{name}"] if component
                                    else view(outputs[f"state:{name}"]) for name in states}))
        if not requests:
            return None
        values, states, configs, steps = zip(*requests)
        specs = tuple((algorithm, algorithm.plan(tuple(value.shape), config), config)
                      for value, config in zip(values, configs) for algorithm in (get_optimizer(config),))
        prepared = CompiledOptimizerMath(specs, mode=mode,
            compile_options=self._replicated_optimizer_compile_options, shared_artifact=True)
        return prepared, (values, states, configs, steps), dict(coefficient=.75,
            destinations=None if targets is None else tuple(targets))

    def prepare_optimizer_artifacts(self, context: Any = None) -> None:
        """All ranks prepare owner artifacts before entering the execution graph.

        Repeated calls with unchanged static controls return without discovery,
        tensor allocation or communication. Numerical controls remain call inputs.
        """
        if not self._optimizer_artifact_groups:
            return
        key = tuple((name, context.values[name]) for name in self._optimizer_artifact_controls)
        if key == self._optimizer_artifact_key:
            return
        import torch

        groups = self._communicator.groups
        def agree(error, record=None):
            packets = groups.exchange_cpu_metadata((None if error is None else f"{type(error).__name__}: {error}", record))
            failures = [item[0] for item in packets if item[0] is not None]
            if failures:
                raise ValueError("Optimizer artifact preparation failed: " + "; ".join(failures)) from error
            return packets

        with self.lock, torch.no_grad():
            failure = None
            try:
                self.weights.require_drained()
                self._require_optimizer_tasks_drained()
            except Exception as error:
                failure = error
            agree(failure)
            pending = {}
            for source, members in self._optimizer_artifact_groups:
                boundary = next((item for rank, item in members if rank == self.rank), None)
                # The global layout fixes the production path on every rank.
                first = members[0][1]
                bucket = self._optimizer_artifact_buckets[first[1]] if first[0] == "bucket" else None
                cpu = (bucket is not None and (bucket.gradient_residency == "cpu" or bucket.host_gradient_reduction)
                       and bucket.master_weight_residency == bucket.optimizer_state_residency == "cpu")
                for mode in (("prepare", "finish") if cpu else ("update",)):
                    sample, failure = None, None
                    with ExitStack() as scratch:
                        try:
                            if boundary is not None:
                                sample = self._optimizer_sample(boundary, mode, context, scratch)
                        except Exception as error:
                            failure = error
                        packets = agree(failure, None if sample is None else sample[0].artifact_signature)
                        expected = packets[source][1]
                        if any(packets[rank][1] != expected for rank, _ in members):
                            raise ValueError("Optimizer artifact calculation schemas disagree")
                        if expected is None:
                            continue
                        artifact, failure = None, None
                        try:
                            if self.rank == source:
                                prepared, args, kwargs = sample
                                artifact = prepared.export_artifact(*args, **kwargs)
                        except Exception as error:
                            failure = error
                        agree(failure)
                        artifact = groups.broadcast_cpu_bytes(artifact, source=source)
                        result, failure = None, None
                        try:
                            if sample is not None:
                                prepared, args, kwargs = sample
                                def validate():
                                    prepared.load_artifact(artifact)
                                    return prepared(*args, **kwargs)
                                values = run_compile_validation(validate, device=args[0][0].device)
                                tensors = tuple(value for direction, states in values for value in (direction, *states.values()))
                                if any(not bool(torch.isfinite(value).all()) for value in tensors):
                                    raise ValueError("Optimizer artifact produced nonfinite validation outputs")
                                result = tuple(_tensor_fingerprint(value) for value in tensors)
                                pending[(boundary, mode)] = (prepared.signature, prepared)
                        except Exception as error:
                            failure = error
                        packets = agree(failure, result)
                        if any(packets[rank][1] != packets[source][1] for rank, _ in members):
                            raise ValueError("Optimizer artifact validation outputs disagree between replicas")
                        sample = artifact = values = tensors = prepared = args = kwargs = None
            self._compiled_optimizer_math.update(pending)
            self._optimizer_artifact_key = key
