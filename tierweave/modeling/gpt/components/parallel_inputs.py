"""Complete distributed component calls on deterministic logical operands.

Construction is local until the group runner admits every participant. The
functional baseline exchanges disjoint input / parameter tiles and evaluates
the complete operation. It never calls a candidate kernel or opens a group.
"""
from __future__ import annotations

from collections import ChainMap
from dataclasses import dataclass, replace
from typing import Any, Mapping

from ....communication.binding import bind_communication
from ...backends.device import module_initialization
from ..config import GPTComponents
from .registry import ComponentTrial, bind_component_contract, get_component_info, resolve_components
from .utils import comparison_operands


@dataclass(frozen=True)
class _Partition:
    """Ellipsis means replicated, None means absent. Other indices select local tiles."""

    tokens: Any
    parameters: Mapping[str, Any]
    flatten: bool = False
    token_source: bool = True
    weight_source: bool = True
    optional_gradients: frozenset[str] = frozenset()

    def rows(self, value):
        return value.reshape(-1, 1, value.shape[-1]) if self.flatten else value

    def project(self, results):
        local = {}
        for key, value in results.items():
            if key in ("output", "input_gradient"):
                local[key] = self.rows(value)[self.tokens]
            else:
                index = self.parameters[key.removesuffix("_gradient")]
                if index is not None:
                    local[key] = value[index]
        return local


def _evaluate(torch, forward, partition, hidden, weights, gradient):
    training = gradient is not None
    with torch.set_grad_enabled(training):
        hidden.requires_grad_(training)
        for parameter in weights.values():
            parameter.requires_grad_(training)
        output = forward(hidden, weights)
        results = {"output": output.detach()}
        if training:
            variables = {"input": hidden, **weights}
            gradients = torch.autograd.grad(output, tuple(variables.values()), gradient,
                                            allow_unused=bool(partition.optional_gradients))
            for (key, value), grad in zip(variables.items(), gradients, strict=True):
                if grad is None:
                    if key not in partition.optional_gradients:
                        raise ValueError(f"Missing gradient for {key}")
                    grad = torch.zeros_like(value)
                results[f"{key}_gradient"] = grad
        return results


def _functional_trial(torch, forward, partition, hidden, weights, gradient, target, group, observe):
    communication = bind_communication(group, operations=("all_reduce",))

    # One source for every element, including the replicated TP copies of
    # each CP token shard and the CP copies of each TP parameter shard.
    local, distributed = {}, {}
    fields = {"input": hidden, **weights}
    if gradient is not None:
        fields["cotangent"] = gradient
    for key, value in fields.items():
        tokens = key in ("input", "cotangent")
        index = partition.tokens if tokens else partition.parameters[key]
        source = partition.token_source if tokens else partition.weight_source
        if index is ...:
            local[key] = value.to(target)
            continue
        rows = partition.rows(value) if tokens else value
        tile = rows[index].to(target) if index is not None and source else None
        distributed[key] = rows.shape, index, tile

    def run():
        # Reconstruct only the partitioned fields, including the cotangent
        # for backward. The full graph already accounts for all replicas.
        fields = dict(local)
        for key, (size, index, tile) in distributed.items():
            full = torch.zeros(size, device=target, dtype=hidden.dtype)
            if tile is not None:
                full[index] = tile
            communication.all_reduce(full)
            fields[key] = full
        x = fields.pop("input").reshape(hidden.shape)
        dy = fields.pop("cotangent", None)
        results = _evaluate(torch, forward, partition, x, fields, None if dy is None else dy.reshape(hidden.shape))
        return partition.project(results)

    def resource_bytes(_):
        sizes = sum(value.nbytes for key, value in local.items() if key in partition.parameters)
        sizes += sum(tile.nbytes for key, (_, _, tile) in distributed.items()
                     if key in partition.parameters and tile is not None)
        return {"observed": {"tensor.parameters": sizes}}

    return ComponentTrial(run, observe=observe, resource_bytes=resource_bytes)


def _native_trial(torch, logical, setup, name, mode, dtype, target, group, resources, partition,
                  axis, configure, hidden, weights, gradient, observe):
    communication = bind_communication(group, operations=("all_reduce",))
    info = get_component_info(logical.kind, name)
    if target.type not in info.devices or info.parameter_schema != setup["parameter_schema"]:
        return f"{name} requires a matching device and logical parameter schema"
    inputs = {"activation": dtype, "weight": dtype}
    contracts = [c for c in info.find_contracts(mode=mode, inputs=inputs, outputs={"activation": dtype})
                 if c.autocast == "disabled" and len(c.communication) == 1
                 and c.communication[0].group == axis and communication.backend in c.communication[0].backends
                 and c.forward.inputs == inputs and c.forward.outputs == {"activation": dtype}]
    if mode == "training":
        contracts = [c for c in contracts if c.backward is not None
                     and c.backward.inputs == {**inputs, "output_gradient": dtype}
                     and c.backward.outputs == {"input_gradient": dtype, "weight_gradient": dtype}]
    if len(contracts) != 1:
        return f"{name} requires one matching {axis} contract for {mode} and {dtype}"
    contract, = contracts
    adapter = contract.communication[0].adapter
    kwargs = dict(group=communication.group_spec, process_group=group)
    reductions = ()
    if configure is not None:
        options = configure(name, adapter, communication, resources, setup["config"])
        if isinstance(options, str):
            return options
        extra, reductions = options
        kwargs.update(extra)

    factory = resolve_components(GPTComponents(**{logical.kind: name}))[logical.kind]
    x = partition.rows(hidden)[partition.tokens].contiguous().to(target)
    dy = None if gradient is None else partition.rows(gradient)[partition.tokens].contiguous().to(target)
    module = None
    parameters = {}
    versions = {}
    metadata = {"contract": contract.name, "adapter": adapter}

    def start():
        nonlocal module
        # Mesh construction may communicate. Enter only after all ranks
        # have admitted this implementation and its borrowed resources.
        with module_initialization(torch, target):
            module = factory(setup["config"], **kwargs)
        metadata["parallel_signature"] = module.parallel_signature
        module._tierweave_component_info = info
        bind_component_contract(module, contract.name, mode=mode)
        module.to(device=target, dtype=hidden.dtype).train(mode == "training")
        parameters.update(module.named_parameters())
        expected = partition.project(weights)
        projected = logical.project_parameters(module, weights)
        if expected.keys() != projected.keys() or any(not torch.equal(value, expected[key])
                                                      for key, value in projected.items()):
            raise ValueError("Declared parameter shards do not match the requested layout")
        with torch.no_grad():
            for key, value in projected.items():
                parameters[key].copy_(value)
        versions.update((value, value._version) for value in (x, *parameters.values()))
        if dy is not None:
            versions[dy] = dy._version

    def validate(results):
        if any(value._version != before for value, before in versions.items()):
            raise ValueError("Component modified its input, cotangent or parameters")
        return observe(results)

    def run():
        results = _evaluate(torch, lambda value, _: module(value), partition, x, parameters, dy)
        if dy is not None:
            for channel, keys in reductions:
                for key in parameters if keys is ... else keys:
                    channel.all_reduce(results[f"{key}_gradient"])
        return results

    def resource_bytes(_):
        return {"observed": {"tensor.parameters": sum(value.nbytes for value in parameters.values())}}

    return ComponentTrial(run, start=start, observe=validate, metadata=metadata, resource_bytes=resource_bytes)


def parallel_inputs(*, logical, resources, batch_size, sequence_length, hidden_size, mode, dtype,
                    axis, partition, configure=None, **options):
    """Partition the same logical operands for reference, functional and native trials.

    A family may configure native factory arguments and ordered gradient sums
    (communication, parameter names), with ellipsis selecting all parameters.
    """
    shape = batch_size, sequence_length, hidden_size
    if min(shape) < 1 or mode not in ("training", "prefill", "decode"):
        raise ValueError("Expected positive dimensions and a supported execution mode")
    if mode == "decode" and sequence_length != 1:
        raise ValueError("Parallel decode requires a single token")
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("Expected a floating component dtype")
    if resources is not None and not isinstance(resources, Mapping):
        raise TypeError("Expected a mapping of caller-owned resources")
    setup = logical.declaration.inputs(shape, **options)
    training = mode == "training"

    def prepare(name, group, target, rank, size, precision, seed):
        import torch

        storage = getattr(torch, dtype)
        hidden, weights, gradient = comparison_operands(torch, shape, setup, storage, seed, training=training)
        local = partition(setup["config"], hidden, weights, rank, size)

        def forward(value, state):
            if "functional" in setup:
                return setup["functional"](torch, value, state)
            return setup["formula"](value, state)

        if name == "reference":
            def high():
                values = logical.reference_outputs(hidden, weights, output_gradient=gradient, dtype=precision,
                                                   mode=mode, **options)
                return local.project(values)

            def formula():
                compute = getattr(torch, precision)
                values = _evaluate(torch, forward, local, hidden.to(compute),
                                   {k: v.to(compute) for k, v in weights.items()},
                                   None if gradient is None else gradient.to(compute))
                return local.project(values)

            return ComponentTrial(high, formula=formula)

        def observe(results):
            if any(value.dtype != storage for value in results.values()):
                raise ValueError(f"Expected component outputs and gradients in {dtype}")
            return results

        if name == "functional":
            trial = _functional_trial(torch, forward, local, hidden, weights, gradient, target, group, observe)
        else:
            trial = _native_trial(torch, logical, setup, name, mode, dtype, target, group, resources or {}, local,
                                  axis, configure, hidden, weights, gradient, observe)
        if isinstance(trial, str) or "describe_operands" not in setup:
            return trial
        details = setup["describe_operands"](hidden, weights)
        return replace(trial, metadata=ChainMap(trial.metadata, details))

    loose = dtype in ("bfloat16", "float16")
    scope = "completed parallel component forward including communication"
    if training:
        scope += ", backward and required replica gradient sums"
    return dict(prepare=prepare, requires_bfloat16=dtype == "bfloat16",
                metrics=setup["metrics"](mode=mode, dtype=dtype),
                timing_scope=scope, rtol=0.03 if loose else 3e-4, atol=0.03 if loose else 3e-5)
