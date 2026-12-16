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


def _partition(config, shape, weights, rank, size, layout, sequence_parallel, tp_size, experts, replicated,
               attention_tokens):
    if layout == "ep":
        count, remainder = divmod(experts, size)
        if remainder:
            raise ValueError("num_experts must be divisible by EP size")
        owned = range(rank * count, (rank + 1) * count)
        indices = {key: (slice(None) if int(key.split(".")[1]) in owned else None)
                   for key in weights if key.startswith("experts.")}
        indices["router.weight"] = ...
        rows, extra = divmod(shape[0] * shape[1], size)
        start = rows * rank + min(rank, extra)
        return _Partition(... if replicated else slice(start, start + rows + (rank < extra)),
                          indices, flatten=not replicated)

    if layout != "tp_cp":
        tp_size = size if layout == "tp" else 1
    elif not 1 < tp_size < size or size % tp_size:
        raise ValueError("tp_cp requires nontrivial TP and CP axes forming a rectangle")
    cp_rank, tp_rank = divmod(rank, tp_size)
    tokens = ...
    if layout != "tp" or sequence_parallel:
        tokens = (slice(None), attention_tokens(
            shape[1], tp_size=tp_size, tp_rank=tp_rank, cp_size=size // tp_size, cp_rank=cp_rank,
            sequence_parallel=sequence_parallel,
            layout="dual_chunk_swap" if layout == "dual_chunk_swap" else "contiguous"))
    indices = dict.fromkeys(weights, ...)
    if tp_size > 1:
        attention = "qkv.weight" in weights
        if (config.num_heads if attention else config.intermediate_size) % tp_size:
            raise ValueError("Attention heads or FFN intermediate width must be divisible by TP size")
        width = config.hidden_size if attention else config.intermediate_size
        step = width // tp_size
        shard = slice(tp_rank * step, (tp_rank + 1) * step)
        for key in weights:
            if key.startswith("qkv."):
                indices[key] = [offset + i for offset in (0, width, 2 * width) for i in range(shard.start, shard.stop)]
            elif key.startswith(("gate.", "up.")):
                indices[key] = shard
            elif key in ("projection.weight", "down.weight"):
                indices[key] = (slice(None), shard)
    return _Partition(tokens, indices, token_source=sequence_parallel or tp_rank == 0, weight_source=cp_rank == 0)


def _operands(torch, shape, setup, dtype, seed, training, routing, size):
    hidden, weights, gradient = comparison_operands(torch, shape, setup, dtype, seed, training=training)
    if routing != "random":
        # Route through the actual top-k operator. Spread keeps every destination
        # busy while leaving unused experts on every rank.
        k = setup["conditions"]["top_k"]
        router = weights["router.weight"].zero_()
        groups = size if routing == "spread" else 1
        per_group, remainder = divmod(router.shape[0], groups)
        if remainder or k > per_group or groups > shape[-1]:
            raise ValueError("Spread routing needs equal EP shards, top_k local experts and one feature per rank")
        hidden[..., :groups].zero_()
        for index in range(groups):
            hidden.view(-1, shape[-1])[index::groups, index] = 1
            start = index * per_group
            router[start:start + k, index] = torch.linspace(1.5, 0.5, k, device="cpu", dtype=dtype)
    return hidden, weights, gradient


def _evaluate(torch, forward, hidden, weights, gradient):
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
                                            allow_unused="router.weight" in weights)
            for (key, value), grad in zip(variables.items(), gradients, strict=True):
                if grad is None:
                    if not key.startswith("experts."):
                        raise ValueError(f"Missing gradient for {key}")
                    # A dropless route can leave a complete expert idle.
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
        results = _evaluate(torch, forward, x, fields, None if dy is None else dy.reshape(hidden.shape))
        return partition.project(results)

    def resource_bytes(_):
        sizes = sum(value.nbytes for key, value in local.items() if key in partition.parameters)
        sizes += sum(tile.nbytes for key, (_, _, tile) in distributed.items()
                     if key in partition.parameters and tile is not None)
        return {"observed": {"tensor.parameters": sizes}}

    return ComponentTrial(run, observe=observe, resource_bytes=resource_bytes)


def _native_trial(torch, logical, setup, name, mode, dtype, target, group, resources, partition,
                  layout, sequence_parallel, cp_comm_type, replicated, routing, hidden, weights, gradient, observe):
    communication = bind_communication(group, operations=("all_reduce",))
    info = get_component_info(logical.kind, name)
    if target.type not in info.devices or info.parameter_schema != setup["parameter_schema"]:
        return f"{name} requires a matching device and logical parameter schema"
    axis = "cp" if layout == "dual_chunk_swap" else layout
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
    if (adapter == "transformer_engine") != (layout == "dual_chunk_swap"):
        return f"{name} does not use the requested CP token order"
    if (name == "replicated_expert_parallel") != replicated:
        return f"{name} does not use the requested EP token distribution"
    kwargs = dict(group=communication.group_spec, process_group=group)
    reductions = {"tp": communication, "cp": communication}
    if logical.kind == "attention" and axis in ("tp", "tp_cp"):
        kwargs["sequence_parallel"] = sequence_parallel
    if axis == "tp_cp":
        for direction in ("tp", "cp"):
            handle = resources.get(f"{direction}_group")
            if handle is None:
                return "tp_cp requires caller-owned tp_group and cp_group resources"
            reductions[direction] = bind_communication(handle, operations=("all_reduce",))
            kwargs[f"{direction}_group"] = reductions[direction].group_spec
            kwargs[f"{direction}_process_group"] = handle
    if adapter == "transformer_engine":
        kwargs["cp_comm_type"] = cp_comm_type
    if axis == "ep":
        kwargs.update({key: setup["conditions"][key] for key in ("num_experts", "top_k")})
        if adapter in ("deep_ep", "flash_comm"):
            config = setup["config"]
            if config.bias or config.hidden_size % 128 or config.intermediate_size % 128:
                return f"{name} requires bias-free experts with widths divisible by 128"
            size = kwargs["group"].size
            rows = hidden.shape[0] * hidden.shape[1]
            experts = kwargs["num_experts"]
            if adapter == "flash_comm" and (rows < size or (
                    routing == "hot" and kwargs["top_k"] <= experts - experts // size)):
                return "FlashComm requires nonempty source and destination ranks"
            resource = "buffer" if adapter == "deep_ep" else "kernels"
            if resources.get(resource) is None:
                return f"{name} requires caller-owned {resource}"
            kwargs[resource] = resources[resource]
            if adapter == "deep_ep":
                kwargs["max_tokens_per_rank"] = (rows + size - 1) // size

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
        devices = [target.index] if target.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.device("cpu"):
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
        results = _evaluate(torch, lambda value, _: module(value), x, parameters, dy)
        if dy is not None:
            if axis in ("cp", "tp_cp"):
                for key in parameters:
                    reductions["cp"].all_reduce(results[f"{key}_gradient"])
            if sequence_parallel and "projection.bias" in parameters:
                reductions["tp"].all_reduce(results["projection.bias_gradient"])
            if axis == "ep":
                communication.all_reduce(results["router.weight_gradient"])
        return results

    def resource_bytes(_):
        return {"observed": {"tensor.parameters": sum(value.nbytes for value in parameters.values())}}

    return ComponentTrial(run, start=start, observe=validate, metadata=metadata, resource_bytes=resource_bytes)


def parallel_inputs(*, logical, resources, batch_size, sequence_length, hidden_size, mode, dtype,
                    layout=None, sequence_parallel=False, tp_size=0, cp_comm_type="p2p",
                    replicated=False, routing="random", attention_tokens=None, **options):
    """Use the local declaration's configuration, state schema and reference equations."""
    shape = batch_size, sequence_length, hidden_size
    if min(shape) < 1 or mode not in ("training", "prefill", "decode"):
        raise ValueError("Expected positive dimensions and a supported execution mode")
    if mode == "decode" and (logical.kind == "attention" or sequence_length != 1):
        raise ValueError("Parallel decode is supported for one-token FFNs only")
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("Expected a floating component dtype")
    if layout is None:
        layout = "ep" if "num_experts" in options else "tp"
    elif layout not in ("tp", "cp", "tp_cp", "dual_chunk_swap"):
        raise ValueError("Unknown attention layout")
    if routing not in ("random", "hot", "spread"):
        raise ValueError("Expected random, hot or spread expert routing")
    if replicated and mode == "training":
        raise ValueError("Replicated EP requires prefill or decode")
    if sequence_parallel and layout not in ("tp", "tp_cp"):
        raise ValueError("Sequence parallelism requires a TP axis")
    if (layout == "tp_cp" and tp_size < 2) or (layout != "tp_cp" and tp_size != 0):
        raise ValueError("Set tp_size only for a TP × CP rectangle")
    if cp_comm_type not in ("p2p", "a2a", "all_gather") or (cp_comm_type != "p2p" and layout != "dual_chunk_swap"):
        raise ValueError("CP communication selection requires DualChunkSwap")
    if resources is not None and not isinstance(resources, Mapping):
        raise TypeError("Expected a mapping of caller-owned resources")
    setup = logical.declaration.inputs(shape, **options)
    experts = options.get("num_experts")
    training = mode == "training"

    def prepare(name, group, target, rank, size, precision, seed):
        import torch

        storage = getattr(torch, dtype)
        hidden, weights, gradient = _operands(torch, shape, setup, storage, seed, training, routing, size)
        partition = _partition(setup["config"], shape, weights, rank, size, layout, sequence_parallel,
                               tp_size, experts, replicated, attention_tokens)

        def forward(value, state):
            if "functional" in setup:
                return setup["functional"](torch, value, state)
            return setup["formula"](value, state)

        if name == "reference":
            def high():
                values = logical.reference_outputs(hidden, weights, output_gradient=gradient, dtype=precision,
                                                   mode=mode, **options)
                return partition.project(values)

            def formula():
                compute = getattr(torch, precision)
                values = _evaluate(torch, forward, hidden.to(compute), {k: v.to(compute) for k, v in weights.items()},
                                   None if gradient is None else gradient.to(compute))
                return partition.project(values)

            return ComponentTrial(high, formula=formula)

        def observe(results):
            if any(value.dtype != storage for value in results.values()):
                raise ValueError(f"Expected component outputs and gradients in {dtype}")
            return results

        if name == "functional":
            trial = _functional_trial(torch, forward, partition, hidden, weights, gradient, target, group, observe)
        else:
            trial = _native_trial(torch, logical, setup, name, mode, dtype, target, group, resources or {}, partition,
                                  layout, sequence_parallel, cp_comm_type, replicated, routing, hidden, weights,
                                  gradient, observe)
        if isinstance(trial, str) or "describe_operands" not in setup:
            return trial
        details = setup["describe_operands"](hidden, weights)
        return replace(trial, metadata=ChainMap(trial.metadata, details))

    loose = dtype in ("bfloat16", "float16")
    scope = "completed parallel component forward including communication"
    if training:
        scope += ", backward and required replica gradient sums"
    return dict(prepare=prepare, metrics=setup["metrics"](mode=mode, dtype=dtype),
                timing_scope=scope, rtol=0.03 if loose else 3e-4, atol=0.03 if loose else 3e-5)
