"""Prepared local inference comparisons for complete FP8 and NVFP4 components."""
from __future__ import annotations

from contextlib import ExitStack, closing
from functools import partial

from ...backends.flashinfer_linear import FlashInferLinearBackend, _check_device, _require_flashinfer
from ...backends.flashinfer_moe import FlashInferMoEBackend
from .registry import ComponentTrial, resolve_components, use_components
from .utils import bind_component_kernels, comparison_operands


def _build(logical, setup, name, quantized, dtype):
    builder = logical.source.component_builder(setup["config"], logical.kind, name)
    if "build_module" in setup:
        module, _ = setup["build_module"](builder)
        return module
    if not quantized:
        return builder.component(logical.kind)
    factory = resolve_components(builder.components)[logical.kind]

    @use_components(**{logical.kind: partial(factory, output_dtype=dtype)})
    def construct(scoped):
        return scoped.component(logical.kind)

    return construct(builder)


def _expert_slots(torch, module, weights):
    """Build canonical checkpoint tensors before the backend prepares its native layout."""
    slots = {"router.weight": weights["router.weight"]}
    count = module.num_experts
    for prefix, names in (("w13", ("up", "gate")), ("w2", ("down",))):
        matrices = [weights[f"experts.{index}.{name}.weight"] for index in range(count) for name in names]
        rows, cols = matrices[0].shape
        if module.moe_backend == "flashinfer_fp8_moe":
            # Each 128x128 block has an independent FP32 dequantization multiplier.
            blocks = torch.stack(matrices).float().reshape(count, -1, 128, cols // 128, 128)
            scales = blocks.abs().amax((2, 4)).clamp_min_(1e-12).div_(448.)
            blocks.div_(scales[:, :, None, :, None]).clamp_(-448., 448.)
            slots[f"{prefix}_weight"] = blocks.to(torch.float8_e4m3fn).reshape(count, -1, cols)
            slots[f"{prefix}_scale"] = scales
        else:
            # Keep the two first-layer global scales distinct and in [up, gate] order.
            matrix = matrices[0]
            with closing(FlashInferLinearBackend("flashinfer_nvfp4", cols, rows, matrix.dtype,
                                                 matrix.device, quantized=True)) as encoder:
                packed = [encoder.prepare_weight(value) for value in matrices]
            for key, field in (("weight", "weight"), ("weight_scale", "scale"),
                               ("weight_global_scale", "global_scale")):
                name = f"{prefix}_{field}"
                slots[name] = torch.stack([part[key] for part in packed]).reshape_as(getattr(module, name))
    return slots


def _bind(torch, module, weights, stack, dtype, target, quantized):
    backends = {}
    for path, part in module.named_modules():
        if hasattr(part, "moe_backend"):
            backend = FlashInferMoEBackend(part.moe_backend, part.hidden_size, part.intermediate_size,
                                           part.num_experts, part.top_k, dtype, target, quantized=quantized)
            stack.callback(backend.close)
            if quantized:
                weights = _expert_slots(torch, part, weights)
        elif hasattr(part, "projection_backend"):
            backend = FlashInferLinearBackend(part.projection_backend, part.in_features, part.out_features,
                                              dtype, target, quantized=quantized)
            stack.callback(backend.close)
            if quantized:
                prefix = f"{path}." if path else ""
                slots = backend.prepare_weight(weights.pop(prefix + "weight"))
                weights.update({prefix + key: value for key, value in slots.items()})
        else:
            continue
        backends[id(part)] = backend
    if not backends:
        raise ValueError("Expected a prepared projection or routed MoE backend")
    return backends, weights


def _inputs(*, logical, resources, batch_size, sequence_length, hidden_size, dtype, mode, **options):
    shape = (batch_size, sequence_length, hidden_size)
    if resources is not None or min(shape) < 1 or dtype not in ("float16", "bfloat16"):
        raise ValueError("Expected local FP16 or BF16 inference with positive dimensions")
    if mode not in ("prefill", "decode") or (mode == "decode" and sequence_length != 1):
        raise ValueError("Expected prefill or single-token decode")
    if logical.kind == "attention" and mode != "prefill":
        raise ValueError("Uncached SDPA compares full-sequence prefill")
    moe = "num_experts" in options
    if moe and (dtype != "bfloat16" or options["bias"]):
        raise ValueError("Prepared local MoE requires BF16 and bias=False")
    setup = logical.declaration.inputs(shape, **options)

    def prepare(name, group, target, rank, size, precision, seed):
        import torch

        reference = precision is not None or name == logical.reference
        if reference:
            name = logical.reference
        boundary = precision or dtype
        compute = getattr(torch, boundary)
        functional = setup.get("functional") if reference else None
        metadata = {"dtype": boundary, "backend": "torch"}
        quantized = False
        if functional is None:
            info = logical.source.get_component_info(logical.kind, name)
            ports = {"activation": boundary}
            contracts = [c for c in info.find_contracts(mode=mode, inputs=ports, outputs=ports)
                         if not c.communication and c.autocast == "disabled"]
            if len(contracts) != 1:
                return "Requires one matching local contract with autocast disabled"
            contract = contracts[0]
            quantized = "weight_scale" in contract.forward.inputs
            metadata.update(backend=info.backend, contract=contract.to_dict(), prequantized=quantized)
        if target.type == "cuda" and boundary == "bfloat16" and not torch.cuda.is_bf16_supported():
            return "The selected device does not support BF16"
        if not reference:
            if (moe or quantized) and (hidden_size % 128 or options.get("intermediate_size", 0) % 128):
                return "Prequantized projections and routed MoE require widths divisible by 128"
            try:
                _check_device(torch, target)
            except ValueError as error:
                return str(error)
            _require_flashinfer()

        # Promote the exact rounded values used by the timed implementations.
        inputs, weights, _ = comparison_operands(torch, shape, setup, getattr(torch, dtype), seed)
        if "describe_operands" in setup:
            metadata.update(setup["describe_operands"](inputs, weights))
        inputs = inputs.to(device=target, dtype=compute)
        weights = {key: value.to(device=target, dtype=compute) for key, value in weights.items()}
        with ExitStack() as stack, torch.no_grad():
            backends = {}
            if functional is None:
                with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                    module = _build(logical, setup, name, quantized, dtype).eval()
                logical.source.bind_component_contract(module, contract.name, mode=mode)
                module.to(device=target, dtype=None if quantized else compute)
                if not reference:
                    backends, weights = _bind(torch, module, weights, stack, compute, target, quantized)
                    if target.type == "cuda":
                        stack.callback(torch.cuda.synchronize, target)
                if any(param.dtype != weights[key].dtype for key, param in module.named_parameters()):
                    raise ValueError("Component physical parameter dtypes disagree with prepared tensors")
                module.load_state_dict(weights, strict=True)
                forward = module
            else:
                forward = partial(functional, torch, weights=weights)
            metadata["parameter_bytes"] = sum(value.nbytes for value in weights.values())

            kernels = {key: backend.run for key, backend in backends.items()}

            def resource_bytes(_):
                return {"observed": {"tensor.parameters": metadata["parameter_bytes"],
                                     "persistent.prepared_weights": sum(item.nbytes for item in backends.values())}}

            def run():
                with torch.no_grad(), bind_component_kernels(kernels):
                    return forward(inputs)

            def observe(output):
                if output.dtype != compute or tuple(output.shape) != setup.get("output_shape", shape):
                    raise ValueError("Component output disagrees with the declared shape or dtype")
                return {"output": output}

            def formula():
                return logical.reference_outputs(inputs, weights, dtype=precision, mode=mode, **options)

            def start():
                if precision is None:
                    run()  # Prepare lazy weight caches and JIT even when warmup is zero.

            return ComponentTrial(run, start=start, observe=observe, metadata=metadata, close=stack.pop_all().close,
                                  formula=formula if precision is not None else None, resource_bytes=resource_bytes)

    conditions = dict(setup["conditions"])
    if logical.kind == "attention":
        conditions["attention_backend"] = "sdpa"
    return dict(prepare=prepare, metrics=setup["metrics"](mode=mode, dtype=dtype),
                conditions=conditions, rtol=0.03, atol=0.03,
                timing_scope=setup["timing_scope"] + " forward including activation quantization"
                " where applicable, excluding weight preparation")
