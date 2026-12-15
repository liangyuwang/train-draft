"""Local prefill and decode comparison using an injected, invocation-scoped cache."""
from __future__ import annotations

from ..metrics import attention_metrics
from ..registry import ComponentTrial
from ..utils import comparison_operands


def _inference_inputs(*, logical, resources, batch_size, sequence_length, hidden_size, num_heads,
                      bias, dtype, mode, cache, history_length, page_size):
    if min(batch_size, sequence_length, page_size) < 1 or history_length < 0:
        raise ValueError("Expected positive batch, query and page sizes and nonnegative history_length")
    if mode not in ("prefill", "decode") or mode == "decode" and (sequence_length != 1 or not cache):
        raise ValueError("Expected prefill or single-token decode with cache=True")
    if history_length and not cache:
        raise ValueError("history_length requires cache=True")
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("Unsupported attention dtype")
    total = history_length + sequence_length
    shape = (batch_size, total, hidden_size)
    recipe = logical.declaration.inputs(shape, num_heads=num_heads, bias=bias)

    def prepare(name, group, target, rank, size, precision, seed):
        import torch

        measured = getattr(torch, dtype)
        inputs, weights, _ = comparison_operands(torch, shape, recipe, measured, seed)
        if precision is not None:
            # Replay the entire prefix on CPU. Only the measured call needs a paged cache.
            hidden = inputs.to(getattr(torch, precision))
            state = {key: value.to(hidden.dtype) for key, value in weights.items()}

            def outputs(formula=False):
                if formula:
                    output = recipe["formula"](hidden, state)
                else:
                    output = logical.reference_outputs(hidden, state, dtype=precision, mode="prefill",
                                                       num_heads=num_heads, bias=bias)["output"]
                result = {"output": output[:, history_length:]}
                if cache:
                    qkv = torch.nn.functional.linear(hidden, state["qkv.weight"], state.get("qkv.bias"))
                    _, key, value = qkv.unflatten(-1, (3, num_heads, -1)).unbind(2)
                    result.update(key=key, value=value)
                return result

            return ComponentTrial(outputs, formula=lambda: outputs(True))

        source = logical.source
        info = source.get_component_info("attention", name)
        if (info.parameter_schema != recipe["parameter_schema"] or info.parameter_layout_kind != "direct"
                or info.parameter_layout_recipe != recipe["parameter_layout_recipe"]):
            return "Expected the direct causal attention projection layout"
        ports, outputs = {"activation": dtype, "weight": dtype}, {"activation": dtype}
        contracts = [item for item in info.find_contracts(mode=mode, inputs=ports, outputs=outputs)
                     if not item.communication and item.autocast == "disabled"
                     and item.forward.inputs == ports and item.forward.outputs == outputs]
        if target.type not in info.devices or len(contracts) != 1:
            return f"{name} requires a local {mode} contract on {target.type} for {dtype}"
        if cache and resources is None:
            return "Cached attention requires an injected cache factory"
        issue = recipe["check_candidate"](name, torch)
        if issue is not None:
            return issue[1]
        if target.type == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            return f"{target} does not support bfloat16"
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            module = source.component_builder(recipe["config"], "attention", name).component("attention")
        if cache and not callable(getattr(module, "cache_spec", None)):
            return f"{name} only accepts uncached prefill"
        backend = getattr(module, "cache_backend", None)
        if not cache and backend and not getattr(module, "supports_uncached_forward", False):
            return f"{name} requires an explicit cache"
        source.bind_component_contract(module, contracts[0].name, mode=mode)
        module.to(device=target, dtype=measured).eval()
        module.load_state_dict(weights)
        query = inputs[:, history_length:].contiguous().to(target)
        metadata = {"contract": contracts[0].to_dict(), "backend": info.backend}
        view = None

        @torch.no_grad()
        def run():
            return module(query, positions=view.positions, cache=view) if cache else module(query)

        def observe(output):
            if output.dtype != measured:
                raise ValueError(f"Expected output dtype {dtype}")
            result = {"output": output}
            if cache:
                key, value, valid = view.read()
                if key.dtype != measured or value.dtype != measured or not valid.all().item():
                    raise ValueError("Expected a complete cache in the measured dtype")
                result.update(key=key, value=value)
            return result

        def resource_bytes(_):
            sizes = {"tensor.parameters": sum(value.nbytes for value in module.parameters())}
            if cache:
                # Backend storage includes fixed workspace and planning metadata.
                for key, scope in (("cache_bytes", "kv_pool"), ("cache_backend_bytes", "cache_backend")):
                    if key in owner.metadata:
                        sizes[f"persistent.{scope}"] = owner.metadata[key]
            return {"observed": sizes}

        if not cache:
            return ComponentTrial(run, observe=observe, metadata=metadata, resource_bytes=resource_bytes)

        prefix = inputs[:, :history_length].contiguous().to(target)
        owner = resources(module.cache_spec("attention"), backend=backend, batch_size=batch_size,
                          max_seq_len=total, page_size=page_size, dtype=measured, device=target)

        @torch.no_grad()
        def start():
            if history_length:
                state = owner.reset(history_length, "prefill")
                module(prefix, positions=state.positions, cache=state)
                owner.commit_prefix()

        @torch.no_grad()
        def reset():
            nonlocal view
            view = owner.reset(sequence_length, mode)

        return ComponentTrial(run, start=start, reset=reset, observe=observe, close=owner.close,
                              metadata={**metadata, **owner.metadata}, resource_bytes=resource_bytes)

    low = dtype in ("float16", "bfloat16")
    return dict(conditions={"shape": [batch_size, sequence_length, hidden_size], "dropout": 0.0, "causal": True},
                metrics=attention_metrics((batch_size, sequence_length, hidden_size), history_length)(
                    mode=mode, dtype=dtype),
                timing_scope="completed local attention forward including any KV writes, excluding prefix and planning",
                prepare=prepare, rtol=0.03 if low else 3e-4, atol=0.03 if low else 3e-5)
