"""Reference GPT admission and optional cached-kernel adaptation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ...core.communication import GroupSpec
from ...core.module_effects import binding_matches, get_forward_rng_contract
from ...modeling.gpt.components.registry import get_component_binding
from ...modeling.gpt.model import PagedDecodeGraph
from ..backends.computation import PreparedComputation
from ..contracts import DistributedExecution, ModelLimits
from .functional import TorchModelAdapter


def _parallel_execution(adapter, modules):
    """Admit actual weight/token/KV layouts together, once at adaptation.

    Native TP uses uniform matrix ranges; EP owns complete experts described by
    explicit module paths. Both expose replicated tokens and complete context.
    Normalize only declared ownership for agreement, never infer tensor shards.
    """
    if not modules:
        return None
    group = modules[0][1].parallel_group
    handle = modules[0][1].parallel_process_group
    if any(getattr(module, "parallel_token_layout", None) != "replicated" for _, module in modules):
        raise ValueError("Cached TP/EP inference requires replicated tokens (SP disabled, CP=1)")
    declarations = adapter.parameter_sharding
    ranks = {contract.rank for contract, _ in declarations.values()}
    ranks.update(module.parallel_expert_rank for _, module in modules if hasattr(module, "parallel_expert_rank"))
    if len(ranks) != 1:
        raise ValueError("Distributed inference requires one declared group-local parameter rank")
    rank = ranks.pop()
    signatures, expert_prefixes = [], []
    nodes = dict(adapter._guards.nodes)
    for path, module in modules:
        if module.parallel_group != group or module.parallel_process_group is not handle:
            raise ValueError("Native TP/EP inference requires one shared group and native handle")
        if getattr(module, "parallel_adapter", "native") != "native":
            raise ValueError("TP/EP inference supports native current-stream communication only")
        adapter._guards.add_attributes(module, ("parallel_token_layout",))
        cache_geometry = None
        experts = None
        if hasattr(module, "parallel_expert_rank"):
            count, paths = module.parallel_num_experts, module.parallel_expert_paths
            if (type(count) is not int or count < 1 or count % group.size
                    or type(module.parallel_expert_rank) is not int or module.parallel_expert_rank != rank
                    or not isinstance(paths, tuple)):
                raise ValueError("EP inference requires explicit uniform complete-expert ownership")
            local = count // group.size
            if tuple(index for index, _ in paths) != tuple(range(rank * local, (rank + 1) * local)):
                raise ValueError("EP expert identities must match the declared parameter rank")
            for ordinal, (_, child_path) in enumerate(paths):
                if not isinstance(child_path, str) or not child_path:
                    raise ValueError("EP expert paths must explicitly name child modules")
                prefix = (path + "." if path else "") + child_path
                if prefix not in nodes or not tuple(nodes[prefix].parameters()):
                    raise ValueError("EP ownership must identify existing parameterized expert modules")
                if any(prefix == other or prefix.startswith(other + ".") or other.startswith(prefix + ".")
                       for other, _ in expert_prefixes):
                    raise ValueError("EP expert ownership paths cannot overlap")
                expert_prefixes.append((prefix, (path + "." if path else "") + f"expert[{ordinal}]"))
            experts = (count, local)
            adapter._guards.add_attributes(module, ("parallel_expert_rank", "parallel_num_experts", "parallel_expert_paths"))
        if hasattr(module, "parallel_cache_head_range"):
            start, stop = module.parallel_cache_head_range
            heads = module.parallel_cache_global_heads
            if type(heads) is not int or heads < 1 or type(start) is not int or type(stop) is not int:
                raise ValueError("TP cache head declarations require positive integer geometry")
            local = heads // group.size
            if heads % group.size or (start, stop) != (rank * local, (rank + 1) * local):
                raise ValueError("TP cache heads must match the declared parameter rank")
            spec = module.cache_spec("tp-layout")
            if spec.num_heads != local:
                raise ValueError("TP cache specification differs from the local head partition")
            cache_geometry = (heads, local, spec.head_dim, spec.schema)
            adapter._guards.add_attributes(module, ("parallel_cache_head_range", "parallel_cache_global_heads"))
        signatures.append((path, module.parallel_signature, cache_geometry, experts))

    def normalized(path):
        for prefix, local in expert_prefixes:
            if path == prefix or path.startswith(prefix + "."):
                return local + path[len(prefix):]
        return path
    shards = []
    for name, (contract, shard) in declarations.items():
        if contract.group != group or contract.rank != rank:
            raise ValueError("Inference parameter declarations must use the same TP binding")
        global_ranges = []
        for start, stop in shard.ranges:
            width = stop - start
            base = start - rank * width
            global_ranges.append((base, base + width * group.size))
        if shard.axis is not None:
            cursor = 0
            for start, stop in global_ranges:
                if start != cursor or stop <= start:
                    raise ValueError("Native TP inference requires complete uniform parameter partitions")
                cursor = stop
            if cursor != shard.global_shape[shard.axis]:
                raise ValueError("Native TP inference parameter ranges do not cover the global axis")
        shards.append((name, shard.global_shape, shard.axis, tuple(global_ranges)))
    # Expert names use global IDs for weights and local ordinals for schema
    # agreement. The explicit ownership checks above certify their difference.
    components = tuple((normalized(path), type(module).__module__, type(module).__qualname__,
                        getattr(getattr(module, "_tierweave_component_info", None), "name", None))
                       for path, module in adapter._guards.nodes)
    signature = repr(("tokens=replicated;context=replicated;kv=component_declared", adapter.module.config,
                      components, tuple(signatures), tuple(shards)))
    schema = None
    if expert_prefixes:
        schema = (tuple((spec.key, spec.num_heads, spec.head_dim, spec.schema) for spec in adapter.cache_specs),
                  tuple((normalized(name), normalized(adapter.parameter_names[name]), tuple(value.shape),
                         str(adapter.parameter_dtypes[name])) for name, value in adapter.parameters.items()))
    return DistributedExecution(group, handle, rank, signature, schema=schema)


def gpt_adapter(model: Any, *, dtype: Any = None,
                parameter_names: Mapping[str, str] | None = None,
                parameter_dtypes: Mapping[str, Any] | None = None,
                output_dtype: Any = None, cache_dtype: Any = None, output_width: int | None = None,
                buffer_dtypes: Mapping[str, Any] | None = None,
                guard_attributes: Sequence[tuple[str, str]] = (),
                head_graph_shapes: Sequence[tuple[int, int]] = (),
                compute_graph_rows: Sequence[int] = (),
                decode_graph_batch_sizes: tuple[int, ...] | None = None,
                backend_options: Mapping[str, Mapping[str, Any]] | None = None) -> TorchModelAdapter:
    """Prepare GPT's explicit cache/precision declarations for inference.

    Modeling owns model computation and state requirements. This adapter maps
    them to serving limits, compute-weight names and optional cache backends;
    the engine consumes the resulting contract without knowing GPT's structure.
    ``backend_options`` supplies constructor options for selected cache backends,
    e.g. {"flashinfer": {"workspace_bytes": 64 << 20}}. Options are copied at
    adaptation; defaults and validation belong to the backend.
    ``head_graph_shapes`` optionally prepares the local baseline vocabulary
    projection for explicit (batch, query) shapes. Other calls execute its
    ordinary math. This does not capture Attention, KV state or the full model.
    ``compute_graph_rows`` prepares FlashInfer Linear/MoE math for explicit
    flattened token counts after actual weights load. Current routing, scales
    and bias stay invocation inputs; prepared weights are borrowed by storage.
    ``decode_graph_batch_sizes`` selects whole-model single-token decode for
    the declared local dense composition. None selects bounded batches when
    eligible; an empty tuple selects ordinary execution.
    """
    import torch

    if isinstance(head_graph_shapes, (str, bytes)):
        raise TypeError("head_graph_shapes must contain (batch, query) pairs")
    graph_shapes = tuple(head_graph_shapes)
    if any(not isinstance(shape, tuple) or len(shape) != 2
           or any(type(value) is not int or value < 1 for value in shape) for shape in graph_shapes):
        raise ValueError("head_graph_shapes must contain positive integer (batch, query) pairs")
    if len(set(graph_shapes)) != len(graph_shapes):
        raise ValueError("head_graph_shapes must be distinct")
    if isinstance(compute_graph_rows, (str, bytes)):
        raise TypeError("compute_graph_rows must contain positive integer token counts")
    graph_rows = tuple(compute_graph_rows)
    if any(type(rows) is not int or rows < 1 for rows in graph_rows) or len(set(graph_rows)) != len(graph_rows):
        raise ValueError("compute_graph_rows must contain distinct positive integer token counts")

    if backend_options is not None and not isinstance(backend_options, Mapping):
        raise TypeError("backend_options must map backend names to option mappings")
    options = {}
    for name, values in (backend_options or {}).items():
        if not isinstance(values, Mapping):
            raise TypeError("Backend options must be mappings of constructor arguments")
        options[name] = dict(values)
    if "decode_graph_batch_sizes" in options.get("flashinfer", {}):
        raise TypeError("decode_graph_batch_sizes is a model adapter option")
    if {"max_batch_size", "max_seq_len"}.intersection(options.get("flashinfer", {})):
        raise TypeError("FlashInfer batch and sequence limits are set by the engine and model")
    if decode_graph_batch_sizes is not None:
        from ..backends.flashinfer import _graph_batches

        _graph_batches(decode_graph_batch_sizes)
    specs = tuple(model.cache_specs())
    parameters = dict(model.named_parameters())
    canonical = {id(value): name for name, value in parameters.items()}
    default_dtype = next(iter(parameters.values())).dtype if dtype is None else dtype
    if default_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("GPT requires an explicit ordinary floating activation dtype")
    if parameter_dtypes is not None and not isinstance(parameter_dtypes, Mapping):
        raise TypeError("parameter_dtypes must map canonical parameter names to torch dtypes")
    selected_dtypes = {} if parameter_dtypes is None else dict(parameter_dtypes)
    # Physical quantization parameters are real tensor slots. Their declared
    # storage types override the ordinary floating default, including FP32 scales.
    for _, module in model.named_modules():
        storage = getattr(module, "parameter_storage_dtypes", ())
        for name, storage_dtype in storage:
            parameter = module._parameters.get(name)
            expected = getattr(torch, storage_dtype)
            if parameter is None or parameter.dtype != expected:
                raise ValueError(f"Quantized parameter {name!r} must retain its declared {storage_dtype} storage")
            key = canonical[id(parameter)]
            if key in selected_dtypes and selected_dtypes[key] != expected:
                raise ValueError("A parameter dtype override conflicts with its physical quantization schema")
            selected_dtypes[key] = expected
    head = getattr(getattr(model, "head", None), "projection", None)
    head_dtype = getattr(head, "component_output_dtype", str(default_dtype).removeprefix("torch."))
    if (output_dtype is not None and getattr(head, "_tierweave_component_info", None) is not None
            and output_dtype != getattr(torch, head_dtype)):
        raise ValueError("output_dtype differs from the selected GPT head contract")
    blocks = getattr(model, "blocks", ())
    local_blocks = tuple(blocks.values() if isinstance(blocks, (Mapping, torch.nn.ModuleDict)) else blocks)
    adapter = TorchModelAdapter(model,
        limits=ModelLimits(model.config.vocab_size, model.config.max_seq_len),
        cache_specs=specs, dtype=dtype, parameter_names=parameter_names,
        supports_score_full=bool(local_blocks) and all(
            getattr(getattr(block, "attention", None), "supports_uncached_forward", False) for block in local_blocks),
        parameter_dtypes=selected_dtypes,
        output_dtype=getattr(torch, head_dtype) if output_dtype is None else output_dtype,
        output_width=output_width,
        cache_dtype=default_dtype if cache_dtype is None else cache_dtype, buffer_dtypes=buffer_dtypes,
        guard_attributes=(("", "config"), *guard_attributes))
    dtype_name = str(default_dtype).removeprefix("torch.")
    aliases = {name: canonical[id(value)] for name, value in model.named_parameters(remove_duplicate=False)}
    projections, mixtures, parallel_modules = [], [], []
    projection_biases = {}
    for path, module in adapter._guards.nodes:
        declared = tuple(name for name in ("parameter_storage_dtypes", "component_input_dtype",
                                          "component_output_dtype", "component_weight_dtype")
                         if hasattr(module, name))
        adapter._guards.add_attributes(module, declared)
        projection = getattr(module, "projection_backend", None)
        if projection is not None:
            if projection not in ("flashinfer_fp8", "flashinfer_nvfp4"):
                raise ValueError("GPT projection backend declaration is unsupported by this adapter")
            adapter._guards.add_attributes(module, ("in_features", "out_features"))
            prefix = path + "." if path else ""
            quantized = getattr(module, "projection_quantized", False)
            fields = tuple(name for name in ("projection_quantized", "projection_input_dtype", "projection_output_dtype")
                           if hasattr(module, name))
            adapter._guards.add_attributes(module, fields)
            names = tuple(name for name, _ in module.parameter_storage_dtypes if name != "bias") if quantized else ("weight",)
            keys = tuple(adapter._aliases[prefix + name] for name in names)
            compute_dtype = (getattr(torch, module.projection_output_dtype) if quantized else
                             adapter.parameter_dtypes[aliases[prefix + "weight"]])
            input_dtype = getattr(module, "projection_input_dtype", str(compute_dtype).removeprefix("torch."))
            projections.append((id(module), keys, projection, module.in_features, module.out_features,
                                compute_dtype, input_dtype, quantized))
            projection_biases[id(module)] = (None if module.bias is None else adapter._aliases[prefix + "bias"])
        mixture = getattr(module, "moe_backend", None)
        if mixture is not None:
            if mixture not in ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe"):
                raise ValueError("GPT MoE backend declaration is unsupported by this adapter")
            adapter._guards.add_attributes(module, ("hidden_size", "intermediate_size", "num_experts", "top_k"))
            prefix = path + "." if path else ""
            quantized = getattr(module, "moe_quantized", False)
            if quantized:
                adapter._guards.add_attributes(module, ("moe_quantized", "moe_weight_names"))
                keys = tuple(adapter._aliases[prefix + name] for name in module.moe_weight_names)
            else:
                keys = tuple(adapter._aliases[f"{prefix}experts.{index}.{name}.weight"]
                             for index in range(module.num_experts) for name in ("gate", "up", "down"))
            compute_dtype = adapter.parameter_dtypes[aliases[prefix + "router.weight"]]
            if quantized and compute_dtype != torch.bfloat16:
                raise ValueError("Prequantized MoE requires its declared BF16 router weights")
            mixtures.append((id(module), keys, mixture, module.hidden_size, module.intermediate_size,
                             module.num_experts, module.top_k, compute_dtype, quantized))
        parallel = any(hasattr(module, field) for field in
                       ("parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter"))
        if parallel:
            if (not isinstance(getattr(module, "parallel_group", None), GroupSpec)
                    or not hasattr(module, "parallel_process_group")
                    or not isinstance(getattr(module, "parallel_signature", None), str)
                    or not module.parallel_signature):
                raise ValueError("Distributed components need explicit group, process-group and signature declarations")
            parallel_modules.append((path, module))
        if getattr(module, "_tierweave_contracts_unknown", False):
            raise ValueError("GPT inference requires explicit contracts for customized components")
        info = getattr(module, "_tierweave_component_info", None)
        bound = get_component_binding(module)
        if info is None:
            if parallel:
                raise ValueError("Distributed components need registered communication contracts for cached inference")
            continue  # Unregistered local computations retain their author's contract.
        if (info.kind, info.name) == ("norm", "liger_rms_norm"):
            adapter._guards.add_attributes(module, ("variance_epsilon", "offset", "casting_mode"))
            if hasattr(module, "row_mode"):
                adapter._guards.add_attributes(module, ("row_mode",))
        local_types = {adapter.parameter_dtypes[aliases[(path + "." if path else "") + name]]
                       for name, _ in module.named_parameters()}
        weight_dtype = getattr(module, "component_weight_dtype", None)
        if weight_dtype is None:
            if len(local_types) > 1:
                raise ValueError(f"Component {info.name!r} must declare its mixed parameter precision")
            weight_dtype = str(next(iter(local_types), default_dtype)).removeprefix("torch.")
        inputs = {"activation": "int64" if info.kind == "embedding" else
                  getattr(module, "component_input_dtype", dtype_name), "weight": weight_dtype}
        outputs = {"activation": getattr(module, "component_output_dtype", dtype_name)}
        for phase in ("prefill", "decode"):
            if bound is None:
                choices = info.find_contracts(mode=phase, inputs=inputs, outputs=outputs)
            else:
                contract = bound.contract
                choices = (contract,) if (phase in contract.modes
                    and all(contract.forward.inputs.get(port) == value for port, value in inputs.items())
                    and all(contract.forward.outputs.get(port) == value for port, value in outputs.items())) else ()
            if not choices or any(contract.autocast != "disabled"
                    or (parallel and not contract.communication) or any(
                    call.group not in ("tp", "ep") or call.adapter != "native" or not hasattr(module, "parallel_group")
                    for call in contract.communication) for contract in choices):
                raise ValueError(f"Component {info.name!r} selected contract does not support cached {phase} with {dtype_name}")

    adapter.parallel = _parallel_execution(adapter, parallel_modules)

    if graph_rows:
        if not projections and not mixtures:
            raise ValueError("compute_graph_rows requires selected FlashInfer computation")
        if adapter.parallel is not None or hasattr(model, "pipeline_layout"):
            raise ValueError("Prepared computation graphs currently require local inference")

    compiled = adapter._injection.has_compiled_call(tuple(module for _, module in adapter._guards.nodes))
    if graph_rows or graph_shapes or decode_graph_batch_sizes:
        if compiled:
            raise ValueError("Native graph preparation requires uncompiled inference modules")
        for _, module in adapter._guards.nodes:
            adapter._guards.add_attributes(module, ("_compiled_call_impl",))

    head_graph = None
    if graph_shapes:
        if adapter.parallel is not None or hasattr(model, "pipeline_layout"):
            raise ValueError("Head graph preparation currently requires local inference")
        info = getattr(head, "_tierweave_component_info", None)
        if info is None or (info.kind, info.name) != ("head", "linear") or head.bias is not None:
            raise ValueError("Head graphs require the local baseline linear head")
        head_weight_dtype = adapter.parameter_dtypes[canonical[id(head.weight)]]
        ports = {"activation": dtype_name, "weight": str(head_weight_dtype).removeprefix("torch.")}
        bound = get_component_binding(head)
        for mode in ("prefill", "decode"):
            choices = info.find_contracts(mode=mode, inputs=ports,
                outputs={"activation": dtype_name}, native_graph_backend="cuda_graph")
            if bound is not None:
                choices = tuple(contract for contract in choices if contract == bound.contract)
            if not choices or any(contract.communication for contract in choices):
                raise ValueError("Selected head contract does not declare local CUDA Graph computation")
        if any(query > adapter.limits.max_seq_len for _, query in graph_shapes):
            raise ValueError("Head graph query length exceeds the model limit")
        adapter._guards.add_attributes(head, ("in_features", "out_features"))
        head_graph = (id(head), graph_shapes, head.in_features, head.out_features, head_weight_dtype)

    requests, automatic = {}, {}
    known = {spec.key: spec for spec in specs}
    for block in local_blocks:
        attention = getattr(block, "attention", None)
        request = getattr(attention, "cache_backend", None)
        if request is None:
            continue
        if request not in ("auto", "flashinfer"):
            raise ValueError("GPT cache backend declaration is unsupported by this adapter")
        query_dtype = getattr(torch, getattr(attention, "component_output_dtype", dtype_name))
        if request == "flashinfer" and query_dtype != adapter.cache_dtype:
            raise ValueError("FlashInfer paged attention currently requires matching query and KV storage dtypes")
        for spec in block.cache_specs():
            if known.get(spec.key) != spec:
                raise ValueError("Block cache backend specification differs from the model declaration")
            if request == "auto":
                automatic[spec.key] = query_dtype
            else:
                requests[spec.key] = request

    if set(options) - (set(requests.values()) | ({"flashinfer"} if automatic else set())):
        raise ValueError("Backend options must target a backend selected by the model")
    # The model owns this entire recipe. The original forward proof guards
    # against pre-adaptation replacements of any nested forward or child.
    # Dropout in the known recipe is disabled by eval, even when p is nonzero.
    decode_recipe = getattr(model, "paged_decode_graph", None)
    nodes = dict(adapter._guards.nodes)
    decode_eligible = (
        not compiled and not (graph_rows or graph_shapes) and adapter.parallel is None
        and isinstance(decode_recipe, PagedDecodeGraph)
        and model.cache_specs_static and all(block.cache_specs_static for block in local_blocks)
        and (set(requests) | set(automatic)) == known.keys()
        and adapter.output_width == model.config.vocab_size
        and default_dtype == adapter.cache_dtype == adapter.output_dtype
        and all(value == default_dtype for value in adapter.parameter_dtypes.values())
        and not adapter._original_buffers and not adapter._packs and adapter._injection.slots is not None
        and not adapter._guards.has_hooks
        and get_forward_rng_contract(model) is decode_recipe.forward
        and all(binding_matches(getattr(nodes[path], name, None), implementation, nodes[path])
                for path, name, implementation in decode_recipe.cache_checks)
        and all(module.max_norm is None for _, module in adapter._guards.nodes if type(module) is torch.nn.Embedding)
    )
    if decode_graph_batch_sizes and not decode_eligible:
        raise ValueError("Model decode graphs require the unmodified local dense GPT with paged attention "
                         "and no hooks, compiled calls or component graphs")
    if decode_eligible and decode_graph_batch_sizes != ():
        adapter.bind_weight_residency = adapter._bind_weight_residency
    batch_limit = None
    if requests or automatic:
        adapter.memory_depends_on_batch_size = True
        for _, module in adapter._guards.nodes:
            adapter._guards.add_attributes(module, ("_compiled_call_impl",))
        explicit_requests = dict(requests)
        def resolve_execution(operations, *, num_pages, page_size, max_batch_size):
            nonlocal batch_limit
            if not num_pages:
                if decode_graph_batch_sizes:
                    raise ValueError("Decode graphs require an engine with KV pages")
                return ()

            from ..backends.flashinfer import supports_auto, default_decode_graph_batches, describe_memory
            if decode_graph_batch_sizes and not adapter._all_resident:
                raise ValueError("Model decode graphs require resident weight storage")
            selected = dict(explicit_requests)
            # Automatic substitution currently covers local engines and DP
            # replicas. Model-parallel stages retain explicit implementation
            # selection; no rank may choose different collective participation.
            local = adapter.parallel is None and not hasattr(model, "pipeline_layout")
            eligible = {}
            def supported(key):
                spec = known[key]
                geometry = (spec.schema, spec.num_heads, spec.head_dim)
                if geometry not in eligible:
                    eligible[geometry] = supports_auto(spec, adapter.cache_dtype, operations,
                        num_pages=num_pages, page_size=page_size, max_batch_size=max_batch_size,
                        max_seq_len=adapter.limits.max_seq_len)
                return eligible[geometry]
            if local and not compiled:
                for key, query_dtype in automatic.items():
                    if query_dtype == adapter.cache_dtype and supported(key):
                        selected[key] = "flashinfer"
            selected_options = dict(options.get("flashinfer", {}))
            batches = ()
            if decode_eligible and adapter._all_resident and local and selected.keys() == known.keys():
                if decode_graph_batch_sizes is None:
                    if all(supported(key) for key in selected):
                        batches = default_decode_graph_batches(max_batch_size, num_pages)
                else:
                    batches = decode_graph_batch_sizes
            elif decode_graph_batch_sizes:
                raise ValueError("Model decode graphs require eligible FlashInfer attention for every layer")
            selected_options["decode_graph_batch_sizes"] = batches
            # Validate options even when auto declines, without imposing native
            # address limits on a cache that will execute through ordinary Torch.
            describe_memory(num_pages=num_pages if selected else 1, page_size=page_size if selected else 1,
                            max_batch_size=max_batch_size, max_seq_len=adapter.limits.max_seq_len, **selected_options)
            adapter._decode_batches = batches
            requests.clear()
            requests.update(selected)
            options["flashinfer"] = selected_options
            batch_limit = max_batch_size
            # Local selection is observable without exposing native objects.
            # Distributed explicit choices are already model declarations;
            # PP stages can have different state keys and local geometries.
            return (() if not local else (tuple(sorted(requests.items())),
                    selected_options["decode_graph_batch_sizes"] if requests else ()))

        adapter._resolve_execution = resolve_execution

        def prepare_backends(operations):
            from ..backends.flashinfer import FlashInferBackend

            if batch_limit is None:
                raise RuntimeError("Resolve inference execution before preparing cache backends")
            shared, result = {}, {}
            try:
                for key, backend in requests.items():
                    spec = known[key]
                    geometry = (spec.schema, spec.num_heads, spec.head_dim)
                    if geometry not in shared:
                        shared[geometry] = FlashInferBackend(spec, adapter.cache_dtype, operations,
                                                            **options.get(backend, {}))
                    result[key] = shared[geometry]
                return result
            except BaseException:
                for backend in shared.values():
                    backend.close()
                raise
        adapter._prepare_backends = prepare_backends
    if projections or mixtures or head_graph is not None:
        projection_requests = tuple(projections)
        moe_requests = tuple(mixtures)
        adapter._prepare_compute = lambda operations: PreparedComputation(
            projection_requests, moe_requests, operations, head_graph,
            graph_rows=graph_rows, bias_keys=projection_biases)
    if requests or automatic or projections or mixtures or head_graph is not None:
        # Match prepared-instance ownership rather than counting every call
        # site. Compatible attention layers and tied projections share storage.
        compute_instances = tuple(dict.fromkeys(tuple(request[1:]) for request in (*projections, *mixtures)))

        def describe_memory(*, num_pages, page_size, max_batch_size=None):
            result = {}
            if batch_limit is not None and max_batch_size not in (None, batch_limit):
                raise ValueError("Execution selection changed; rebuild the inference adapter")
            max_batch_size = batch_limit or max_batch_size
            if num_pages and automatic and batch_limit is None:
                result["cache.auto"] = None
            batches = adapter._decode_batches if batch_limit is not None else decode_graph_batch_sizes
            if batches:
                from ..backends.flashinfer import _graph_batches

                _graph_batches(batches, min(num_pages, max_batch_size or num_pages))
                # Static token and position inputs plus the captured logits.
                result["decode_graph.payload"] = sum(batches) * (
                    16 + adapter.output_width * adapter.output_dtype.itemsize)
                result["decode_graph.native_pool"] = None
            elif num_pages and batch_limit is None and batches is None and decode_eligible and adapter._all_resident:
                result["decode_graph.auto"] = None
            if graph_rows:
                payload = 0
                variants = set()
                for identifier, keys, implementation, inputs, outputs, compute_dtype, input_dtype, quantized in projections:
                    has_bias = projection_biases[identifier] is not None
                    identity = (keys, implementation, inputs, outputs, compute_dtype, input_dtype, quantized, has_bias)
                    if identity in variants:
                        continue
                    variants.add(identity)
                    dtype = getattr(torch, input_dtype)
                    width = inputs // 2 if dtype == torch.uint8 else inputs
                    output_storage = outputs if has_bias else outputs + (-outputs) % 128
                    for rows in graph_rows:
                        payload += rows * (width * dtype.itemsize + output_storage * compute_dtype.itemsize)
                        payload += outputs * compute_dtype.itemsize if has_bias else 0
                        if dtype == torch.float8_e4m3fn:
                            payload += 4
                        elif dtype == torch.uint8:
                            payload += rows * inputs // 16 + 4
                for request in dict.fromkeys(tuple(value[1:]) for value in mixtures):
                    _, _, hidden, _, _, top_k, compute_dtype, _ = request
                    payload += sum(rows * (2 * hidden * compute_dtype.itemsize + top_k * 12) for rows in graph_rows)
                result["compute_graphs.payload"] = payload
                result["compute_graphs.native_pool"] = None
            if head_graph is not None:
                _, shapes, inputs, outputs, graph_dtype = head_graph
                result["head_graph.payload"] = sum(
                    (batch * query * (inputs + outputs) + inputs * outputs) * graph_dtype.itemsize
                    for batch, query in shapes)
                result["head_graph.native_pool"] = None
            cache_geometries = tuple(dict.fromkeys((known[key].schema, known[key].num_heads, known[key].head_dim)
                                                  for key in requests))
            if num_pages and cache_geometries:
                from ..backends.flashinfer import describe_memory as describe_cache_memory

                for index in range(len(cache_geometries)):
                    declared = describe_cache_memory(num_pages=num_pages, page_size=page_size,
                        max_batch_size=max_batch_size, max_seq_len=adapter.limits.max_seq_len,
                        **options.get("flashinfer", {}))
                    result.update((f"host.cache.{index}.{name.removeprefix('host.')}" if name.startswith("host.")
                                   else f"cache.{index}.{name}", value) for name, value in declared.items())
            for index, request in enumerate(compute_instances):
                # Prequantized FP8 kernels borrow canonical payloads/scales.
                # Other recipes can prepare padded/swizzled derived storage;
                # its native size is not specified by this adapter contract.
                borrowed = request[-1] and request[1] in ("flashinfer_fp8", "flashinfer_fp8_moe")
                result[f"compute.{index}.derived_weights"] = 0 if borrowed else None
                result[f"compute.{index}.native_workspace"] = None
            return result

        adapter._describe_memory = describe_memory
    return adapter


__all__ = ("gpt_adapter",)
