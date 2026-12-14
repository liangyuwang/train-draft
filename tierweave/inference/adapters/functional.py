"""Prepared Torch computation binding, independent of a particular model family."""
from __future__ import annotations

from contextlib import nullcontext
from functools import cached_property
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ...core.model_state import KVCacheSpec
from ...core.weights import WEIGHT_STORAGE_DTYPES
from ...core.parameter_execution import ParameterCheckPlan, bind_parameter_checks
from ...core.parameter_layout import bind_parameter_views
from ...core.parameter_sharding import collect_parameter_sharding
from ...runtime.backends.module import ParameterInjection
from ...runtime.parameter_layout import packed_view
from ..contracts import ModelLimits, DistributedExecution
from .guards import PreparedModelGuards


def _cached_kwargs(positions: Any, cache: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return {"positions": positions, "cache": cache}


class TorchModelAdapter:
    """Adapt an eval Torch module using explicit limits, state and call mapping.

    No ``model.config`` or ``model.cache_specs`` method is required. ``call_kwargs``
    translates explicit positions/cache to the module's keyword arguments.
    Set ``supports_score_full`` if the same mapping accepts positions=None,
    cache=None for a complete, independent forward starting at position zero.
    Registered buffers are frozen computation inputs, copied once at prepare;
    mutation during forward is rejected. Models must not mutate parameters or
    unguarded computation settings. Diagnostic counters are not computation
    settings. ``guard_attributes`` names additional (module path, attribute)
    pairs whose immutable configuration values must remain fixed. One prepared
    adapter belongs to one engine. ``prepare_compute`` may create an owned
    resource exposing bind(lease), nbytes and close; it is bound only during
    forward and retired after runtime completion, independently of KV backends.
    ``describe_memory`` supplies allocation-free extra memory requirements for
    those resources at a declared cache capacity. Values are byte counts or
    ``None`` for unknown allocations; frozen buffers are counted by this adapter.

    ``parameter_dtypes`` overrides individual canonical parameter names. The
    optional ``dtype`` only supplies the default for ordinary floating weights;
    otherwise each physical parameter keeps its own dtype. ``output_dtype`` and
    ``cache_dtype`` are independent; a unique ordinary parameter dtype can supply
    their defaults. Floating scales require explicit overrides when using a
    dense default. Buffers preserve their source dtype unless ``buffer_dtypes``
    explicitly names a canonical buffer. Tied aliases share one declaration.
    ``output_width`` defaults to the vocabulary size; a pipeline stage declares
    its hidden boundary width while retaining the full model's limits.

    Prepared descriptions retain module references, names, layouts and guards.
    They never retain invocation tensors or leases. Kernel backends and copied
    buffers are bounded by the fixed model and counted in ``nbytes``; close clears
    them only after the engine has observed completion.
    """

    def __init__(self, module: Any, *, limits: ModelLimits, cache_specs: Sequence[KVCacheSpec],
                 dtype: Any = None, parameter_names: Mapping[str, str] | None = None,
                 parameter_dtypes: Mapping[str, Any] | None = None,
                 output_dtype: Any = None, cache_dtype: Any = None, output_width: int | None = None,
                 buffer_dtypes: Mapping[str, Any] | None = None,
                 call_kwargs: Callable[[Any, Mapping[str, Any] | None], Mapping[str, Any]] = _cached_kwargs,
                 supports_score_full: bool = False,
                 prepare_backends: Callable[[Any], Mapping[str, Any]] | None = None,
                 prepare_compute: Callable[[Any], Any] | None = None,
                 describe_memory: Callable[..., Mapping[str, int | None]] | None = None,
                 parallel: DistributedExecution | None = None,
                 guard_attributes: Sequence[tuple[str, str]] = ()) -> None:
        import torch

        if not isinstance(limits, ModelLimits):
            raise TypeError("limits must be explicit ModelLimits")
        if type(supports_score_full) is not bool:
            raise TypeError("supports_score_full must be a boolean")
        self.supports_score_full = supports_score_full
        if parallel is not None and not isinstance(parallel, DistributedExecution):
            raise TypeError("parallel must be a prepared DistributedExecution")
        output_width = limits.vocab_size if output_width is None else output_width
        if type(output_width) is not int or output_width < 1:
            raise ValueError("output_width must be a positive integer")
        self.output_width = output_width
        self.parallel = parallel
        specs = tuple(cache_specs)
        if (not specs and not supports_score_full) or any(not isinstance(spec, KVCacheSpec) for spec in specs):
            raise TypeError("cache_specs must explicitly declare KVCacheSpec values")
        if len({spec.key for spec in specs}) != len(specs):
            raise ValueError("Cache state identities must be unique")
        if (not callable(call_kwargs) or prepare_backends is not None and not callable(prepare_backends)
                or prepare_compute is not None and not callable(prepare_compute)
                or describe_memory is not None and not callable(describe_memory)):
            raise TypeError("Call mapping and backend preparation must be callable")
        self.module, self.limits, self.cache_specs = module, limits, specs
        nodes = tuple(module.named_modules())
        modules = tuple(child for _, child in nodes)
        if any(child.training for child in modules):
            raise ValueError("Inference requires an eval model; call model.eval() before adapting it")
        parameters = dict(module.named_parameters())
        if not parameters:
            raise ValueError("Inference requires model parameters")
        dense_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        if dtype is not None and dtype not in dense_dtypes:
            raise ValueError("Default dense parameter dtype must be float16, bfloat16 or float32")
        if parameter_dtypes is not None and not isinstance(parameter_dtypes, Mapping):
            raise TypeError("parameter_dtypes must map canonical parameter names to torch dtypes")
        requested_dtypes = {} if parameter_dtypes is None else dict(parameter_dtypes)
        if requested_dtypes.keys() - parameters.keys():
            raise ValueError("parameter_dtypes must name canonical model parameters")
        resolved_dtypes = {
            name: requested_dtypes.get(name, dtype if dtype is not None and value.dtype in dense_dtypes else value.dtype)
            for name, value in parameters.items()
        }
        if any(not isinstance(value, torch.dtype) or str(value).removeprefix("torch.") not in WEIGHT_STORAGE_DTYPES
               for value in resolved_dtypes.values()):
            raise ValueError("Unsupported parameter storage dtype")
        self.parameter_dtypes = MappingProxyType(resolved_dtypes)
        ordinary = {value for value in resolved_dtypes.values() if value in dense_dtypes}
        inferred = next(iter(ordinary)) if len(ordinary) == 1 else None
        self.output_dtype = inferred if output_dtype is None else output_dtype
        self.cache_dtype = inferred if cache_dtype is None else cache_dtype
        if self.output_dtype not in dense_dtypes or self.cache_dtype not in dense_dtypes:
            raise ValueError("output_dtype and cache_dtype require explicit float16, bfloat16 or float32 "
                             "when parameter dtypes are mixed or contain no ordinary floating dtype")
        names = dict(parameter_names) if parameter_names is not None else {name: name for name in parameters}
        if (set(names) != set(parameters) or any(type(name) is not str or not name or name.strip() != name
                                               for name in names.values())
                or len(set(names.values())) != len(names)):
            raise ValueError("parameter_names must map every unique parameter to a distinct nonempty weight key")
        self.parameters = MappingProxyType(parameters)
        self.parameter_names = MappingProxyType(names)
        self.parameter_keys = tuple(names.values())
        canonical = {id(value): name for name, value in parameters.items()}
        self._aliases = {name: names[canonical[id(value)]]
                         for name, value in module.named_parameters(remove_duplicate=False)}
        self._original_buffers = dict(module.named_buffers(remove_duplicate=False))
        buffers = dict(module.named_buffers())
        if buffer_dtypes is not None and not isinstance(buffer_dtypes, Mapping):
            raise TypeError("buffer_dtypes must map canonical buffer names to torch dtypes")
        requested_buffers = {} if buffer_dtypes is None else dict(buffer_dtypes)
        if requested_buffers.keys() - buffers.keys():
            raise ValueError("buffer_dtypes must name canonical model buffers")
        resolved_buffers = {name: requested_buffers.get(name, value.dtype) for name, value in buffers.items()}
        if any(not isinstance(value, torch.dtype) for value in resolved_buffers.values()):
            raise ValueError("Buffer dtypes must be torch dtype values")
        self.buffer_dtypes = MappingProxyType(resolved_buffers)
        self._buffer_dtypes = {id(value): resolved_buffers[name] for name, value in buffers.items()}
        self._injection = ParameterInjection(module, self._aliases, modules=modules,
                                             buffer_names=tuple(self._original_buffers))
        self._call_kwargs = call_kwargs
        self._prepare_backends = prepare_backends
        self._prepare_compute = prepare_compute
        self._describe_memory = describe_memory
        self._resolve_execution = None
        self._resolved_execution = None
        self._all_resident = True
        self._compute = None
        self._decode = None
        self._decode_batches = ()
        self.wait_decode = None
        self._buffers: dict[str, Any] = {}
        self._buffer_versions: tuple[Any, ...] = ()
        self.cache_backends: Mapping[str, Any] = MappingProxyType({})
        self._device = None
        self._closed = False
        self._guards = PreparedModelGuards(module, nodes, guard_attributes=guard_attributes)
        self._packs, checks, occupied = [], {}, set()
        for path, child, _, contract, _, _ in self._guards.layouts:
            if contract is None:
                continue
            prefix = path + "." if path else ""
            checks[id(child)] = ParameterCheckPlan(tuple(prefix + item.key for item in contract.direct),
                tuple((pack.name, tuple(prefix + key for key in pack.keys)) for pack in contract.packs))
            for pack in contract.packs:
                binding = {key: self._aliases[prefix + key] for key in pack.keys}
                if occupied.intersection(binding.values()):
                    raise ValueError("Physical packs cannot overlap or duplicate tied parameter regions")
                occupied.update(binding.values())
                self._packs.append((id(child), pack.name, pack.bind(binding, name=prefix + pack.name)))
        self._parameter_checks = MappingProxyType(checks)

    @cached_property
    def parameter_sharding(self):
        """Declared global coordinates by canonical model name, including tied aliases."""
        declarations = collect_parameter_sharding(self.module)
        canonical = {slot: name for name, slot in self.parameter_names.items()}
        return MappingProxyType({canonical[self._aliases[path]]: value for path, value in declarations.items()})

    def _bind_weight_residency(self, *, all_resident: bool) -> None:
        """Bind the supplied store's stable-storage capability before selection."""
        if type(all_resident) is not bool:
            raise TypeError("all_resident must be a bool")
        if self._resolved_execution is not None and all_resident != self._all_resident:
            raise ValueError("Weight residency changed after execution selection; rebuild the inference adapter")
        self._all_resident = all_resident

    def resolve_execution(self, device_operations: Any, *, num_pages: int, page_size: int,
                          max_batch_size: int) -> tuple:
        """Resolve optional implementations once, before resource accounting.

        Selection may inspect backend availability, but must not allocate native
        resources. Memory inspection itself remains free of environment probes.
        The returned immutable description participates in setup agreement.
        """
        self.check()
        if (type(num_pages) is not int or num_pages < 0
                or any(type(value) is not int or value < 1 for value in (page_size, max_batch_size))):
            raise ValueError("Execution selection requires valid cache and batch capacity")
        if not num_pages and not self.supports_score_full:
            raise ValueError("A zero-page engine requires an adapter that supports score_full")
        capacity = (device_operations.device, num_pages, page_size, max_batch_size, self._all_resident)
        if self._resolved_execution is not None:
            previous, description = self._resolved_execution
            if previous != capacity:
                raise ValueError("Execution selection changed; rebuild the inference adapter")
            return description
        if self._device is not None:
            raise RuntimeError("Resolve execution before preparing the adapter")
        description = (() if self._resolve_execution is None else self._resolve_execution(
            device_operations, num_pages=num_pages, page_size=page_size, max_batch_size=max_batch_size))
        self._resolved_execution = (capacity, description)
        return description

    def memory_requirements(self, *, num_pages: int, page_size: int,
                            max_batch_size: int | None = None) -> Mapping[str, int | None]:
        """Describe owned storage before preparation, without allocating tensors.

        Unknown backend storage stays explicit, including lazy allocations that
        have not yet appeared in ``nbytes``. This setup/inspection method never
        runs from a cached forward or introduces device synchronization.
        Names beginning with ``host.`` declare persistent CPU storage; all other
        entries belong to the execution device. Unknown host costs remain None.
        """
        if type(num_pages) is not int or num_pages < 0 or type(page_size) is not int or page_size < 1:
            raise ValueError("Memory requirements need a valid cache capacity")
        if max_batch_size is not None and (type(max_batch_size) is not int or max_batch_size < 1):
            raise ValueError("max_batch_size must be a positive integer")
        self.check()
        buffers = {id(value): value for value in self._original_buffers.values()}
        requirements = {"frozen_buffers": sum(value.numel() * self._buffer_dtypes[identifier].itemsize
                                               for identifier, value in buffers.items())}
        if self._describe_memory is None:
            extra = {}
            if num_pages and self._prepare_backends is not None:
                extra["cache_backends"] = None
            if self._prepare_compute is not None:
                extra["compute_backends"] = None
        else:
            bounds = {"num_pages": num_pages, "page_size": page_size}
            if max_batch_size is not None:
                bounds["max_batch_size"] = max_batch_size
            extra = self._describe_memory(**bounds)
            if not isinstance(extra, Mapping):
                raise TypeError("Memory requirements must be a mapping of names to byte counts or None")
        for name, value in extra.items():
            if not isinstance(name, str) or not name or name.strip() != name or name in requirements:
                raise ValueError("Memory requirements need distinct nonempty names, excluding frozen_buffers")
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Memory requirement bytes must be nonnegative integers or None")
            requirements[name] = value
        return MappingProxyType(requirements)

    @property
    def nbytes(self) -> int:
        buffers = {id(value): value for value in self._buffers.values()}
        backends = {id(value): value for value in self.cache_backends.values() if value is not None}
        return (sum(value.numel() * value.element_size() for value in buffers.values())
                + sum(value.nbytes for value in backends.values())
                + (0 if self._compute is None else self._compute.nbytes)
                + (0 if self._decode is None else self._decode.nbytes))

    def prepare(self, device_operations: Any) -> None:
        import torch

        if self._closed or self._device is not None:
            raise RuntimeError("An adapter can be prepared for only one engine; create another adapter")
        if self._resolved_execution is not None and self._resolved_execution[0][0] != device_operations.device:
            raise ValueError("Prepared device differs from execution selection; rebuild the inference adapter")
        self.check()
        self._device = device_operations.device
        by_identity = {}
        try:
            # Frozen computation buffers need version counters even if the
            # caller constructs its engine under an outer inference_mode scope.
            with torch.inference_mode(False), torch.no_grad():
                for name, value in self._original_buffers.items():
                    if id(value) not in by_identity:
                        by_identity[id(value)] = value.detach().to(
                            self._device, dtype=self._buffer_dtypes[id(value)], copy=True)
                    self._buffers[name] = by_identity[id(value)]
            self._buffer_versions = tuple((value, value._version) for value in by_identity.values())
            with_cache = self._resolved_execution is None or self._resolved_execution[0][1] > 0
            backends = dict(self._prepare_backends(device_operations)) if with_cache and self._prepare_backends else {}
            self.cache_backends = MappingProxyType(backends)
            if not set(backends).issubset(spec.key for spec in self.cache_specs):
                raise ValueError("Backend state identities must belong to the adapter's declared cache")
            if self._prepare_compute is not None:
                self._compute = self._prepare_compute(device_operations)
        except BaseException:
            self.close()
            raise

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("Inference adapter is closed")
        pipeline = None if self.parallel is None else self.parallel.pipeline
        width = (pipeline.hidden_size if pipeline is not None
                 and pipeline.stage < pipeline.layout.physical_stages - 1 else self.limits.vocab_size)
        if self.output_width != width:
            raise ValueError("Adapter output width differs from its declared execution boundary")
        self._guards.check(dynamic_topology=self._injection.slots is None)
        self._injection.check_schema()

    def prepare_weights(self, lease: Any) -> None:
        """Prepare optional computation resources against loaded real weights.

        Called at engine setup with a live lease. The engine confirms native
        completion before releasing it; ordinary forward never prepares graphs.
        """
        if self._closed or self._device is None:
            raise RuntimeError("Prepare the inference adapter before its weights")
        prepare = None if self._compute is None else getattr(self._compute, "prepare_weights", None)
        if prepare is not None:
            from ...runtime.backends.compilation import run_compile_validation

            run_compile_validation(prepare, (lease,), device=self._device)

    def prepare_decode(self, lease: Any, cache: Any) -> None:
        """Capture admitted calls with real weights after the empty KV pool is ready."""
        if not self._decode_batches:
            return
        if self._closed or self._device is None or lease.released or self._decode is not None:
            raise RuntimeError("Decode preparation requires a fresh adapter and live weight lease")
        from ..backends.decode import PreparedDecode

        self._decode = PreparedDecode()
        self._decode.prepare(self._decode_batches, lease, injection=self._injection,
                             aliases=self._aliases, cache=cache, backends=self.cache_backends,
                             device=self._device)
        self._guards.enable_decode_guard()
        self.wait_decode = self._decode.wait

    @property
    def prepared_decode_batches(self) -> tuple[int, ...]:
        """Batch sizes available for whole-model replay after successful preparation."""
        return self._decode_batches if self.wait_decode is not None else ()

    def forward(self, tokens: Any, lease: Any, *, positions: Any, cache: Mapping[str, Any] | None) -> Any:
        import torch

        if self._closed or self._device is None:
            raise RuntimeError("Prepare the inference adapter before execution")
        if lease.released:
            raise RuntimeError("Inference requires a live weight lease")
        if cache is not None and self._decode is not None:
            result = self._decode.run(tokens, positions, cache, lease)
            if result is not None:
                return result
        parameters = {name: lease.tensors[key] for name, key in self._aliases.items()}
        views = {(identifier, name): value for identifier, name, layout in self._packs
                 if (value := packed_view(lease.tensors, layout, strict=False)) is not None}
        compute = nullcontext() if self._compute is None else self._compute.bind(lease)
        with torch.inference_mode(), compute, bind_parameter_views(views), \
                bind_parameter_checks(self._parameter_checks, parameters, views):
            result = self._injection(parameters, tokens, buffers=self._buffers,
                                     kwargs=self._call_kwargs(positions, cache))
        if any(value._version != version for value, version in self._buffer_versions):
            raise RuntimeError("Inference model mutated a frozen computation buffer")
        if (not isinstance(result, torch.Tensor) or result.shape != (*tokens.shape[:2], self.output_width)
                or result.dtype != self.output_dtype or result.device != self._device):
            raise ValueError("Adapted model logits or pipeline hidden states must match batch/query, "
                             "declared width, dtype and device")
        return result

    def close(self) -> None:
        if self._closed:
            return
        if self._decode is not None:
            self._decode.close()
            self._decode = self.wait_decode = None
        self._guards.release_decode_guard()
        for backend in {id(value): value for value in self.cache_backends.values() if value is not None}.values():
            backend.close()
        if self._compute is not None:
            self._compute.close()
            self._compute = None
        self.cache_backends = MappingProxyType({})
        self._buffers.clear()
        self._buffer_versions = ()
        self._prepare_backends = None
        self._prepare_compute = None
        self._describe_memory = None
        self._resolve_execution = None
        self._closed = True


__all__ = ("TorchModelAdapter",)
