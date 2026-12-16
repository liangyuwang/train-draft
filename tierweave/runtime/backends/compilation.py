"""Native Torch calculation compilation, artifacts and preparation completion.

Callers choose calculation regions and compilation policies, and own state,
replica identity, sample validation and prepared-call lifetimes. This backend
implements native options, device handling and guarded executable serialization.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping

from .placement import resolve_device


def prepare_compile_options(options: Mapping[str, Any], *, fixed_choices: bool = False) -> dict[str, Any]:
    """Copy native options, optionally selecting calculations without timing.

    Fixed choices apply only to this compilation region. They do not change
    Torch's global deterministic-algorithm setting or certify external kernels.
    Callers still own agreement on inputs, layouts and native execution settings.
    """
    if type(fixed_choices) is not bool:
        raise TypeError("fixed_choices must be a bool")
    if not isinstance(options, Mapping):
        raise TypeError("compile_options must be a mapping or None")
    settings = dict(options)
    unknown = settings.keys() - {"backend", "fullgraph", "dynamic", "options"}
    if unknown:
        raise ValueError(f"Unsupported compile_options: {sorted(unknown)}")
    settings.setdefault("fullgraph", True)
    if type(settings["fullgraph"]) is not bool:
        raise TypeError("compile fullgraph must be bool")
    if settings.get("dynamic") is not None and type(settings["dynamic"]) is not bool:
        raise TypeError("compile dynamic must be bool or None")
    backend = settings.get("backend", "inductor")
    if not isinstance(backend, str) and not callable(backend):
        raise TypeError("compile backend must be a name or callable")
    if backend == "cudagraphs":
        raise ValueError("Compiled calls do not own CUDA graph storage lifetimes")
    if settings.get("options") is not None:
        if not isinstance(settings["options"], Mapping):
            raise TypeError("compile backend options must be a mapping")
        settings["options"] = dict(settings["options"])
    if backend == "inductor":
        native = dict(settings.get("options") or {})
        required = {"triton.cudagraphs": False, "freezing": False, "fallback_random": True}
        for name, value in required.items():
            if name in native and native[name] is not value:
                raise ValueError(f"Compiled calls require {name}={value}")
            native[name] = value
        settings["options"] = native
    if fixed_choices:
        _fixed_compile_choices(settings)
    return settings


def _fixed_compile_choices(settings: dict[str, Any]) -> None:
    import math

    backend = settings.get("backend", "inductor")
    if backend not in ("inductor", "eager", "aot_eager"):
        raise ValueError("Fixed compile choices require inductor, eager or aot_eager")
    if not settings["fullgraph"] or settings.get("dynamic") is True:
        raise ValueError("Fixed compile choices require fullgraph=True and dynamic=False")
    settings.update(backend=backend, fullgraph=True, dynamic=False)
    native = dict(settings.get("options") or {})
    if backend != "inductor":
        if native:
            raise ValueError("Fixed eager compiler choices do not accept backend options")
        settings.pop("options", None)
        return

    from torch._inductor import config, list_options

    available = set(list_options())
    required = {
        "max_autotune": False, "max_autotune_pointwise": False, "max_autotune_gemm": False,
        "coordinate_descent_tuning": False, "benchmark_fusion": False, "shape_padding": False,
        "triton.autotune_pointwise": False, "triton.multi_kernel": 0,
        "cpp.enable_unsafe_math_opt_flag": False, "cpp.enable_floating_point_contract_flag": False,
        "cpp.threads": -1,
    }
    missing = required.keys() - available
    if missing:
        raise RuntimeError(f"Installed Inductor cannot fix compilation choices: {sorted(missing)}")
    contract = config.cpp.enable_floating_point_contract_flag
    if type(contract) not in (bool, str):
        raise RuntimeError("Installed Inductor exposes an unsupported floating-point contraction option")
    required["cpp.enable_floating_point_contract_flag"] = "off" if isinstance(contract, str) else False
    # Native capability names vary by installed Torch. Newer Inductor also has
    # a region-local deterministic switch; older supported versions expose the
    # individual timing choices above. Never toggle process-global Torch flags.
    optional = {
        "deterministic": True, "triton.enable_fp_fusion": False,
        "max_autotune_reduction": False, "incremental_autotune": False,
        "benchmark_combo_kernel": False, "combo_kernels_autotune": 0,
        "triton.autotune_cublasLt": False,
        "max_autotune_gemm_backends": "ATEN", "max_autotune_conv_backends": "ATEN",
        "force_same_precision": True, "emulate_precision_casts": False,
        "cpp.enable_tiling_heuristics": True, "cpp.enable_loop_tail_vec": True,
        "cpp.gemm_max_k_slices": 1,
        "split_reductions": True, "dynamic_scale_rblock": False,
        "triton.persistent_reductions": True, "triton.prefer_nd_tiling": False,
        "triton.tiling_prevents_pointwise_fusion": True,
        "triton.tiling_prevents_reduction_fusion": True,
        "triton.tile_reductions": False, "triton.native_matmul": False,
    }
    fusion = "benchmark_template_fusion" if "benchmark_template_fusion" in available else "benchmark_epilogue_fusion"
    optional[fusion] = False
    if fusion == "benchmark_template_fusion" and "benchmark_epilogue_fusion" in native:
        optional["benchmark_epilogue_fusion"] = False
    required.update((key, value) for key, value in optional.items() if key in available)
    for name, value in required.items():
        if name in native and (type(native[name]) is not type(value) or native[name] != value):
            raise ValueError(f"Fixed compile choices require {name}={value!r}")
        native[name] = value
    if native.keys() - available:
        raise ValueError(f"Unsupported Inductor options: {sorted(native.keys() - available)}")
    # Distributed callers compare these declarations at admission. Arbitrary
    # graph passes/callables or mutable option objects cannot establish agreement.
    if any(type(value) not in (str, bool, int, float, type(None)) or
           (type(value) is float and not math.isfinite(value)) for value in native.values()):
        raise TypeError("Fixed compile choices require finite scalar backend option values")
    settings["options"] = native


def compile_environment(device: Any, *, backend: str = "inductor",
                        options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Native calculation metadata for admission; no tensors or rank identities."""
    import os
    import platform
    import torch

    device = resolve_device(torch, device)
    record = {
        "torch": str(torch.__version__), "device": device.type,
        "cpu": (platform.machine(), torch.backends.cpu.get_cpu_capability()),
        "cpu_threads": torch.get_num_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    # Nullable native controls cannot always be overridden through Torch's
    # typed options API. Compare them, and the remaining fusion/layout controls,
    # at admission instead of silently inheriting rank-dependent code generation.
    if backend == "inductor":
        from torch._inductor import config, list_options

        layout = {}
        overrides = options or {}
        available = set(list_options())
        option_types = {}
        for path in overrides:
            value = config
            for name in path.split("."):
                value = getattr(value, name)
            # Some native versions validate overrides against ambient types.
            # Equal effective values must not hide rank-dependent admission.
            option_types[path] = type(value).__name__
        record["inductor_option_types"] = option_types
        for path in ("cpp.simdlen", "cpp.vec_isa_ok", "cpp.min_chunk_size", "cpp.dynamic_threads",
                     "cpp.gemm_cache_blocking", "cpp.gemm_thread_factors", "cpp.max_horizontal_fusion_size",
                     "max_fusion_size", "aggressive_fusion", "epilogue_fusion", "batch_fusion", "group_fusion",
                     "comprehensive_padding", "padding_alignment_bytes", "padding_stride_threshold",
                     "triton.max_tiles", "triton.coalesce_tiling_analysis",
                     "_pre_fusion_custom_pass", "pre_grad_custom_pass", "post_grad_custom_pre_pass",
                     "post_grad_custom_post_pass", "joint_custom_pre_pass", "joint_custom_post_pass"):
            if path not in available:
                continue
            if path in overrides:
                value = overrides[path]
            else:
                value = config
                for name in path.split("."):
                    value = getattr(value, name)
            if type(value) not in (str, bool, int, float, type(None)):
                raise ValueError(f"Compile environment cannot certify native configuration {path}")
            layout[path] = value
        record["inductor_layout"] = layout
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        record.update(cuda=torch.version.cuda,
            target=(properties.major, properties.minor, properties.multi_processor_count),
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            matmul={name: getattr(torch.backends.cuda.matmul, name) for name in (
                "allow_tf32", "allow_fp16_reduced_precision_reduction",
                "allow_bf16_reduced_precision_reduction", "allow_fp16_accumulation")
                if hasattr(torch.backends.cuda.matmul, name)})
    return record


def compile_callable(call: Any, options: Mapping[str, Any]) -> Any:
    """Prepare one isolated computation region; callers own admission/lifetimes."""
    import torch

    settings = prepare_compile_options(options)

    def calculate(*args: Any, **kwargs: Any) -> Any:
        return call(*args, **kwargs)

    # Dynamo caches per code object. Separate prepared regions must not exhaust
    # one another's specialization limit or change global compiler limits.
    calculate.__code__ = calculate.__code__.replace()
    return torch.compile(calculate, **settings)


def require_compile_artifact_support() -> None:
    """Require native guarded function artifacts and rank-independent devices.

    Compiler cache dumps are not executable function artifacts. Older Torch
    versions must fail admission rather than independently compile each reader.
    """
    import torch

    try:
        from torch.compiler import config
    except ImportError as error:
        raise RuntimeError("Shared compiled functions require native torch.compiler.config, "
                           "compile_on_one_rank and load_compiled_function support") from error
    if not callable(getattr(torch.compiler, "load_compiled_function", None)) or \
            not hasattr(config, "compile_on_one_rank"):
        raise RuntimeError("Shared compiled functions require native torch.compiler.config, "
                           "compile_on_one_rank and load_compiled_function support")


def compile_artifact(call: Any, args: tuple[Any, ...], options: Mapping[str, Any]) -> bytes:
    """Compile a pure tensor calculation once, without executing on live inputs.

    The callable may capture immutable calculation metadata, never invocation
    tensors or storage owners. Native fake conversion preserves tensor aliases,
    offsets and strides without copying or retaining real input storage. The
    caller chooses compilation policy; export does not select a fixed profile.
    All ranks, including the compiler, subsequently load these artifact bytes.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import torch

    require_compile_artifact_support()
    from torch.compiler import config
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._pytree import tree_leaves, tree_map

    if not isinstance(args, tuple):
        raise TypeError("Compiled artifact inputs must be a positional tuple")
    settings = prepare_compile_options(options)
    if not settings["fullgraph"]:
        raise ValueError("Compiled artifacts require fullgraph=True")
    devices = {value.device for value in tree_leaves(args)
               if isinstance(value, torch.Tensor) and value.device.type != "cpu"}
    if len(devices) > 1 or any(device.type != "cuda" for device in devices):
        raise ValueError("Compiled artifacts require CPU tensors or one CUDA device")
    device = next(iter(devices), None)
    mode = FakeTensorMode(allow_fallback_kernels=False)
    if mode.propagate_real_tensors:
        raise ValueError("Compiled artifact preparation requires fake_tensor_propagate_real_tensors=False")

    def fake(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return mode.from_tensor(value, static_shapes=True)
        if type(value) not in (str, bool, int, float, type(None), torch.dtype, torch.device):
            raise TypeError("Compiled artifact inputs require tensors and scalar container leaves")
        return value

    # This native mode emits runtime device operands and serializes guards
    # against the current accelerator, permitting different local rank ordinals.
    # It does not synchronize inputs or change process-global math policies.
    with torch.cuda.device(device) if device is not None else nullcontext(), \
            config.patch(compile_on_one_rank=True):
        examples = tree_map(fake, args)
        prepared = compile_callable(call, settings)
        aot_compile = getattr(prepared, "aot_compile", None)
        if not callable(aot_compile):
            raise RuntimeError("Shared compiled functions require torch.compile(...).aot_compile")
        compiled = aot_compile((examples, {}))
        save = getattr(compiled, "save_compiled_function", None)
        if not callable(save):
            raise RuntimeError("Shared compiled functions require native save_compiled_function support")
        with TemporaryDirectory(prefix="tierweave-compiled-") as directory:
            path = Path(directory) / "function.pt"
            save(str(path))
            return path.read_bytes()


def load_compile_artifact(artifact: bytes) -> Any:
    """Load a trusted native artifact; guard failures raise without recompiling."""
    from io import BytesIO
    import torch

    require_compile_artifact_support()
    if not isinstance(artifact, bytes) or not artifact:
        raise TypeError("Compiled artifact must be nonempty bytes")
    # Return the native guarded callable directly. Never disable its guards or
    # wrap it in torch.compile, which would admit local retracing on a mismatch.
    return torch.compiler.load_compiled_function(BytesIO(artifact))


def run_compile_validation(call: Any, args: tuple[Any, ...] = (), *, device: Any,
                           kwargs: Mapping[str, Any] | None = None) -> Any:
    """Run preparation on its target device and complete scratch access on exit.

    Callers may include artifact loading in the call. This synchronization is a
    preparation boundary, never a replacement for runtime task completion.
    """
    import torch
    from .device import IncompleteNativeCompletion

    target = resolve_device(torch, device)
    if target.type == "cpu":
        return call(*args, **(kwargs or {}))
    if target.type != "cuda":
        raise ValueError("Compiled artifact validation requires a CPU or CUDA device")
    with torch.cuda.device(target):
        stream = torch.cuda.current_stream(target)
        try:
            return call(*args, **(kwargs or {}))
        finally:
            try:
                stream.synchronize()
            except BaseException as error:
                raise IncompleteNativeCompletion("Preparation stream completion was not confirmed") from error


__all__ = ("compile_callable", "prepare_compile_options", "compile_environment",
           "require_compile_artifact_support", "compile_artifact", "load_compile_artifact",
           "run_compile_validation")
