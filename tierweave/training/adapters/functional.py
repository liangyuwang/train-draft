"""A functional block adapter with explicit recompute or retain policy.

The generic task runtime accepts arbitrary actions. This adapter deliberately
accepts a single Tensor input/output and pure modules without registered
buffers. Recompute keeps boundary activations and RNG state; retain keeps the
forward autograd graph and its weight lease until backward has completed. The
training compiler manages weight storage and lifetimes for either policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from types import MappingProxyType
from typing import Any, Mapping

from ...core.weights import WeightView
from ...core.module_effects import ForwardCallGuard
from ...core.parameter_layout import ParameterPack, bind_parameter_views
from ...core.parameter_execution import ParameterCheckPlan, bind_parameter_checks
from ...core.parameter_sharding import collect_parameter_sharding
from ...core.communication import GroupSpec
from ...core.step_context import StepContext, bind_step_context, current_step_context
from ...runtime.parameter_layout import packed_view, split_packed
from ...runtime.weights import lease_owns_storage
from ...runtime.backends.rng import TorchRNGOperations, prepare_rng
from .contracts import GradientSink
from ..policy.contracts import AdapterPrecisionProfile
from .component import ComponentBindings
from .layouts import LayoutGuard, module_layout_state, same_layout_snapshot
from .schema import ModuleSchema
from ...runtime.backends.module import ParameterInjection


@dataclass
class ForwardRecord:
    input: Any
    output: Any
    version: int
    cpu_rng: Any
    cuda_rng: Any
    training: tuple[bool, ...]
    consumed: bool = False
    activation_policy: str = "recompute"
    graph_output: Any = None
    parameters: dict[str, Any] | None = None
    weight_lease: WeightView | None = None
    input_version: int | None = None
    parameter_layouts: tuple[ParameterPack, ...] = ()
    step_context: StepContext | None = None
    recompute_calls: ForwardCallGuard | None = None

    def release(self) -> None:
        """CPU cleanup task after backward completion and output consumption."""
        if not self.consumed:
            raise RuntimeError("Cannot release a forward record before backward")
        self.input = None
        self.output = None
        self.cpu_rng = None
        self.cuda_rng = None
        self.graph_output = None
        self.parameters = None
        self.weight_lease = None
        self.parameter_layouts = ()
        self.step_context = None
        self.recompute_calls = None


class FunctionalBlock:
    """Functional parameter injection with a per-block activation policy.

    ``parameter_names`` maps every module-local parameter name to a unique
    ParameterStore key. Shared aliases must map to the same key. Modules must
    not mutate parameters, inputs, Python state, or use external RNG generators.
    The default CPU/CUDA generators and ordinary dropout are replayed exactly.
    Input mutation checks use tensor version counters without copying storage;
    raw writes bypassing those counters remain outside this contract.
    ``recompute`` is the default; ``retain`` differentiates the original graph
    and requires the forward weight lease to remain valid through backward.
    CUDA actions are submitted from one host thread by the backend.
    Optional ``precision_profile`` records the module author's recipe and
    guarantees. It does not change autocast, choose kernels, or prove internal
    arithmetic; changing the recipe requires constructing a new adapter/plan.

    ``compile_options=None`` keeps eager execution; a mapping opts into
    ``torch.compile`` for this module's calculation only, with ``fullgraph=True``
    by default. See runtime ParameterInjection.compile for backend options.
    Compilation is lazy, uses current injected tensors, and leaves leases,
    replay and gradient accumulation outside the compiled region. Hook/forward
    changes require rebuilding a compiled adapter. Custom backends must preserve
    dynamic parameters, ordinary RNG replay and completion on the calling stream.
    """

    def __init__(
        self, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str = "recompute",
        precision_profile: AdapterPrecisionProfile | None = None,
        compile_options: Mapping[str, Any] | None = None,
    ) -> None:
        if activation_policy not in ("recompute", "retain"):
            raise ValueError("Activation policy must be 'recompute' or 'retain'")
        if precision_profile is not None and not isinstance(precision_profile, AdapterPrecisionProfile):
            raise TypeError("precision_profile must be an AdapterPrecisionProfile or None")
        parameters = dict(module.named_parameters(remove_duplicate=False))
        if set(parameters) != set(parameter_names):
            raise ValueError("parameter_names must cover every module parameter name, including aliases")
        if list(module.named_buffers()):
            raise ValueError(
                "FunctionalBlock requires a buffer-free module. Stateful/buffered modules need "
                "an adapter with explicit forward/recompute buffer semantics."
            )
        identities: dict[int, str] = {}
        for name, parameter in parameters.items():
            key = parameter_names[name]
            if id(parameter) in identities and identities[id(parameter)] != key:
                raise ValueError("Aliases of a shared module parameter must use the same store key")
            identities[id(parameter)] = key
        self.module = module
        self.parameter_names = dict(parameter_names)
        self.parameter_keys = tuple(dict.fromkeys(parameter_names.values()))
        self._parameter_sharding = MappingProxyType(collect_parameter_sharding(module))
        self._sharded_parameter_keys = frozenset(
            self.parameter_names[name] for name, (_, shard) in self._parameter_sharding.items()
            if shard.is_sharded
        )
        state = module_layout_state(module, self.parameter_names)
        self._layout_bindings = state.packs
        self._layout_declarations = state.declarations
        self._direct_parameter_views = state.direct
        self._schema = ModuleSchema(module, freeze_call=compile_options is not None,
                                    recompute=activation_policy == "recompute")
        self._layout_guard = LayoutGuard(state.declarations)
        self._injection = ParameterInjection(module, self.parameter_names, modules=self._schema.modules)
        self._bound_layouts = tuple(binding.bound for binding in self._layout_bindings)
        self._parameter_key_set = frozenset(self.parameter_keys)
        self._selected_layouts_cache = None
        # Legacy/custom weight views lack prepared runtime operations. Retain
        # only their most recent device binding, never inputs or RNG snapshots.
        self._rng_operations_cache: TorchRNGOperations | None = None
        checks = {}
        for declaration in state.declarations:
            contract = declaration.contract
            if contract is None:
                continue
            prefix = declaration.path + "." if declaration.path else ""
            checks[id(declaration.module)] = ParameterCheckPlan(
                tuple(prefix + view.key for view in contract.direct),
                tuple((pack.name, tuple(prefix + key for key in pack.keys)) for pack in contract.packs),
            )
        self._parameter_checks = MappingProxyType(checks)
        self._activation_policy = activation_policy
        self._component_bindings = ComponentBindings.from_module(
            module, self.parameter_names, supported_adapters=getattr(self, "supported_adapters", ()),
            group=getattr(self, "_group", None), protocols=getattr(self, "protocols", ()),
        )
        if self._component_bindings is not None:
            derived = self._component_bindings.profile
            if precision_profile is not None and precision_profile != derived:
                raise ValueError("Explicit precision_profile conflicts with bound component contracts")
            precision_profile = derived
        self._packed_gradient_checks = ({} if self._component_bindings is None else
                                        self._component_bindings.gradient_pack_checks(self._bound_layouts))
        self._precision_profile = precision_profile
        self._graphs = None
        self._graph_training = None
        self._graph_names = None
        if compile_options is not None:
            self._injection.compile(compile_options)

    def prepare_graph(self, input: Any, lease: WeightView, *, warmup: int = 3) -> None:
        """Prepare one bounded CUDA forward/recompute-gradient shape variant.

        Select a local, RNG-free whole-component training recipe with explicit
        ``cuda_graph`` capability before constructing this adapter. Its promise
        covers backward as well: no hidden controls, randomness or host effects.
        Only uncompiled module calls, direct parameters and recompute are
        admitted in this first path.
        Inputs/weights are copied into independent native scratch; leases,
        accumulation, versions and publication remain outside capture. Changed
        tensor geometry uses ordinary execution, without capture on the hot path.
        Close the variant explicitly before preparing another one.
        """
        import torch
        from ...modeling.gpt.components.registry import get_component_binding
        from ...runtime.backends.graphs import prepare_cuda_graph

        if self._graphs is not None:
            raise RuntimeError("Close the prepared graph before preparing another variant")
        self.check_execution_contracts()
        if self._injection.has_compiled_call(self._schema.modules):
            raise ValueError("Training graph preparation currently requires uncompiled module calls")
        binding = get_component_binding(self.module)
        if (binding is None or binding.mode != "training"
                or "cuda_graph" not in binding.contract.native_graph_backends
                or binding.contract.communication):
            raise ValueError("Graph preparation requires a declared local whole-component training recipe")
        if self.activation_policy != "recompute":
            raise ValueError("Prepared training graphs currently require recompute")
        schema = ModuleSchema(self.module, freeze_call=True)
        if schema.replay_rng or any(entries for _, _, entries in schema._effect_hooks):
            raise ValueError("Prepared training graphs require explicit RNG-free computation without hooks")
        if self._injection.slots is None:
            raise ValueError("Prepared graphs require ordinary registered tensor slots")
        parameters, unique, views, layouts = self._parameters(lease, grad=False)
        if views or layouts:
            raise ValueError("Prepared training graphs currently require direct parameter storage")
        self._component_bindings.validate_runtime(self.module, lease, input, phase="forward")
        names = dict(self.parameter_names)
        keys = tuple(unique)

        def calculate(value, *weights):
            logical = dict(zip(keys, weights))
            installed = {name: logical[key] for name, key in names.items()}
            with bind_parameter_views({}), bind_parameter_checks(self._parameter_checks, installed, {}):
                return self._injection(installed, value)

        def differentiate(value, *operands):
            weights, gradient = operands[:-1], operands[-1]
            with torch.enable_grad():
                value = value.detach()
                differentiable = value.is_floating_point() or value.is_complex()
                value.requires_grad_(differentiable)
                leaves = tuple(weight.detach().requires_grad_() for weight in weights)
                output = calculate(value, *leaves)
                targets = (*leaves, value) if differentiable else leaves
                if output.requires_grad and targets:
                    return torch.autograd.grad(output, targets, gradient, allow_unused=True)
                return (None,) * len(targets)

        graphs = []
        try:
            # Declared graph mathematics consumes explicit tensor operands. No
            # invocation StepContext, lease, sink or graph-connected value is
            # captured in a reusable native callable.
            with bind_step_context(None), torch.no_grad():
                operands = (input.detach(), *unique.values())
                forward = prepare_cuda_graph(calculate, operands, warmup=warmup)
                graphs.append(forward)
                sample_output = forward(*operands)
                self._component_bindings.validate_output(sample_output, phase="forward")
                backward = prepare_cuda_graph(differentiate, (*operands, torch.zeros_like(sample_output)),
                                              warmup=warmup)
                graphs.append(backward)
        except BaseException:
            # Retain native owners if close cannot confirm completion. The
            # caller may retry close_graph; never discard undrained storage.
            self._graphs = tuple(graphs) if graphs else None
            self.close_graph()
            raise
        self._schema = schema
        self._graph_training = schema.training()
        self._graph_names = names
        self._graphs = tuple(graphs)

    @property
    def graph_nbytes(self) -> int:
        """Known persistent graph operands/results; native pool size is unknown."""
        return sum(graph.nbytes for graph in self._graphs or ())

    def close_graph(self) -> None:
        """Drain native use before releasing the explicitly prepared variant."""
        for graph in self._graphs or ():
            graph.close()
        self._graphs = None
        self._graph_training = None
        self._graph_names = None

    @property
    def activation_policy(self) -> str:
        return self._activation_policy

    @property
    def precision_profile(self) -> AdapterPrecisionProfile | None:
        return self._precision_profile

    @property
    def parameter_layouts(self) -> tuple[ParameterPack, ...]:
        return self._bound_layouts

    @property
    def parameter_layout_contracts(self) -> tuple[tuple[str, Any], ...]:
        """Namespaced snapshots; None is unknown, including legacy pack-only modules."""
        return tuple((item.path, item.contract) for item in self._layout_declarations)

    @property
    def parameter_sharding(self) -> Mapping[str, Any]:
        """Immutable local-path metadata; storage shards are not optimizer units."""
        return self._parameter_sharding

    def validate_parameter_layouts(self) -> None:
        if collect_parameter_sharding(self.module) != self._parameter_sharding:
            raise RuntimeError("Parameter sharding declarations changed; rebuild the adapter and storage plan")
        state = module_layout_state(self.module, self.parameter_names)
        current = state.packs
        if (not same_layout_snapshot(state.declarations, self._layout_declarations)
                or state.direct != self._direct_parameter_views
                or len(current) != len(self._layout_bindings) or any(
            new.path != old.path or new.module is not old.module or new.local != old.local or new.bound != old.bound
            for new, old in zip(current, self._layout_bindings)
        )):
            raise RuntimeError("Parameter layout declarations changed; rebuild the adapter and storage plan")

    def _check_layout_declarations(self) -> None:
        self._schema.check_topology()
        self._injection.check_schema()
        self._layout_guard.check()

    def check_execution_contracts(self) -> None:
        """Warm admission guard: no recursive discovery, binding or hashing."""
        self._check_layout_declarations()
        self._schema.check_metadata()
        if self._graphs is not None:
            if self._graph_training is None:
                raise RuntimeError("Graph preparation did not complete; close the pending graphs before execution")
            if self._schema.training() != self._graph_training or self.parameter_names != self._graph_names:
                raise RuntimeError("Prepared graph module mode or parameter mapping changed; rebuild the adapter")

    def validate_parameter_precision(self, parameters: Any) -> None:
        """Validate selected recipes against resolved store metadata, not initial tensors."""
        self.validate_optimizer_parameter_precision(parameters)

    def validate_optimizer_parameter_precision(self, parameters: Any, *, optimizer_shards: Any = None) -> None:
        """Require a matching assembled-task binding before admitting matrix math."""
        self._schema.check_metadata()
        parameters = tuple(parameters)
        bindings = {} if optimizer_shards is None else optimizer_shards
        declared = {self.parameter_names[name]: (contract, shard)
                    for name, (contract, shard) in self._parameter_sharding.items()}
        for parameter in parameters:
            if parameter.key in self._sharded_parameter_keys and (
                parameter.optimizer_kind == "muon" or any(
                    phase.kind in {"matrix", "reduction"} for phase in parameter.optimizer_phases
                )
            ):
                binding = bindings.get(parameter.key)
                contract, shard = declared[parameter.key]
                if binding is None:
                    raise ValueError(
                        f"Optimizer {parameter.optimizer_kind!r} requires a complete logical matrix for "
                        f"TP-sharded parameter {parameter.key!r}; provide a distributed optimizer task plan. "
                        "A TP shard is not an independent optimizer unit."
                    )
                def region(value):
                    return value.global_shape, value.axis, value.ranges, value.gradient_reduction
                if (binding.store_key != parameter.key or binding.group != contract.group
                        or binding.rank != contract.group.ranks[contract.rank]
                        or region(binding.shard) != region(shard)):
                    raise ValueError(f"Distributed optimizer binding differs from TP parameter {parameter.key!r}")
        if self._component_bindings is not None:
            self._component_bindings.validate_parameters(self.module, parameters)

    def validate_parameter_replication(self, parameter_groups: Mapping[str, GroupSpec], rank: int) -> None:
        """Match declared TP/SP facts to actual training reduction groups.

        Complementary TP shards cannot be summed as replicas. SP replicas with
        distinct token contributions require the whole SP group to participate
        in their one store-owned sum. This does not infer loss normalization or
        a replica topology for parameters without explicit declarations.
        """
        self._schema.check_metadata()
        for name, (contract, shard) in self._parameter_sharding.items():
            if contract.group.ranks[contract.rank] != rank:
                raise ValueError("Parameter sharding declaration rank differs from the training rank")
            key = self.parameter_names[name]
            actual = parameter_groups.get(key)
            if not isinstance(actual, GroupSpec) or rank not in actual.ranks:
                raise ValueError(f"Missing actual parameter replica group for {key!r}")
            overlap = set(actual.ranks).intersection(contract.group.ranks)
            if shard.is_sharded and overlap != {rank}:
                raise ValueError(
                    f"TP-sharded parameter {key!r} cannot reduce complementary shards as replicas; "
                    "its replica group must contain only this rank from the declared TP group"
                )
            if shard.axis is None and shard.gradient_reduction == "sum" and overlap != set(contract.group.ranks):
                raise ValueError(
                    f"Sequence-parallel parameter {key!r} requires a replica group covering its "
                    "complete declared group so token-gradient contributions are summed once"
                )

    def _parameters(self, lease: WeightView, *, grad: bool, checked: bool = False) -> tuple[Any, ...]:
        import torch

        if not checked:
            self.check_execution_contracts()
        if lease.released:
            raise RuntimeError("Block cannot use a released weight lease")
        missing = self._parameter_key_set - lease.tensors.keys()
        if missing:
            raise ValueError(f"Block is missing parameter weights: {sorted(missing)}")
        for key, shape in self._direct_parameter_views:
            tensor = lease.tensors[key]
            if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                    or tuple(tensor.shape) != shape or not tensor.is_contiguous()):
                raise ValueError(f"Direct parameter {key!r} requires a contiguous strided tensor with shape {shape}")
        lease_layouts = getattr(lease, "parameter_layouts", ())
        cached = self._selected_layouts_cache
        if cached is not None and cached[0] is lease_layouts:
            _, selected, grouped, layouts = cached
        else:
            supplied = {layout.name: layout for layout in lease_layouts}
            selected = tuple(binding for binding in self._layout_bindings if binding.bound.name in supplied)
            if any(supplied[binding.bound.name] != binding.bound for binding in selected):
                raise ValueError("Weight lease parameter layout differs from the component declaration")
            grouped = frozenset(key for binding in selected for key in binding.bound.keys)
            layouts = tuple(binding.bound for binding in selected)
            # Cache immutable metadata only, never a lease or autograd tensor.
            if isinstance(lease_layouts, tuple):
                self._selected_layouts_cache = (lease_layouts, selected, grouped, layouts)
        unique = {key: lease.tensors[key].detach().requires_grad_(grad)
                  for key in self.parameter_keys if key not in grouped}
        logical, views = dict(unique), {}
        # Logical views must retain their connection even when the caller's
        # surrounding training task disables autograd before invoking us.
        with torch.enable_grad() if grad else torch.no_grad():
            for binding in selected:
                layout = binding.bound
                if layout.name in self.parameter_keys:
                    raise ValueError("Parameter identity collides with a physical layout identity")
                leaf = packed_view(lease.tensors, layout).detach().requires_grad_(grad)
                unique[layout.name] = leaf
                logical.update(split_packed(leaf, layout))
                views[id(binding.module), binding.local.name] = (
                    leaf.permute(layout.permutation) if layout.permutation else leaf)
        return ({name: logical[key] for name, key in self.parameter_names.items()}, unique, views,
                layouts)

    @staticmethod
    def _preserve_weight_alias(value: Any, lease: WeightView) -> Any:
        """Keep an escaping view alive after its weight slot is recycled.

        Ordinary activations and input gradients already own independent
        storage. Only a result sharing injected weight storage needs a copy.
        """
        import torch

        if value.layout == torch.strided and lease_owns_storage(lease, value):
            return value.clone()
        return value

    @staticmethod
    def _input_version(input: Any) -> int:
        try:
            return input._version
        except RuntimeError as error:
            raise RuntimeError(
                "FunctionalBlock requires input version tracking; inference tensors are unsupported"
            ) from error

    def _check_input(self, input: Any, version: int | None, phase: str) -> None:
        if self._input_version(input) != version:
            raise RuntimeError(f"Block input was modified in place {phase}")

    def _rng_operations(self, lease: WeightView, device: Any) -> TorchRNGOperations:
        operations = getattr(lease, "device_operations", None)
        if operations is not None and operations.device == device:
            rng = getattr(operations, "rng", None)
            if rng is not None:
                return rng
        cached = self._rng_operations_cache
        if cached is None or cached.device != device:
            cached = self._rng_operations_cache = prepare_rng(device)
        return cached

    def forward(self, input: Any, lease: WeightView, version: int) -> ForwardRecord:
        import torch

        step_context = current_step_context()
        if not isinstance(input, torch.Tensor):
            raise TypeError("FunctionalBlock expects one Tensor input")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("FunctionalBlock training cannot run under inference_mode")
        if lease.version != version:
            raise RuntimeError("Forward weight version mismatch")
        if self._component_bindings is not None:
            self._component_bindings.validate_runtime(self.module, lease, input, phase="forward")
        input_version = self._input_version(input)
        retain = self.activation_policy == "retain"
        parameters, unique, parameter_views, layouts = self._parameters(lease, grad=retain)
        calls = None if retain else self._schema.recompute_calls()
        replay_rng = not retain and self._schema.replay_rng
        rng = self._rng_operations(lease, input.device) if replay_rng else None
        cpu_rng = rng.get_cpu_state() if rng is not None else None
        cuda_rng = (rng.get_device_state()
                    if rng is not None and rng.get_device_state is not None else None)
        training = self._schema.training()
        graph_input = input.detach()
        if retain:
            graph_input.requires_grad_(graph_input.is_floating_point() or graph_input.is_complex())
        with (bind_parameter_views(parameter_views),
              bind_parameter_checks(self._parameter_checks, parameters, parameter_views),
              torch.enable_grad() if retain else torch.no_grad()):
            operands = (input.detach(), *unique.values()) if self._graphs is not None else ()
            graph = None if self._graphs is None or len(self._graphs) != 2 else self._graphs[0]
            output = (graph(*operands) if graph is not None and not retain and not layouts
                      and graph.matches(operands) else
                      self._injection(parameters, graph_input if retain else input))
        self._check_input(graph_input, input_version, "during forward")
        if not isinstance(output, torch.Tensor):
            raise TypeError("FunctionalBlock expects one Tensor output")
        if self._component_bindings is not None:
            self._component_bindings.validate_output(output, phase="forward")
        visible_output = self._preserve_weight_alias(output.detach(), lease)
        return ForwardRecord(
            graph_input, visible_output.detach(), version, cpu_rng, cuda_rng, training,
            activation_policy=self.activation_policy, graph_output=output if retain else None,
            parameters=unique if retain else None, weight_lease=lease if retain else None,
            input_version=input_version,
            parameter_layouts=layouts,
            step_context=step_context,
            recompute_calls=calls,
        )

    def backward(
        self, record: ForwardRecord, grad_output: Any, lease: WeightView, store: GradientSink
    ) -> Any:
        """Differentiate the retained or recomputed graph and accumulate once.

        Returns the input gradient, or None for nondifferentiable inputs. The
        caller owns gradient normalization, loss scaling, and cross-rank SUM.
        The sink selects accumulation storage, independently of each functional
        parameter gradient's initial parameter dtype. FP32 accumulation does
        not make BF16/FP16 GEMM weight-gradient production FP32; that requires a
        kernel-specific adapter. BF16 accumulation storage rounds each submitted
        contribution back to BF16 after the local FP32 addition. Input-gradient
        and collective precision are separate from accumulation storage.

        The original forward's step context is restored on this action thread
        for replay and differentiation. Custom autograd implementations that
        execute on other threads must save required controls/context in their
        own forward state; Python ContextVars do not promise thread propagation.
        """
        with bind_step_context(record.step_context):
            return self._backward(record, grad_output, lease, store)

    def _backward(
        self, record: ForwardRecord, grad_output: Any, lease: WeightView, store: GradientSink
    ) -> Any:
        import torch

        self.check_execution_contracts()
        if torch.is_inference_mode_enabled():
            raise RuntimeError("FunctionalBlock training cannot run under inference_mode")
        if record.consumed:
            raise RuntimeError("A forward invocation can be differentiated only once")
        if record.activation_policy != self.activation_policy:
            raise RuntimeError("Forward and backward activation policies differ")
        if lease.released:
            raise RuntimeError("Block cannot use a released weight lease")
        if lease.version != record.version:
            raise RuntimeError("Backward must use the original forward weight version")
        if self._component_bindings is not None:
            self._component_bindings.validate_runtime(
                self.module, lease, record.input, phase="backward", grad_output=grad_output,
            )
        if self._schema.training() != record.training:
            raise RuntimeError("Module training mode changed between forward and backward")
        for key in self.parameter_keys:
            if store.parameter_version(key) != record.version:
                raise RuntimeError(f"Parameter {key} was updated before all backward uses completed")
        self._check_input(record.input, record.input_version, "between forward and backward")
        retain = self.activation_policy == "retain"
        if record.recompute_calls is not None and not record.recompute_calls.matches():
            raise RuntimeError("Forward call implementation changed since the recorded forward; rebuild the adapter")
        if retain:
            if record.weight_lease is not lease or record.parameters is None or record.graph_output is None:
                raise RuntimeError("Retained backward requires its original forward weight lease and graph")
            input, unique = record.input, record.parameters
            layouts = record.parameter_layouts
        else:
            parameters, unique, parameter_views, layouts = self._parameters(lease, grad=True, checked=True)
            input = record.input.detach()
            if layouts != record.parameter_layouts:
                raise RuntimeError("Recomputation must preserve the forward physical parameter layouts")
        differentiable_input = input.is_floating_point() or input.is_complex()
        if not retain:
            input.requires_grad_(differentiable_input)

        def differentiate(output: Any) -> tuple[Any, ...]:
            if not isinstance(grad_output, torch.Tensor) or grad_output.shape != output.shape:
                raise ValueError("Output gradient must be a Tensor with the output shape")
            targets = list(unique.values()) + ([input] if differentiable_input else [])
            if output.requires_grad and targets:
                return torch.autograd.grad(
                    output, targets, grad_outputs=grad_output,
                    allow_unused=True, retain_graph=False, create_graph=False,
                )
            return (None,) * len(targets)

        graph = None if self._graphs is None or len(self._graphs) != 2 else self._graphs[1]
        operands = ((input.detach(), *(value.detach() for value in unique.values()),
                     grad_output.detach() if isinstance(grad_output, torch.Tensor) else grad_output)
                    if graph is not None and not retain and not layouts else ())
        if graph is not None and operands:
            with torch.no_grad():
                replay = graph.matches(operands)
        else:
            replay = False
        if replay:
            if not isinstance(grad_output, torch.Tensor) or grad_output.shape != record.output.shape:
                raise ValueError("Output gradient must be a Tensor with the output shape")
            with torch.no_grad():
                gradients = graph(*operands)
        elif retain:
            gradients = differentiate(record.graph_output)
        else:
            rng = self._rng_operations(lease, input.device) if record.cpu_rng is not None else None
            # Only replay is invisible to the caller's RNG. A custom backward
            # may sample randomness and must consume the current state normally.
            with (rng.fork() if rng is not None else nullcontext(),
                  bind_parameter_views(parameter_views),
                  bind_parameter_checks(self._parameter_checks, parameters, parameter_views), torch.enable_grad()):
                if rng is not None:
                    rng.set_cpu_state(record.cpu_rng)
                if record.cuda_rng is not None:
                    rng.set_device_state(record.cuda_rng)
                output = self._injection(parameters, input)
                self._check_input(input, record.input_version, "during recomputation")
                if self._component_bindings is not None:
                    self._component_bindings.validate_output(output, phase="forward")
            gradients = differentiate(output)
        self._check_input(input, record.input_version, "during backward")
        produced = dict(zip(unique, gradients))
        pack_names = frozenset(layout.name for layout in layouts)
        logical_gradients = {key: value for key, value in produced.items() if key not in pack_names}
        accumulate_packed = getattr(store, "accumulate_packed", None)
        split_logical = not callable(accumulate_packed)
        # A backend may return a strided canonical gradient. Materialize once
        # per physical family before deriving logical views, never per expert.
        for layout in layouts:
            gradient = produced[layout.name]
            if gradient is not None:
                gradient = gradient.contiguous()
                produced[layout.name] = gradient
                if split_logical:
                    logical_gradients.update(split_packed(gradient, layout))
            elif split_logical:
                logical_gradients.update(dict.fromkeys(layout.keys))
        if self._component_bindings is not None:
            for key, gradient in logical_gradients.items():
                self._component_bindings.validate_gradient(key, gradient)
            if not split_logical:
                for layout in layouts:
                    self._component_bindings.validate_packed_gradient(
                        layout.name, self._packed_gradient_checks[layout.name], produced[layout.name],
                    )
            if differentiable_input:
                self._component_bindings.validate_output(
                    gradients[-1] if gradients[-1] is not None else input, phase="backward",
                )
        grouped = set()
        if callable(accumulate_packed):
            for layout in layouts:
                accumulate_packed(layout, produced[layout.name])
                grouped.update(layout.keys)
        for key, gradient in logical_gradients.items():
            if key not in grouped:
                store.accumulate(key, gradient)
        record.consumed = True
        if not differentiable_input:
            return None
        # An otherwise differentiable block may ignore its input. Its upstream
        # derivative is zero, not a missing gradient that breaks the chain.
        result = gradients[-1] if gradients[-1] is not None else torch.zeros_like(input)
        return self._preserve_weight_alias(result, lease)
