"""Construction-time selection and dependency-free capability queries.

Symbol index:
    ComponentInfo        Immutable capabilities and valid precision combinations.
    ComponentBenchmark   Comparison boundary shared by an operation's implementations.
    register_component   Register a factory and its capability record.
    get_component_info   Inspect one name, factory or bound partial.
    list_components      Filter declarations by kind and execution mode.
    bind_component_contract/get_component_binding  Explicit recipe/group binding.
    resolve_components   Resolve GPTComponents selections to factories.
    use_components       Apply local overrides to a Block or Model factory.
    _text/_strings/_kind/_mode  Private declaration validation.

Modes describe a wrapper's input/state contract, not an inference engine,
installed dependencies, or measured kernel performance. Registration never
imports a kernel library, calls its factory, or changes the callable.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial, wraps
from types import MappingProxyType
from typing import Any, Callable, Mapping, TypeVar, cast

from ..config import ComponentFactory, GPTComponents
from .contracts import COMPONENT_MODES, BoundComponentContract, ComponentContract
from ....core.comparison import Trial as ComponentTrial
from ....core.communication import GroupSpec
from ....core.precision import _PORT_DTYPES, _dtype_map


_KINDS = ("embedding", "attention", "mlp", "norm", "head")
_Factory = TypeVar("_Factory", bound=Callable[..., Any])


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field} must be nonempty text without surrounding whitespace")


def _strings(values: tuple[str, ...], field: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{field} must be a sequence of strings, not one string")
    values = tuple(values)
    for value in values:
        _text(value, field)
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must not contain duplicates")
    return values


def _kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError(f"Unknown GPT component kind: {kind!r}")


def _mode(mode: str) -> None:
    if mode not in COMPONENT_MODES:
        raise ValueError(f"Unknown component mode: {mode!r}; expected one of {COMPONENT_MODES}")


@dataclass(frozen=True)
class ComponentBenchmark:
    """Shared comparison defaults and a trusted input factory for one operation.

    Only explicit case construction calls inputs. Registration and capability
    queries keep the factory dormant and expose only data through to_dict().
    """

    shape_fields = ("batch_size", "sequence_length", "hidden_size")

    name: str
    workload: str
    reference: str
    modes: tuple[str, ...]
    defaults: Mapping[str, str | int | bool]
    inputs: Callable[..., Mapping[str, Any]] = field(repr=False)
    reference_kind: str = "registered"
    local_candidates: tuple[str, ...] = ()
    reference_modes: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _text(self.name, "Benchmark name")
        _text(self.workload, "Benchmark workload")
        _text(self.reference, "Benchmark reference")
        if self.reference_kind not in ("registered", "functional"):
            raise ValueError("Benchmark reference_kind must be registered or functional")
        local = _strings(self.local_candidates, "Local benchmark candidates")
        if self.reference in local:
            raise ValueError("Local benchmark candidates cannot include the reference")
        object.__setattr__(self, "local_candidates", local)
        object.__setattr__(self, "modes", _strings(self.modes, "Benchmark modes"))
        if not self.modes:
            raise ValueError("Benchmark modes must not be empty")
        modes = self.modes if self.reference_modes is None else _strings(self.reference_modes, "Reference modes")
        if not set(self.modes).issubset(modes):
            raise ValueError("Reference modes must include every measured mode")
        object.__setattr__(self, "reference_modes", modes)
        for mode in modes:
            _mode(mode)
        if not callable(self.inputs):
            raise TypeError("Benchmark inputs must be a callable")
        if not isinstance(self.defaults, Mapping):
            raise TypeError("Benchmark defaults must be a mapping")
        defaults = dict(self.defaults)
        for key, value in defaults.items():
            _text(key, "Benchmark parameter")
            if type(value) not in (str, int, bool):
                raise TypeError(f"Expected a string, integer or boolean for {key}")
        if "mode" in defaults and defaults["mode"] not in self.modes:
            raise ValueError("Default mode must be one of the declared benchmark modes")
        object.__setattr__(self, "defaults", MappingProxyType(defaults))

    def module_inputs(self, shape, mode, options):
        """Apply the GPT query and token layout conventions to a benchmark fixture."""
        if mode == "decode" and shape[1] != 1:
            raise ValueError("decode requires query length one")
        operands = dict(self.inputs(shape, **options))
        if operands.get("index_dtype") is not None:
            operands.setdefault("input_shape", shape[:2])
        return operands

    def logical_reference(self, evaluate, inputs, *, mode, output_gradient, options):
        """Use complete token indices or activations and replay the full prefix for decode."""
        import torch

        if mode is None:
            mode = "training" if output_gradient is not None else "prefill"
        if mode not in self.reference_modes:
            raise ValueError(f"{self.workload} reference requires one of {self.reference_modes}")
        shape = tuple(inputs.shape)
        if inputs.ndim == 2 and inputs.dtype in (torch.int32, torch.int64):
            shape = (*shape, options.pop("hidden_size", self.defaults["hidden_size"]))
            options.setdefault("index_dtype", "int32" if inputs.dtype == torch.int32 else "int64")
        elif inputs.ndim != 3:
            raise ValueError("Expected complete [B, T, H] activations or [B, T] token indices")
        execution = "prefill" if mode == "decode" and shape[1] > 1 else mode
        result = evaluate(shape, execution, options)
        if mode == "decode":
            result["output"] = result["output"][:, -1:].clone()
        return result

    def __reduce__(self):
        # Rebuild the immutable mapping when copying or exchanging a component.
        return type(self), (self.name, self.workload, self.reference, self.modes, dict(self.defaults), self.inputs,
                            self.reference_kind, self.local_candidates, self.reference_modes)

    @property
    def parameters(self) -> tuple[str, ...]:
        return tuple(self.defaults)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "workload": self.workload, "reference": self.reference,
                "reference_kind": self.reference_kind, "local_candidates": list(self.local_candidates),
                "reference_modes": list(self.reference_modes),
                "modes": list(self.modes), "parameters": list(self.parameters), "defaults": dict(self.defaults)}


@dataclass(frozen=True)
class BenchmarkExemption:
    """Document a selector or alias whose implementations are already measured."""

    reason: str
    covered_by: tuple[str, ...] = ()

    def __post_init__(self):
        _text(self.reason, "Exemption reason")
        object.__setattr__(self, "covered_by", _strings(self.covered_by, "Covered by"))


@dataclass(frozen=True)
class ComponentComparison:
    """Another execution boundary for an existing logical reference, shared by participating factories."""

    name: str
    workload: str
    reference: str
    logical: str
    defaults: Mapping[str, str | int | bool]
    inputs: Callable = field(repr=False)
    backends: tuple[str, ...] = ()
    devices: tuple[str, ...] = ("cpu", "cuda")
    requires_buffer: bool = False

    def __post_init__(self):
        for key in ("name", "workload", "reference", "logical"):
            _text(getattr(self, key), key)
        if not callable(self.inputs) or not isinstance(self.defaults, Mapping):
            raise TypeError("Expected a comparison input factory and defaults")
        defaults = dict(self.defaults)
        for key, value in defaults.items():
            _text(key, "Comparison parameter")
            if type(value) not in (str, int, bool):
                raise TypeError("Comparison settings must be scalars")
        object.__setattr__(self, "defaults", MappingProxyType(defaults))
        for key in ("backends", "devices"):
            object.__setattr__(self, key, _strings(getattr(self, key), key))
        if not self.devices or type(self.requires_buffer) is not bool:
            raise ValueError("Expected comparison devices and a boolean buffer requirement")

    def __reduce__(self):
        return type(self), (self.name, self.workload, self.reference, self.logical, dict(self.defaults),
                            self.inputs, self.backends, self.devices, self.requires_buffer)

    def to_dict(self):
        return {"name": self.name, "workload": self.workload, "reference": self.reference,
                "logical": self.logical, "defaults": dict(self.defaults), "backends": list(self.backends),
                "devices": list(self.devices), "requires_buffer": self.requires_buffer}


@dataclass(frozen=True)
class ComponentInfo:
    """Declared capabilities, separately from local availability or validation.

    Dependencies are distribution requirements, not Python import names.
    Empty device/dtype tuples mean unspecified, not universal support. The
    parameter schema identifies a parameter recipe, not numerical equality or
    compatibility across different dimensions, flags or custom subfactories.
    Constraints include required factory arguments, layouts and precision rules.
    ``contracts=None`` is unknown, while each known contract's empty communication
    tuple explicitly means local computation. ``dtypes`` is only a catalogue
    summary; complete combinations and compute guarantees live in contracts.
    ``parameter_layout_kind`` and its recipe describe the default factory.
    Concrete modules declare complete layouts, including ordinary direct
    parameters; explicitly customized variants may declare an unknown layout.
    An optional operation identifies the mathematical family for comparison
    under matching configuration, state and operands. Its optional benchmark
    describes the family's comparison, not this backend's eligibility.
    Use to_dict(), not dataclasses.asdict(), for the immutable nested maps.
    """

    kind: str
    name: str
    modes: tuple[str, ...] = ("training",)
    backend: str = "custom"
    dependencies: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    dtypes: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    parameter_schema: str | None = None
    contracts: tuple[ComponentContract, ...] | None = None
    parameter_layout_recipe: str | None = None
    parameter_layout_kind: str = "unknown"
    operation: str | None = None
    benchmark: ComponentBenchmark | None = None
    comparisons: tuple[ComponentComparison, ...] = ()
    benchmark_exemption: BenchmarkExemption | None = None

    def __post_init__(self) -> None:
        _kind(self.kind)
        _text(self.name, "Component name")
        _text(self.backend, "Backend")
        for field in ("modes", "dependencies", "devices", "dtypes", "constraints"):
            object.__setattr__(self, field, _strings(getattr(self, field), field))
        if not self.modes:
            raise ValueError("Component modes must not be empty")
        for mode in self.modes:
            _mode(mode)
        object.__setattr__(self, "modes", tuple(mode for mode in COMPONENT_MODES if mode in self.modes))
        if self.parameter_schema is not None:
            _text(self.parameter_schema, "Parameter schema")
        if self.operation is not None:
            _text(self.operation, "Mathematical operation")
        if self.benchmark is not None:
            if not isinstance(self.benchmark, ComponentBenchmark):
                raise TypeError("Expected a ComponentBenchmark declaration")
            if self.operation is None:
                raise ValueError("A component benchmark requires a mathematical operation")
        comparisons = tuple(self.comparisons)
        if any(not isinstance(item, ComponentComparison) for item in comparisons):
            raise TypeError("Expected ComponentComparison entries")
        if len({item.workload for item in comparisons}) != len(comparisons):
            raise ValueError("Duplicate component comparison")
        object.__setattr__(self, "comparisons", comparisons)
        if self.benchmark_exemption is not None:
            if not isinstance(self.benchmark_exemption, BenchmarkExemption):
                raise TypeError("Expected a BenchmarkExemption")
            if self.benchmark or comparisons or self.operation or self.name in self.benchmark_exemption.covered_by:
                raise ValueError("An exempt component cannot declare a comparison or cover itself")
        if self.parameter_layout_recipe is not None:
            _text(self.parameter_layout_recipe, "Parameter layout recipe")
        if self.parameter_layout_kind not in ("direct", "packed", "unknown"):
            raise ValueError("Parameter layout kind must be direct, packed or unknown")
        if (self.parameter_layout_kind == "unknown") != (self.parameter_layout_recipe is None):
            raise ValueError("Known parameter layouts require a recipe; unknown layouts must omit it")
        if self.contracts is not None:
            if isinstance(self.contracts, (str, bytes)):
                raise TypeError("contracts must be a sequence of ComponentContract")
            contracts = tuple(self.contracts)
            if not contracts:
                raise ValueError("Known contracts must be nonempty; use None for unknown capabilities")
            if any(not isinstance(item, ComponentContract) for item in contracts):
                raise TypeError("contracts require ComponentContract entries")
            if len({item.name for item in contracts}) != len(contracts):
                raise ValueError("Component contract names must be unique")
            if {mode for item in contracts for mode in item.modes} != set(self.modes):
                raise ValueError("Component contracts must cover exactly its declared modes")
            object.__setattr__(self, "contracts", contracts)

    @property
    def benchmark_status(self) -> str:
        if self.benchmark is not None or self.comparisons:
            return "declared"
        if self.benchmark_exemption:
            return "covered" if self.benchmark_exemption.covered_by else "exempt"
        return "missing"

    def supports(self, mode: str) -> bool:
        _mode(mode)
        return mode in self.modes

    def find_contracts(
        self, *, mode: str | None = None, inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | None = None, native_graph_backend: str | None = None,
    ) -> tuple[ComponentContract, ...]:
        """Match requested forward ports within one complete supported record.

        Unspecified ports are not filters. Multiple matching recipes remain
        distinct; this query does not choose a backend, autocast setting or cast.
        Unknown declarations produce no known matching contracts.
        """
        if mode is not None:
            _mode(mode)
        if native_graph_backend is not None:
            _text(native_graph_backend, "Native graph backend")
        inputs = _dtype_map({} if inputs is None else inputs, "inputs", _PORT_DTYPES)
        outputs = _dtype_map({} if outputs is None else outputs, "outputs", _PORT_DTYPES)
        return tuple(item for item in self.contracts or ()
                     if (mode is None or mode in item.modes)
                     and (native_graph_backend is None or native_graph_backend in item.native_graph_backends)
                     and all(item.forward.inputs.get(port) == dtype for port, dtype in inputs.items())
                     and all(item.forward.outputs.get(port) == dtype for port, dtype in outputs.items()))

    def get_contract(self, name: str, *, mode: str | None = None) -> ComponentContract:
        _text(name, "Contract name")
        if mode is not None:
            _mode(mode)
        for item in self.contracts or ():
            if item.name == name and (mode is None or mode in item.modes):
                return item
        raise ValueError(f"No declared contract {name!r} for {self.kind}/{self.name} in mode {mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "modes": list(self.modes), "backend": self.backend,
                "dependencies": list(self.dependencies), "devices": list(self.devices),
                "dtypes": list(self.dtypes), "constraints": list(self.constraints),
                "parameter_schema": self.parameter_schema, "operation": self.operation,
                "benchmark_status": self.benchmark_status,
                "comparisons": [c.to_dict() for c in self.comparisons],
                "benchmark_exemption": None if self.benchmark_exemption is None else {
                    "reason": self.benchmark_exemption.reason, "covered_by": list(self.benchmark_exemption.covered_by)},
                "benchmark": self.benchmark.to_dict() if self.benchmark is not None else None,
                "parameter_layout_kind": self.parameter_layout_kind,
                "parameter_layout_recipe": self.parameter_layout_recipe,
                "contracts": None if self.contracts is None else [item.to_dict() for item in self.contracts]}


_REGISTRY: dict[str, dict[str, tuple[ComponentFactory, ComponentInfo]]] = {kind: {} for kind in _KINDS}


def register_component(
    kind: str, name: str, *, modes: tuple[str, ...] = ("training",), backend: str = "custom",
    dependencies: tuple[str, ...] = (), devices: tuple[str, ...] = (), dtypes: tuple[str, ...] = (),
    constraints: tuple[str, ...] = (), parameter_schema: str | None = None,
    contracts: tuple[ComponentContract, ...] | None = None,
    parameter_layout_recipe: str | None = None,
    parameter_layout_kind: str = "unknown",
    operation: str | None = None,
    benchmark: ComponentBenchmark | None = None,
    comparisons: tuple[ComponentComparison, ...] = (),
    benchmark_exemption: BenchmarkExemption | None = None,
) -> Callable[[ComponentFactory], ComponentFactory]:
    """Register a fresh-module factory and its explicit capabilities.

    The existing two-argument decorator remains valid and declares training
    with unknown parameter layout. Builtin factories explicitly declare direct
    or packed layout recipes. A factory may be selected by name or bound with partial;
    binding a group does not create it or declare a different protocol.
    A benchmark declaration applies to every implementation of the operation,
    including those registered before the reference.
    """
    info = ComponentInfo(kind, name, modes, backend, dependencies, devices, dtypes, constraints,
                         parameter_schema, contracts, parameter_layout_recipe, parameter_layout_kind, operation,
                         benchmark, comparisons, benchmark_exemption)

    def register(factory: ComponentFactory) -> ComponentFactory:
        if not callable(factory):
            raise TypeError("Component factory must be callable")
        if name in _REGISTRY[kind]:
            raise ValueError(f"Duplicate GPT component: {kind}/{name}")
        registered = info
        if operation is not None:
            family = [(fn, item) for fn, item in _REGISTRY[kind].values() if item.operation == operation]
            shared = family[0][1].benchmark if family else None
            if shared is not None:
                if benchmark is not None and benchmark != shared:
                    raise ValueError(f"Conflicting benchmark for {kind}/{operation}")
                registered = replace(info, benchmark=shared)
            elif benchmark is not None:
                for fn, item in family:
                    _REGISTRY[kind][item.name] = (fn, replace(item, benchmark=benchmark))
        _REGISTRY[kind][name] = (factory, registered)
        return factory

    return register


def get_component_info(kind: str, selection: str | ComponentFactory) -> ComponentInfo | None:
    """Describe a name or registered callable, including a bound partial.

    Unregistered callables return None: no capabilities are inferred from Python
    names or signatures. Aliases with identical capabilities share a description;
    conflicting declarations require selection by name. No factory or dependency
    is loaded by this query.
    """
    _kind(kind)
    if isinstance(selection, str):
        if selection not in _REGISTRY[kind]:
            raise ValueError(f"Unknown GPT {kind} implementation: {selection!r}")
        return _REGISTRY[kind][selection][1]
    if not callable(selection):
        raise TypeError("Component selection must be a registered name or a callable")
    while isinstance(selection, partial):
        selection = selection.func
    matches = [info for factory, info in _REGISTRY[kind].values() if factory is selection]
    if matches and any(replace(info, name=matches[0].name) != matches[0] for info in matches[1:]):
        raise ValueError("Factory has multiple registrations; select a registered name for its capabilities")
    return matches[0] if matches else None


def list_components(
    kind: str | None = None, *, mode: str | None = None, input_dtype: str | None = None,
    output_dtype: str | None = None, weight_dtype: str | None = None,
    native_graph_backend: str | None = None,
) -> tuple[ComponentInfo, ...]:
    """List immutable declarations without probing installed libraries/devices."""
    if kind is not None:
        _kind(kind)
    if mode is not None:
        _mode(mode)
    if native_graph_backend is not None:
        _text(native_graph_backend, "Native graph backend")
    inputs = {key: value for key, value in (("activation", input_dtype), ("weight", weight_dtype))
              if value is not None}
    outputs = {} if output_dtype is None else {"activation": output_dtype}
    _dtype_map(inputs, "inputs", _PORT_DTYPES)
    _dtype_map(outputs, "outputs", _PORT_DTYPES)
    kinds = _KINDS if kind is None else (kind,)
    return tuple(info for current in kinds for _, info in _REGISTRY[current].values()
                 if (mode is None or info.supports(mode))
                 and (not inputs and not outputs and native_graph_backend is None
                      or info.find_contracts(mode=mode, inputs=inputs, outputs=outputs,
                                             native_graph_backend=native_graph_backend)))


def _check_binding(module: Any, bound: BoundComponentContract) -> None:
    info = getattr(module, "_tierweave_component_info", None)
    if not isinstance(info, ComponentInfo) or bound.contract not in (info.contracts or ()):
        raise ValueError("Binding must select a contract declared by this component")
    # An outer component selection covers its subtree. Training deliberately
    # collects only outermost selections, so nested declarations must not be
    # hidden by a parent's local recipe or different communication binding.
    named_modules = getattr(module, "named_modules", None)
    descendants = (tuple(child for _, child in named_modules() if child is not module)
                   if callable(named_modules) else ())
    covered = (module,) + descendants
    if any(getattr(child, "_tierweave_contracts_unknown", False) for child in covered):
        raise ValueError("This component configuration has unknown contracts; declare its custom implementation")
    markers = ("parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter")
    communicating = tuple(child for child in covered if any(hasattr(child, marker) for marker in markers))
    requirements = bound.contract.communication
    if not requirements:
        if communicating:
            raise ValueError("A local contract cannot hide module communication declarations")
        return
    if len(requirements) != 1:
        raise ValueError("Binding multiple communication groups requires a dedicated multi-group adapter")
    requirement = requirements[0]
    # The selected module still needs its own explicit markers. Nested native
    # CP/EP modules may share this group and adapter; native handles are checked
    # by execution adapters, never probed while binding catalogue metadata.
    for child in (module,) + tuple(child for child in communicating if child is not module):
        if bound.groups[requirement.group] != getattr(child, "parallel_group", None):
            raise ValueError("Bound communication group differs from the module's declared group")
        if not hasattr(child, "parallel_process_group"):
            raise ValueError("Communicating components require an explicit native process-group binding")
        if getattr(child, "parallel_adapter", "native") != requirement.adapter:
            raise ValueError("Bound communication adapter differs from the module's adapter")
        _text(getattr(child, "parallel_signature", None), "Parallel signature")


def bind_component_contract(
    module: Any, contract: str, *, mode: str = "training", groups: Mapping[str, GroupSpec] | None = None,
) -> BoundComponentContract:
    """Select a declared recipe without examining initial parameter precision.

    GPTBuilder attaches ComponentInfo. A directly constructed custom module can
    attach its registered info explicitly. Bind after constructing group handles
    and before adapting the model. This operation neither casts tensors nor
    creates/probes process groups. Training checks the selection against final
    parameter storage and runtime tensors; it cannot reconfigure a kernel.
    """
    info = getattr(module, "_tierweave_component_info", None)
    if not isinstance(info, ComponentInfo):
        raise TypeError("Contract binding requires the module's registered ComponentInfo")
    selected = info.get_contract(contract, mode=mode)
    if groups is None:
        groups = ({selected.communication[0].group: getattr(module, "parallel_group", None)}
                  if len(selected.communication) == 1 else {})
    bound = BoundComponentContract(selected, mode, groups)
    _check_binding(module, bound)
    module._tierweave_component_binding = bound
    return bound


def get_component_binding(module: Any) -> BoundComponentContract | None:
    """Read and validate an explicit binding without querying tensor libraries."""
    bound = getattr(module, "_tierweave_component_binding", None)
    if bound is not None:
        if not isinstance(bound, BoundComponentContract):
            raise TypeError("Component binding must be BoundComponentContract")
        _check_binding(module, bound)
    return bound


def resolve_components(components: GPTComponents) -> dict[str, ComponentFactory]:
    factories = {}
    for kind in _KINDS:
        selection = getattr(components, kind)
        if callable(selection):
            factories[kind] = selection
        else:
            get_component_info(kind, selection)
            factories[kind] = _REGISTRY[kind][selection][0]
    return factories


def use_components(**overrides: str | ComponentFactory) -> Callable[[_Factory], _Factory]:
    """Locally select implementations for a Block or Model factory.

    The factory receives a scoped GPTBuilder as its first argument. Explicit
    fields replace global and per-layer choices in that scope; omitted fields
    are inherited. Inner decorators take precedence. Names resolve at factory
    invocation, using the same path as GPTComponents. Decoration neither loads
    dependencies nor constructs modules, and the caller's builder is unchanged.
    """
    GPTComponents(**overrides)  # Validate slots/values without resolving names.

    def decorate(factory: _Factory) -> _Factory:
        if not callable(factory):
            raise TypeError("use_components requires a callable Block or Model factory")

        @wraps(factory)
        def construct(builder, *args, **kwargs):
            scope = getattr(builder, "_with_components", None)
            if not callable(scope):
                raise TypeError("A decorated factory requires a GPTBuilder as its first argument")
            return factory(scope(overrides), *args, **kwargs)

        return cast(_Factory, construct)

    return decorate


__all__ = ("ComponentComparison", "ComponentTrial", "BenchmarkExemption", "ComponentBenchmark",
           "COMPONENT_MODES", "ComponentInfo", "register_component", "get_component_info",
           "list_components", "resolve_components", "use_components", "bind_component_contract",
           "get_component_binding")
