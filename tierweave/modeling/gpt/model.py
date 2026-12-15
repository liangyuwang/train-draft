"""Default GPT composition and replaceable block/model construction."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, NamedTuple, Sequence

from .config import GPTComponents, GPTConfig
from .composition import BlockFactory, ExecutionPart, GPTBuilder, ModelFactory
from ...core.module_effects import ForwardRNGContract, binding_matches, declare_composed_forward_rng, module_binding
from ...core.model_state import KVCacheSpec
from ...core.pipeline_layout import PipelineLayout


class PagedDecodeGraph(NamedTuple):
    """Implementation evidence for the reference dense model's cached calculation."""

    forward: ForwardRNGContract
    cache_checks: tuple[tuple[str, str, Any], ...]


def component_builder(config: GPTConfig, kind: str, name: str) -> GPTBuilder:
    """Select one registered implementation while keeping the other block defaults."""
    return GPTBuilder(config, GPTComponents(**{kind: name}), build_transformer_block)


def build_transformer_block(builder: GPTBuilder, layer_index: int) -> Any:
    """Default pre-norm residual block; other factories own their connections."""
    from torch import nn

    config = builder.config

    def make(kind):
        return builder.component(kind, layer_index=layer_index)

    class ResidualPart(nn.Module):
        def __init__(self, norm, operation, dropout, training):
            super().__init__()
            self.norm = norm
            self.operation = operation
            self.residual_dropout = dropout
            self.training = training
            declare_composed_forward_rng(
                self, (norm, operation), uses_rng=dropout.p != 0,
                guard_attributes=(("residual_dropout", "p"),),
            )

        def forward(self, hidden):
            return hidden + self.residual_dropout(self.operation(self.norm(hidden)))

    class GPTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_norm = make("norm")
            self.attention = make("attention")
            self.mlp_norm = make("norm")
            self.mlp = make("mlp")
            self.residual_dropout = nn.Dropout(config.dropout)
            self.cache_key = f"blocks.{layer_index}.attention"
            self.cache_specs_static = getattr(self.attention, "cache_spec_static", False) is True
            # A tuple avoids registering a second module alias and preserves
            # the reference through deepcopy's existing module memo.
            self._cache_source = (self.attention,)
            declaration = getattr(self.attention, "cache_spec", None)
            self._cache_declaration = module_binding(declaration)
            self._cache_identity = self.cache_key
            self._cache_specs = (declaration(self.cache_key),) if self.cache_specs_static else None

        def _check_cache_declaration(self):
            declaration = getattr(self.attention, "cache_spec", None)
            if (self.attention is not self._cache_source[0] or self.cache_key != self._cache_identity
                    or not binding_matches(declaration, *self._cache_declaration)):
                raise RuntimeError("Static block cache declaration changed; rebuild the model")

        def cache_specs(self):
            if self.cache_specs_static:
                self._check_cache_declaration()
                return self._cache_specs
            declaration = getattr(self.attention, "cache_spec", None)
            if not callable(declaration):
                raise ValueError("This Attention does not declare an explicit KV cache interface")
            return (declaration(self.cache_key),)

        def forward(self, hidden, *, positions=None, cache=None):
            if cache is None:
                attended = self.attention(self.attention_norm(hidden))
            else:
                if self.cache_specs_static:
                    self._check_cache_declaration()
                    expected, = self._cache_specs
                else:
                    expected, = self.cache_specs()
                view = cache[self.cache_key]
                if view.spec != expected:
                    raise ValueError("Attention computation state differs from the block declaration")
                attended = self.attention(self.attention_norm(hidden), positions=positions, cache=view)
            hidden = hidden + self.residual_dropout(attended)
            return hidden + self.residual_dropout(self.mlp(self.mlp_norm(hidden)))

        def execution_parts(self):
            # Splitting this owned implementation bypasses the parent call.
            # Hooks or a replacement forward require a matching custom split.
            if (self._forward_pre_hooks or self._forward_hooks
                    or self._backward_pre_hooks or self._backward_hooks
                    or self.__dict__.get("forward") is not None
                    or type(self).forward is not original_forward):
                raise ValueError("A customized block forward requires its own execution_parts declaration")
            parts = []
            for name, norm_name, operation_name in (
                ("attention", "attention_norm", "attention"), ("ffn", "mlp_norm", "mlp"),
            ):
                view = ResidualPart(getattr(self, norm_name), getattr(self, operation_name),
                                    self.residual_dropout, self.training)
                roots = {"norm": norm_name, "operation": operation_name,
                         "residual_dropout": "residual_dropout"}
                paths = {}
                for path, _ in view.named_parameters(remove_duplicate=False):
                    child, _, suffix = path.partition(".")
                    paths[path] = roots[child] + ("." + suffix if suffix else "")
                parts.append(ExecutionPart(name, view, paths))
            return tuple(parts)

    original_forward = GPTBlock.forward
    module = GPTBlock()
    return declare_composed_forward_rng(
        module, (module.attention_norm, module.attention, module.mlp_norm, module.mlp),
        uses_rng=config.dropout != 0, guard_attributes=(("residual_dropout", "p"),),
    )


def build_sequential_gpt(builder: GPTBuilder, *, split_blocks: bool = False) -> Any:
    """Default Tensor chain, with its execution partition declared explicitly.

    Custom model factories may implement richer internal state and cross-layer
    reuse. Only declare execution_blocks when sequentially calling those parts
    exactly reproduces forward; otherwise the pure training adapter treats the
    whole model as one unit. ``split_blocks=True`` uses each block's explicit
    ``execution_parts()`` declaration, allowing residual stages to have separate
    execution/communication boundaries while preserving the model's module tree.
    The default block declares attention and FFN residual stages. Custom blocks
    must supply their own mathematically equivalent declaration.
    """
    return _build_gpt_sequence(builder, split_blocks=split_blocks)


def build_pipeline_gpt(builder: GPTBuilder, *, layout: PipelineLayout, rank: int) -> Any:
    """Build only the declared local chunk of the sequential GPT computation.

    ``layout.chunks`` uses canonical ``embedding``, ``blocks.N`` and ``head``
    identifiers in execution order. Every pipeline path must cover that complete
    sequence exactly once. This factory supplies model computation and local
    cache geometry only; callers own stage scheduling, communication and state.
    The initial stage form has one chunk and at least one complete block per rank.
    """
    if not isinstance(layout, PipelineLayout):
        raise TypeError("Pipeline GPT requires an explicit PipelineLayout")
    if layout.virtual_chunks != 1 or not layout.chunks:
        raise ValueError("Pipeline GPT requires one explicit chunk per rank")
    if builder._block_factory is not build_transformer_block:
        raise ValueError("Pipeline GPT currently requires the default transformer block factory")
    if any(not isinstance(getattr(choices, kind), str)
           for choices in (builder.components, *builder.layer_components)
           for kind in ("embedding", "attention", "mlp", "norm", "head")):
        raise ValueError("Pipeline GPT currently requires registered component names, not custom factories")
    expected = ("embedding", *(f"blocks.{index}" for index in range(builder.config.num_layers)), "head")
    for path in layout.topology.pipeline_paths:
        declared = tuple(name for member in path.ranks for name in layout.chunks[member][0])
        if declared != expected:
            raise ValueError("Pipeline chunks must cover embedding, all blocks and head exactly in order")
        if any(not any(name.startswith("blocks.") for name in layout.chunks[member][0]) for member in path.ranks):
            raise ValueError("Every pipeline stage must own at least one GPT block")
    stage = layout.topology.stage_of(rank)
    return _build_gpt_sequence(builder, split_blocks=False, pipeline=(layout, rank, stage))


def _build_gpt_sequence(builder: GPTBuilder, *, split_blocks: bool, pipeline=None) -> Any:
    from torch import nn

    if type(split_blocks) is not bool:
        raise TypeError("split_blocks must be a bool")
    if pipeline is None:
        indices = tuple(range(builder.config.num_layers))
        first = last = True
    else:
        layout, rank, stage = pipeline
        ids = layout.chunks[rank][0]
        indices = tuple(int(name.removeprefix("blocks.")) for name in ids if name.startswith("blocks."))
        first, last = stage == 0, stage == layout.physical_stages - 1

    def local_blocks(module):
        return module.blocks if pipeline is None else module.blocks.values()

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = builder.config
            self.components = builder.components
            self.layer_components = builder.layer_components
            if pipeline is not None:
                self.pipeline_layout, self.pipeline_rank, self.pipeline_stage = pipeline
                self.pipeline_default_blocks = builder._block_factory is build_transformer_block
            if first:
                self.embedding = builder.component("embedding")
            self.blocks = (nn.ModuleList(builder.block(index) for index in indices) if pipeline is None else
                           nn.ModuleDict({str(index): builder.block(index) for index in indices}))
            if last:
                self.head = nn.Sequential(OrderedDict((
                    ("norm", builder.component("norm")), ("projection", builder.component("head")),
                )))
                declare_composed_forward_rng(self.head, (self.head.norm, self.head.projection))
            self._cache_blocks = tuple(local_blocks(self))
            self._cache_block_declarations = tuple(module_binding(getattr(block, "cache_specs", None))
                                                   for block in self._cache_blocks)
            self.cache_specs_static = all(getattr(block, "cache_specs_static", False) is True
                                          for block in self._cache_blocks)
            self._cache_specs = self._collect_cache_specs() if self.cache_specs_static else None
            self._cache_keys = (frozenset(spec.key for spec in self._cache_specs)
                                if self.cache_specs_static else None)

        def _check_cache_blocks(self):
            if len(self.blocks) != len(self._cache_blocks) or any(
                    current is not saved for current, saved in zip(local_blocks(self), self._cache_blocks)):
                raise RuntimeError("Static model cache composition changed; rebuild the model")
            for block, expected in zip(self._cache_blocks, self._cache_block_declarations):
                declaration = getattr(block, "cache_specs", None)
                if not binding_matches(declaration, *expected):
                    raise RuntimeError("Static block cache provider changed; rebuild the model")

        def cache_specs(self):
            if self.cache_specs_static:
                self._check_cache_blocks()
                for block in self._cache_blocks:
                    guard = getattr(block, "_check_cache_declaration", None)
                    if callable(guard):
                        guard()
                return self._cache_specs
            return self._collect_cache_specs()

        def _collect_cache_specs(self):
            specs = {}
            for block in local_blocks(self):
                declaration = getattr(block, "cache_specs", None)
                if not callable(declaration):
                    raise ValueError("Cached GPT execution requires an explicit cache_specs declaration on each block")
                for spec in declaration():
                    if not isinstance(spec, KVCacheSpec):
                        raise TypeError("Block cache_specs must contain KVCacheSpec values")
                    if spec.key in specs and specs[spec.key] != spec:
                        raise ValueError("Shared cache keys require identical state specifications")
                    specs[spec.key] = spec
            return tuple(specs.values())

        def forward(self, tokens, *, positions=None, cache=None):
            if pipeline is not None:
                if (tokens.ndim != (2 if first else 3)
                        or not first and tokens.shape[-1] != self.config.hidden_size):
                    raise ValueError("Pipeline GPT input must match its declared token or hidden-state boundary")
            if cache is not None:
                import torch

                if self.training or torch.is_grad_enabled():
                    raise RuntimeError("Cached GPT execution requires eval and no_grad or inference_mode")
                if self.cache_specs_static:
                    self._check_cache_blocks()
                    specs, keys = self._cache_specs, self._cache_keys
                else:
                    specs = self.cache_specs()
                    keys = frozenset(spec.key for spec in specs)
                if not isinstance(cache, Mapping) or cache.keys() != keys:
                    raise ValueError("Cache mapping must cover exactly the model's declared states")
                if positions is None:
                    raise ValueError("Cached GPT execution requires explicit positions")
                for spec in specs:
                    view = cache[spec.key]
                    if view.spec != spec:
                        raise ValueError("Computation state differs from the model declaration")
                    state_positions = view.positions
                    if (not isinstance(positions, torch.Tensor) or positions.shape != tokens.shape[:2]
                            or positions.dtype != state_positions.dtype or positions.device != state_positions.device
                            or positions is not state_positions and not torch.equal(positions, state_positions)):
                        raise ValueError("Model positions must match the explicit state positions")
            hidden = ((self.embedding(tokens) if positions is None else self.embedding(tokens, position_ids=positions))
                      if first else tokens)
            for block in local_blocks(self):
                hidden = block(hidden) if cache is None else block(hidden, positions=positions, cache=cache)
            return self.head(hidden) if last else hidden

        def execution_blocks(self):
            if split_blocks:
                parts = [("embedding", self.embedding)]
                for index, block in enumerate(self.blocks):
                    declaration = getattr(block, "execution_parts", None)
                    if not callable(declaration):
                        raise ValueError("Split blocks require an explicit execution_parts declaration")
                    declared = tuple(declaration())
                    if not declared or any(not isinstance(part, ExecutionPart) for part in declared):
                        raise ValueError("execution_parts must return one or more ExecutionPart values")
                    prefix = f"blocks.{index}."
                    parts.extend(ExecutionPart(prefix + part.id, part.module,
                                               {name: prefix + path
                                                for name, path in part.parameter_paths.items()})
                                 for part in declared)
                parts.append(("head", self.head))
                return tuple(parts)
            blocks = enumerate(self.blocks) if pipeline is None else self.blocks.items()
            return (*((("embedding", self.embedding),) if first else ()),
                    *((f"blocks.{index}", block) for index, block in blocks),
                    *((("head", self.head),) if last else ()))

    module = GPT()
    declare_composed_forward_rng(
        module, (*((module.embedding,) if first else ()), *local_blocks(module), *((module.head,) if last else ())))
    # This declaration covers the complete sequential eval calculation. Its
    # cached attention receives an already planned native operation. Custom
    # factories and communicating blocks require their own capture contract.
    # Retain the construction-time implementation proof: a later RNG
    # declaration for a replacement forward cannot authorize model replay.
    if (pipeline is None and module._tierweave_forward_rng is not None
            and builder._block_factory is build_transformer_block
            and builder.components.embedding == "learned" and builder.components.head == "linear"
            and builder.components.norm in ("rms_norm", "torch_rms_norm")
            and all(choice.attention in ("auto", "flashinfer") and choice.norm in ("rms_norm", "torch_rms_norm")
                    and choice.mlp in ("gelu", "swiglu") for choice in builder.layer_components)):
        checks = (("", "_check_cache_blocks", GPT._check_cache_blocks), *(
            (f"blocks.{index}", "_check_cache_declaration", type(block)._check_cache_declaration)
            for index, block in enumerate(module.blocks)))
        module.paged_decode_graph = PagedDecodeGraph(module._tierweave_forward_rng, checks)
    return module


def build_gpt(
    config: GPTConfig, components: GPTComponents | None = None, *,
    block_factory: BlockFactory | None = None, model_factory: ModelFactory | None = None,
    layer_components: Sequence[GPTComponents] | None = None,
) -> Any:
    """Construct a model, using ordinary callables for block/model composition.

    The default maps token IDs [B,T] to logits [B,T,V] through RMSNorm pre-norm
    blocks and a normalized linear head. A custom block factory takes
    (builder, layer_index); a custom model factory takes (builder). Factories can
    close over external-library settings or explicit parallel group handles.
    No distributed state, training adapter or kernel library is inferred here.
    """
    block_factory = build_transformer_block if block_factory is None else block_factory
    model_factory = build_sequential_gpt if model_factory is None else model_factory
    if not callable(model_factory):
        raise TypeError("model_factory must be callable")
    builder = GPTBuilder(config, GPTComponents() if components is None else components, block_factory,
                         layer_components=layer_components)
    model = model_factory(builder)
    builder._modules(model, "model")
    return model


__all__ = ("build_gpt", "build_transformer_block", "build_sequential_gpt", "build_pipeline_gpt",
           "component_builder", "PagedDecodeGraph")
