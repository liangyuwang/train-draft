"""Adapt an explicitly constructed local GPT stage to forward pipeline execution."""
from __future__ import annotations

from typing import Any

from ...communication.binding import bind_communication
from ...core.communication import GroupSpec
from ...core.pipeline_layout import PipelineLayout
from ..contracts import DistributedExecution, PipelineExecution
from .functional import TorchModelAdapter
from .gpt import gpt_adapter


def gpt_pipeline_adapter(model: Any, *, process_group: Any, group: GroupSpec | None = None,
                         **options: Any) -> TorchModelAdapter:
    """Admit the local model built by ``build_pipeline_gpt``.

    The caller supplies the existing process group named by its PipelineLayout.
    An explicit group maps stages of a replica-local layout onto global ranks
    in the group's declared order.
    Each stage owns complete local blocks and cache states; TP/EP within stages,
    virtual chunks, cross-stage shared state and custom block composition are
    outside this initial forward-only pipeline contract. Ordinary GPT component
    precision, parameter and optional kernel admission is reused unchanged.
    """
    layout = getattr(model, "pipeline_layout", None)
    if not isinstance(layout, PipelineLayout) or not layout.chunks:
        raise ValueError("Pipeline adaptation requires an explicit stage-local GPT layout")
    if group is not None and not isinstance(group, GroupSpec):
        raise TypeError("Pipeline group must be a GroupSpec")
    rank, stage = model.pipeline_rank, model.pipeline_stage
    execution = PipelineExecution(layout, stage, model.config.hidden_size, None if group is None else group.ranks)
    path, = layout.topology.pipeline_paths
    if path.group is None:
        raise ValueError("Pipeline inference requires an explicit process group")
    logical_group = layout.topology.registry.resolve(path.group)
    if stage != layout.topology.stage_of(rank) or path.ranks != logical_group.ranks:
        raise ValueError("Pipeline stage order must match its native group rank order")
    group = logical_group if group is None else group
    if getattr(model, "pipeline_default_blocks", False) is not True:
        raise ValueError("Pipeline inference requires the default GPT block composition")
    selections = tuple((choice.embedding, choice.attention, choice.mlp, choice.norm, choice.head)
                       for choice in (model.components, *model.layer_components))
    if any(not isinstance(value, str) for choice in selections for value in choice):
        raise ValueError("Pipeline inference requires registered component names")
    expected = ("embedding", *(f"blocks.{index}" for index in range(model.config.num_layers)), "head")
    if tuple(name for member in path.ranks for name in layout.chunks[member][0]) != expected:
        raise ValueError("Pipeline chunks must cover the complete GPT computation exactly in order")
    ids = layout.chunks[rank][0]
    block_ids = tuple(name for name in ids if name.startswith("blocks."))
    if (not block_ids or tuple(f"blocks.{key}" for key in model.blocks) != block_ids
            or hasattr(model, "embedding") != (stage == 0)
            or hasattr(model, "head") != (stage == len(path.ranks) - 1)):
        raise ValueError("Local GPT modules differ from the declared pipeline chunk")
    specs = model.cache_specs()
    if (tuple(spec.key for spec in specs) != tuple(name + ".attention" for name in block_ids)
            or any(spec.num_heads != model.config.num_heads
                   or spec.head_dim != model.config.hidden_size // model.config.num_heads for spec in specs)):
        raise ValueError("Pipeline cache states must belong exactly to the local complete blocks")
    binding = bind_communication(process_group, group_spec=group, operations=(), global_rank=group.ranks[stage])
    if binding.local_rank != stage:
        raise ValueError("Local pipeline stage differs from the observed group rank")
    if "output_width" in options:
        raise ValueError("Pipeline output width is determined by the declared stage")
    declared_guards = tuple(options.pop("guard_attributes", ()))
    width = model.config.vocab_size if stage == len(path.ranks) - 1 else model.config.hidden_size
    adapter = gpt_adapter(model, output_width=width, guard_attributes=(
        ("", "pipeline_rank"), ("", "pipeline_stage"), ("", "pipeline_default_blocks"),
        ("", "components"), ("", "layer_components"), *declared_guards), **options)
    if adapter.parallel is not None:
        raise ValueError("Pipeline inference does not yet compose stage-local TP or EP")
    signature = repr(("gpt.pipeline.v1", model.config, selections, layout.chunks))
    schema = ("gpt.pipeline.v1", layout.chunks, selections, model.config.num_layers,
              model.config.num_heads, model.config.hidden_size // model.config.num_heads,
              tuple(sorted({spec.schema for spec in specs})), str(adapter.output_dtype), str(adapter.cache_dtype))
    adapter.parallel = DistributedExecution(group, binding.process_group, binding.local_rank, signature,
                                           schema=schema, pipeline=execution)
    return adapter


__all__ = ("gpt_pipeline_adapter",)
