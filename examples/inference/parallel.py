"""Construct one dense, tensor/expert-parallel or pipeline nanoGPT replica."""
from dataclasses import replace
from functools import partial

from examples.model.nanogpt import build_model, decoder_pipeline_layout
from examples.parallel import ParallelConfig
from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath
from tierweave.inference import gpt_adapter, gpt_pipeline_adapter, weight_target
from tierweave.modeling.gpt import (
    GPTComponents, build_gpt, build_pipeline_gpt, build_replicated_expert_parallel_moe,
    build_tensor_parallel_attention, tensor_parallel_gelu_mlp,
)
from tierweave.resharding import Layout


def replica_width(parallel: ParallelConfig) -> int:
    return max(parallel.tp, parallel.ep, parallel.pp)


def validate_inference_parallel(parallel: ParallelConfig, config):
    if parallel.cp != 1 or parallel.sequence_parallel or parallel.virtual_chunks != 1:
        raise ValueError("Cached inference requires cp=1, sequence_parallel=false and virtual_chunks=1")
    if parallel.pp > 1 and (parallel.tp > 1 or parallel.ep > 1):
        raise ValueError("Pipeline inference requires tp=ep=1")
    if parallel.pp > config.n_layer:
        raise ValueError("Pipeline inference requires at least one transformer layer per stage")
    if parallel.tp > 1 and parallel.ep > 1 and parallel.tp != parallel.ep:
        raise ValueError("Combined TP and EP must share a group of the same size")
    if config.n_head % parallel.tp:
        raise ValueError("Attention heads must divide evenly across TP ranks")
    if parallel.ep > 1 and (not config.num_experts or config.num_experts % parallel.ep):
        raise ValueError("EP requires a MoE model with num_experts divisible by ep")
    if parallel.pp > 1 and config.num_experts:
        raise ValueError("The pipeline model factory supports the dense nanoGPT blocks")


def _pipeline(config, group, process_group, dtype):
    import torch.distributed as dist

    width = group.size
    logical = GroupSpec("pipeline", "pp", tuple(range(width)))
    topology = ParallelTopology(GroupRegistry(width, (logical,)), (PipelinePath(logical.ranks, logical.name),))
    layout = decoder_pipeline_layout(topology, config.n_layer)
    factory = partial(build_pipeline_gpt, layout=layout, rank=dist.get_rank(process_group))
    stage = build_gpt(config.to_gpt_config(), GPTComponents(attention="sdpa", norm="rms_norm", mlp="gelu"),
                      model_factory=factory).eval()
    return gpt_pipeline_adapter(stage, process_group=process_group, group=group, dtype=dtype)


def replica_factory(config, parallel, ranks, device, dtype):
    """All world ranks create inference subgroups in the same order."""
    import torch
    import torch.distributed as dist

    backend = "nccl" if device.type == "cuda" else "gloo"
    group = dist.new_group(list(ranks), backend=backend) if len(ranks) > 1 else None
    return partial(replica_adapter, config, parallel, ranks=ranks, process_group=group,
                   dtype=getattr(torch, dtype))


def replica_adapter(config, parallel: ParallelConfig, *, ranks, process_group, dtype=None, output_vocab_size=None):
    """Build this rank's meta template. All members pass the same ordered global ranks.

    A smaller output_vocab_size binds the matching prefix of both embedding
    and output tables. The weight source must supply that same prefix.
    """
    import torch

    validate_inference_parallel(parallel, config)
    width = replica_width(parallel)
    ranks = tuple(ranks)
    if len(ranks) != width or (width > 1 and process_group is None):
        raise ValueError("Replica rank count and process group must match the configured parallel degree")
    dtype = torch.float32 if dtype is None else dtype
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Inference dtype must be float32, float16 or bfloat16")
    size = config.vocab_size if output_vocab_size is None else output_vocab_size
    if type(size) is not int or not 1 <= size <= config.vocab_size:
        raise ValueError("Tokenizer/output vocabulary must fit the model vocabulary")
    # Evaluation disables dropout. The native TP factory also certifies dropout=0 at construction.
    config = replace(config, dropout=0., vocab_size=size)
    group = GroupSpec(f"replica-{ranks[0]}", "pp" if parallel.pp > 1 else "tensor", ranks)
    with torch.device("meta"):
        if parallel.pp > 1:
            return _pipeline(config, group, process_group, dtype)
        components = {}
        if parallel.tp > 1:
            components["attention"] = partial(build_tensor_parallel_attention, group=group,
                                              process_group=process_group, sequence_parallel=False)
            if not config.num_experts:
                components["mlp"] = partial(tensor_parallel_gelu_mlp, group=group, process_group=process_group)
        if parallel.ep > 1:
            components["mlp"] = partial(build_replicated_expert_parallel_moe, group=group, process_group=process_group,
                                        num_experts=config.num_experts, top_k=config.top_k)
        model = build_model(config, **components).eval()
    return gpt_adapter(model, dtype=dtype, guard_attributes=(("", "gpt_config"),))


def replica_target(adapter, config, *, device, target_participant=None):
    """Map a pipeline's separate final-stage head to its immutable tied embedding source."""
    target = weight_target(adapter, device=device, target_participant=target_participant)
    if not (config.tie_weights and adapter.parallel and adapter.parallel.pipeline and
            "head.projection.weight" in adapter.parameters):
        return target
    return replace(target, layout=Layout(tuple(
        replace(tensor, id=("weight", "embedding.token.weight")) if tensor.id == ("weight", "head.projection.weight")
        else tensor for tensor in target.layout.tensors)))
