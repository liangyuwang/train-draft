"""Block placement and evaluation for data- and model-parallel nanoGPT pipelines."""
from __future__ import annotations

from dataclasses import replace

from examples.model.nanogpt import decoder_pipeline_layout


def stage_layout(model, config, topology, calls):
    parallel = config.parallel
    if model.tie_weights:
        raise ValueError("Cross-stage tied embeddings require synchronization; use an explicitly untied model for PP")
    if parallel.virtual_chunks > 1 and (parallel.pp == 1 or config.microbatches % parallel.pp):
        raise ValueError("Interleaved training requires pp > 1 and microbatches divisible by pp")
    layout = decoder_pipeline_layout(topology, model.n_layer, parallel.virtual_chunks)
    # Split attention/FFN adapters can have separate communication groups.
    # Preserve their invocation IDs inside each complete decoder block.
    chunks = tuple(tuple(tuple(call.id for part in chunk for call in calls
                               if call.id == part or call.id.startswith(part + ".")) for chunk in row)
                   for row in layout.chunks)
    return replace(layout, chunks=chunks)


def pipeline_forward(session, local_tokens, run_block):
    """Run one evaluation microbatch. Only the last stage returns logits."""
    import torch
    import torch.distributed as dist

    store, layout = session.store, session.pipeline_layout
    path = layout.topology.path_for_rank(store.rank)
    group = session.engine.communicator.groups.handles[path.group]
    calls = {call.id: call.block for call in session.calls}
    boundary = session.engine.pipeline.boundaries[0]
    for stage, names in layout.chunks_for_rank(store.rank).items():
        if stage == 0:
            hidden = local_tokens.to(store.device)
        else:
            previous = path.ranks[(stage - 1) % layout.physical_stages]
            hidden = torch.empty(boundary.shape, device=store.device, dtype=getattr(torch, boundary.dtype))
            dist.recv(hidden, src=previous, group=group)
        for name in names:
            hidden = run_block(calls[name], hidden)
        if stage + 1 == layout.logical_stages:
            return hidden
        following = path.ranks[(stage + 1) % layout.physical_stages]
        dist.send(hidden.contiguous(), dst=following, group=group)
    return None


def evaluate_pipeline(session, dataset, config, generator, *, control_group=None):
    """Evaluate the committed generation along each PP path, including virtual chunks."""
    import torch
    import torch.distributed as dist
    from .session import causal_loss_sum

    store = session.store
    def forward(block, hidden):
        with store.weights.export_weights(block.parameter_keys, session.engine.version) as weights:
            bound = {alias: weights[key].to(store.device) for alias, key in block.parameter_names.items()}
            return torch.func.functional_call(block.module, bound, (hidden,), strict=True)

    totals = torch.zeros(2, dtype=torch.float64)
    with torch.no_grad():
        session.model.eval()
        try:
            for index, split in enumerate(("train", "val")):
                for _ in range(config.eval_batches):
                    tokens, labels = session.local_batch(*dataset.batch(split, config.batch_size, generator))
                    logits = pipeline_forward(session, tokens, forward)
                    if logits is not None:
                        totals[index] += float(causal_loss_sum(logits, labels.to(store.device)))
        finally:
            session.model.train()
    dist.all_reduce(totals, group=control_group)
    totals /= session.loss_replication * config.parallel.dp * config.eval_batches * config.batch_size * dataset.block_size
    return dict(zip(("train", "val"), totals.tolist()))
