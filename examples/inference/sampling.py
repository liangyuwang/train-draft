"""Sample fixed-length continuations collectively on one nanoGPT inference replica."""
from contextlib import contextmanager

from tierweave.inference import GenerationRows


def log_probs(logits, temperature):
    scaled = logits.float()
    if temperature < 1:
        # Center before sharpening so positive logits cannot overflow the division.
        scaled = scaled - scaled.detach().amax(-1, keepdim=True)
    return (scaled / temperature).log_softmax(-1)


@contextmanager
def cached_sequences(engine, count):
    ids = []
    try:
        for row in range(count):
            seq = str(row)
            engine.create(seq)
            ids.append(seq)
        yield ids
    except BaseException:
        for seq in ids:
            try:
                engine.release(seq)
            except Exception:
                # A failed drain may quarantine all subsequent releases.
                break
        raise
    else:
        for seq in ids:
            engine.release(seq)


def sample_responses(engine, prompts, response_length, temperature, generator, *, prefill_chunk_size=None,
                     samples_per_prompt=None):
    """Prefill each input once and return its independent continuations in prompt order on the leader."""
    import torch
    import torch.distributed as dist

    parallel = engine.parallel
    wire_device = (engine.device if parallel is not None and dist.get_backend(parallel.process_group) == "nccl"
                   else torch.device("cpu"))
    chunk = prefill_chunk_size or prompts.shape[1]
    counts = (1,) * len(prompts) if samples_per_prompt is None else samples_per_prompt
    if len(counts) != len(prompts) or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("samples_per_prompt requires one positive count per prompt")
    count = sum(counts)
    owners = [row for row, copies in enumerate(counts) for _ in range(copies)] if count > len(prompts) else None
    actions, behavior = [], []
    with cached_sequences(engine, len(prompts)) as live:
        parents = tuple(live)
        parts = prompts.split(chunk, dim=1)
        for part in parts[:-1]:
            engine.generation_step(parents, part, phase="prefill", rows=GenerationRows())
        _, scores = engine.generation_step(parents, parts[-1], phase="prefill",
                                           rows=GenerationRows(sample=tuple(range(len(parents)))))
        ids = []
        for parent, copies in zip(parents, counts):
            ids.append(parent)
            if response_length > 1 and copies > 1:
                children = tuple(f"{parent}/{i}" for i in range(1, copies))
                engine.fork(parent, children)
                live.extend(children)
                ids.extend(children)
        rows = GenerationRows(sample=tuple(range(count)))
        for step in range(response_length):
            if step:
                _, scores = engine.generation_step(ids, tokens, phase="decode", rows=rows)
            tokens = torch.empty((count, 1), dtype=torch.long)
            error = None
            if scores is not None:
                try:
                    if not torch.isfinite(scores).all():
                        raise ValueError("Cannot sample a response from nonfinite scores")
                    distribution = log_probs(scores, temperature)
                    if not step and owners is not None:
                        distribution = distribution[owners]
                    torch.multinomial(distribution.exp(), 1, generator=generator, out=tokens)
                    actions.append(tokens)
                    behavior.append(distribution.gather(-1, tokens))
                except BaseException as cause:
                    error = cause
                    tokens.fill_(-1)
            if parallel is not None:
                wire = tokens.to(wire_device)
                dist.broadcast(wire, src=parallel.group.ranks[0], group=parallel.process_group)
                tokens = wire.cpu()
            if (tokens < 0).any():
                message = [f"{type(error).__name__}: {error}" if error is not None else None]
                if parallel is not None:
                    dist.broadcast_object_list(message, src=parallel.group.ranks[0],
                                               group=parallel.process_group, device=wire_device)
                if error is not None:
                    raise error
                raise RuntimeError(f"Sampling failed on the replica leader: {message[0]}")
    if actions:
        prefix = prompts if owners is None else prompts[owners]
        return torch.cat([prefix, *actions], dim=1), torch.cat(behavior, dim=1)
    return None
