"""Rank-zero GRPO scheduling with one rollout phase per policy update."""
from __future__ import annotations

from itertools import count


def run_phased(pool, trainer, args):
    """Train on P complete prompt groups per round, carrying at most one across a boundary."""
    seeds = count(args.seed + 1)
    carry = None
    for phase in range(args.rounds):
        for replica, version in enumerate(pool.versions):
            if version != trainer.version:
                pool.refresh(replica)

        batch = [] if carry is None else [carry]
        needed = args.num_prompts - len(batch)
        overlap = (args.mode == "semi-async" and args.num_prompts > 1 and phase + 1 < args.rounds
                   and args.max_staleness >= args.policy_epochs)
        base, extra = divmod(needed + int(overlap), pool.size)
        active, last_groups = [], {}
        for offset in range(min(needed + int(overlap), pool.size)):
            replica = (phase + offset) % pool.size
            groups = base + (offset < extra)
            seed = next(seeds)
            if overlap and groups > 1:
                # Split this replica's last group into its own job. A late big
                # result can never push a partial or surplus batch into training.
                groups -= 1
                last_groups[replica] = next(seeds)
            pool.submit(replica, seed=seed, num_prompts=groups)
            active.append(replica)

        if not overlap:
            batch.extend(pool.receive(replica)[1] for replica in active)
            trainer.update(batch)
            carry = None
            continue

        while needed > 0:
            replica, rollout = pool.receive()
            batch.append(rollout)
            needed -= len(rollout.prompts)
            if replica in last_groups:
                pool.submit(replica, seed=last_groups.pop(replica), num_prompts=1)
        # Exactly one group from this phase remains outstanding. It runs on
        # its frozen behavior policy during the update. Drain it before any
        # replica switches weights or starts a new round.
        try:
            trainer.update(batch)
        finally:
            _, carry = pool.receive()
