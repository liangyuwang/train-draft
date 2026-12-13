"""Train on the first available complete rollout from independent replicas."""
from itertools import count
import json


def run_async(pool, trainer, args):
    """Keep one batch in flight per replica and drain outstanding work at shutdown."""
    seeds = count(args.seed + 1)

    def dispatch(replica):
        if pool.versions[replica] != trainer.version:
            pool.refresh(replica)
        pool.submit(replica, seed=next(seeds), num_prompts=args.num_prompts)

    for replica in range(pool.size):
        dispatch(replica)

    completed = 0
    while completed < args.rounds:
        replica, batch = pool.receive()
        lag = trainer.version - batch.version
        if lag > args.max_staleness:
            if trainer.primary:
                print(json.dumps(dict(event="async_discard", replica=replica, behavior_version=batch.version,
                                      trainer_version=trainer.version, policy_lag=lag)), flush=True)
            dispatch(replica)
            continue

        completed += 1
        more = completed < args.rounds
        # Dispatch before the update whenever the new sample could still pass
        # admission afterwards. Only the returning replica participates in a refresh.
        overlap = args.policy_epochs <= args.max_staleness
        if more and overlap:
            dispatch(replica)
        trainer.update(batch, replica=replica)
        if more and not overlap:
            dispatch(replica)

    # The last accepted replica was not reissued. The other replicas may
    # still be generating, or waiting to send their one bounded result.
    for _ in range(pool.size - 1):
        pool.receive()
