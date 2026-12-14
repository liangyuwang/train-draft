"""Alternate rollout and optimization on the same ranks at a synchronous barrier."""
from itertools import count

from examples.inference.parallel import replica_target
from .rollout import sample_rollout
from examples.weight_handoff import gather_objects


def run_colocated(trainer, placement, replica_id, adapter_factory, snapshot, config, evaluate):
    args = trainer.args
    seeds = count(args.seed + 1)
    replica_count = len(placement.replicas)
    target = replica_target(adapter_factory(), config, device=trainer.session.store.device,
                            target_participant=trainer.rank)

    def sample(published, num_prompts, seed):
        return sample_rollout(adapter_factory(), published, seed=seed, num_prompts=num_prompts,
                              group_size=args.group_size, prompt_length=args.prompt_length,
                              response_length=args.response_length, runtime=args.rollout_runtime,
                              tp_size=args.rollout_parallel.tp)

    def evaluation(published):
        batch = sample(published, args.num_prompts, args.seed) if replica_id == 0 else None
        batches = gather_objects(batch, trainer.control)
        if trainer.primary:
            evaluate(next(b for b in batches if b is not None), args, replica_count)

    for step in range(args.rounds + 1):
        published = snapshot.publish(trainer.version, target)
        if step in (0, args.rounds):
            evaluation(published)
        if step == args.rounds:
            break
        base, extra = divmod(args.num_prompts, replica_count)
        local_batch = None
        for offset in range(min(args.num_prompts, replica_count)):
            index = (step + offset) % replica_count
            seed = next(seeds)
            if replica_id == index:
                local_batch = sample(published, base + (offset < extra), seed)
        del published
        batches = gather_objects(local_batch, trainer.control)
        trainer.update([batch for batch in batches if batch is not None])
