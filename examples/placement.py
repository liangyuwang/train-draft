"""Rank ownership and model-parallel layouts for training and inference roles."""
from contextlib import contextmanager
from dataclasses import dataclass, replace

from examples.inference.parallel import replica_width, validate_inference_parallel
from examples.parallel import ParallelConfig
from examples.training.config import TrainConfig
from examples.training.distribution import sequence_partition, training_topology


@dataclass(frozen=True)
class StudentPlacement:
    trainers: tuple[int, ...]
    replicas: tuple[tuple[int, ...], ...]
    training: TrainConfig
    inference: ParallelConfig
    inference_dtype: str
    colocated: bool


@contextmanager
def local_phase(operation, world, *, control_group=None):
    """Report a local failure before peers enter the next data collective."""
    from examples.training.session import propagate_error

    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    propagate_error(error, world_size=world, control_group=control_group, operation=operation)


def rank_list(values, world):
    if not isinstance(values, list) or not values or any(type(r) is not int or not 0 <= r < world for r in values):
        raise ValueError("Role ranks must be a nonempty list of valid global ranks")
    if sorted(set(values)) != values:
        raise ValueError("Role ranks must be unique and in ascending global order")
    return tuple(values)


def colocated_student(trainers, rollout):
    if set(trainers) & set(rollout) and trainers != rollout:
        raise ValueError("Partially overlapping trainer and rollout ranks are unsupported")
    return trainers == rollout


def training_layout(training, model, trainers, *, input_length, samples):
    if len(trainers) > 1 and trainers != tuple(range(len(trainers))):
        raise ValueError("Distributed training requires a contiguous trainer prefix starting at rank zero")

    actor = training.parallel or ParallelConfig(dp=len(trainers))
    training_topology(actor)
    if actor.ep > 1 and (not model.num_experts or model.num_experts % actor.ep):
        raise ValueError("Training EP requires a uniformly partitionable MoE model")
    if len(trainers) != actor.dp * actor.tp * actor.cp * actor.pp or model.n_head % actor.tp:
        raise ValueError("Trainer ranks must match dp * tp * cp * pp and attention heads must divide across TP")
    degree, _ = sequence_partition(actor, 0)
    if input_length % degree:
        raise ValueError("The causal input length must divide evenly across trainer sequence ranks")
    if samples < actor.dp * training.microbatches:
        raise ValueError("Each trainer DP replica needs a response per microbatch")
    if actor.pp > 1:
        if model.n_layer < actor.pp * actor.virtual_chunks:
            raise ValueError("Pipeline training requires one model layer per physical and virtual stage")
        if model.tie_weights:
            raise ValueError("Pipeline training requires an untied embedding and head")
        if samples % (actor.dp * training.microbatches):
            raise ValueError("Pipeline training requires equal-sized microbatches on every DP replica")
    if actor.virtual_chunks > 1 and (actor.pp < 2 or training.microbatches % actor.pp):
        raise ValueError("Interleaved pipeline training requires pp > 1 and microbatches divisible by pp")
    return replace(training, parallel=actor)


def inference_replicas(parallel, model, ranks):
    validate_inference_parallel(parallel, model)
    width = replica_width(parallel)
    if width * parallel.dp != len(ranks):
        raise ValueError("Inference ranks must match dp times the replica width")
    return tuple(ranks[i:i + width] for i in range(0, len(ranks), width))


def training_groups(placement, device):
    """Every world rank participates in subgroup creation, including rollout-only ranks."""
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups

    ranks = placement.trainers
    if len(ranks) == 1:
        return None, None
    topology = training_topology(placement.training.parallel)
    backend = "nccl" if device.type == "cuda" else "gloo"
    parent = dist.new_group(list(ranks), backend=backend)
    control = parent if backend == "gloo" else dist.new_group(list(ranks), backend="gloo")
    communicator = None
    if dist.get_rank() in ranks:
        communicator = Communicator(ProcessGroups.create(topology, backend=backend, parent_group=parent))
    return communicator, control
