"""Resolve student training, student rollout and frozen teacher placements."""
from dataclasses import dataclass

from examples.parallel import ParallelConfig
from examples.placement import StudentPlacement, colocated_student, inference_replicas, rank_list, training_layout


@dataclass(frozen=True)
class Placement(StudentPlacement):
    teachers: tuple[tuple[int, ...], ...]
    teacher_parallel: ParallelConfig
    teacher_dtype: str


def role_ranks(settings, world):
    if settings is None:
        if world > 2:
            raise ValueError("Set opd.placement for a job with more than two ranks")
        return (0,), (0,), (world - 1,)
    fields = ("trainer_ranks", "rollout_ranks", "teacher_ranks")
    if not isinstance(settings, dict) or settings.keys() != set(fields):
        raise ValueError("OPD placement requires trainer_ranks, rollout_ranks and teacher_ranks")
    trainers, rollout, teachers = (rank_list(settings[key], world) for key in fields)
    if set(trainers).union(rollout, teachers) != set(range(world)):
        raise ValueError("Placement must assign every world rank")
    return trainers, rollout, teachers


def resolve_placement(args, student_model, teacher_model, ranks):
    trainers, rollout, teachers = ranks
    colocated = colocated_student(trainers, rollout)
    length = args.prompt_length + args.response_length - 1
    training = training_layout(args.training, student_model, trainers, input_length=length, samples=args.batch_size)
    inference = args.rollout_parallel or ParallelConfig(dp=len(rollout))
    teacher_parallel = args.teacher_parallel or ParallelConfig(dp=len(teachers))
    return Placement(trainers=trainers, replicas=inference_replicas(inference, student_model, rollout),
                     training=training, inference=inference, inference_dtype=args.rollout_dtype, colocated=colocated,
                     teachers=inference_replicas(teacher_parallel, teacher_model, teachers),
                     teacher_parallel=teacher_parallel, teacher_dtype=args.teacher_dtype)
