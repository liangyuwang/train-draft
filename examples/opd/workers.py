"""Rank-local, synchronous rollout, frozen-teacher scoring and student publication."""
from contextlib import ExitStack, contextmanager

import torch
import torch.distributed as dist

from examples.inference.parallel import replica_factory, replica_target
from examples.inference.sampling import sample_responses
from examples.placement import local_phase
from examples.weight_handoff import Snapshot, bind_replicas, world_rank
from tierweave.inference import InferenceEngine
from tierweave.orchestration.weight_handoff import PublishedWeights
from tierweave.runtime.weights import Residency
from tierweave.training import weight_source

from .policy import teacher_log_probs


def _rows(batch_size, replicas):
    """Contiguous balanced slices, including empty slices when there are spare replicas."""
    size, extra = divmod(batch_size, len(replicas))
    start = 0
    for index, ranks in enumerate(replicas):
        end = start + size + (index < extra)
        yield ranks, slice(start, end)
        start = end


def _gather(replicas, outputs, local):
    rank = world_rank()
    for ranks, rows in _rows(len(outputs[0]), replicas):
        if rows.start == rows.stop:
            break
        for index, out in enumerate(outputs):
            if rank == ranks[0]:
                out[rows].copy_(local[index])
            if dist.is_initialized():
                dist.broadcast(out[rows], src=ranks[0])
    return outputs


class OPDWorkers:
    def __init__(self, placement, device, length, links, source, trainer_control):
        self.placement, self.device, self.length = placement, device, length
        self.links = {replica.leader: replica for replica in links}
        self.source, self.trainer_control = source, trainer_control
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.student = self.teacher = self.target = self.snapshot = None

    def engine(self, adapter, batch, *, num_pages, **weights):
        return InferenceEngine(adapter, device=self.device, num_pages=num_pages, page_size=self.length,
                               max_batch_size=batch, max_batch_tokens=batch * self.length, **weights)

    def publish(self, version):
        p = self.placement
        if p.colocated:
            if self.source is None:  # Teacher-only rank.
                return None
            if self.snapshot is None:
                return PublishedWeights(self.source.store, version)
            return self.snapshot.publish(version, self.target)
        result = None
        for ranks in p.replicas:
            replica = self.links.get(ranks[0])
            with local_phase("Publish student weights", self.world):
                if replica is not None:
                    if self.source is None:
                        result = replica.link.receive()
                        if result.version != version:
                            raise RuntimeError("Received a different student generation than the requested rollout")
                    else:
                        replica.link.publish(version=version)
        return result

    def sample(self, prompts, response_length, temperature, generator, version):
        with local_phase("Sample student responses", self.world):
            published = self.publish(version)
            local = None
            if self.student is not None:
                rows, adapter = self.student
                if rows.stop > rows.start:
                    batch = rows.stop - rows.start
                    with self.engine(adapter(), batch, num_pages=batch, weights=published.store,
                                     model_version=version) as engine:
                        local = sample_responses(engine, prompts[rows], response_length, temperature, generator)
        tokens = torch.empty(len(prompts), prompts.shape[1] + response_length, dtype=torch.long)
        behavior = torch.empty(len(prompts), response_length, dtype=torch.float32)
        return _gather(self.placement.replicas, (tokens, behavior), local)

    def score(self, tokens, prompt_length, temperature):
        with local_phase("Score teacher responses", self.world):
            local = None
            if self.teacher is not None:
                rows, engine = self.teacher
                local = teacher_log_probs(engine, tokens[rows], prompt_length, temperature)
        output = torch.empty(len(tokens), tokens.shape[1] - prompt_length, dtype=torch.float32)
        return _gather(self.placement.teachers, (output,), (local,))[0]

    def save(self, version, path, *, inputs=()):
        if self.source is not None:
            snapshot = self.snapshot or Snapshot(self.source, self.trainer_control)
            snapshot.save(version, path, self.placement.trainers[0], inputs=inputs)


@contextmanager
def open_workers(placement, student_model, teacher_model, device, session, trainer_control,
                 teacher_weights, batch_size, length):
    rank = world_rank()
    world = dist.get_world_size() if dist.is_initialized() else 1
    with local_phase("Student weight source", world):
        source = (weight_source(session.engine, participant=rank, parameter_shards=session.parameter_shards)
                  if session is not None else None)
    links = bind_replicas(student_model, device, placement, source)
    workers = OPDWorkers(placement, device, length, links, source, trainer_control)
    with local_phase("Student rollout target", world):
        for ranks, rows in _rows(batch_size, placement.replicas):
            if rank in ranks:
                adapter = links[0].adapter
                workers.student = rows, adapter
                if placement.colocated:
                    # A single resident student may lend its store directly until this rollout closes.
                    borrow = (len(placement.trainers) == 1 and all(
                        entry.spec.residency is Residency.RESIDENT and entry.spec.dtype == placement.inference_dtype
                        for entry in source.store.entries.values()))
                    if not borrow:
                        workers.target = replica_target(adapter(), student_model, device=device, target_participant=rank)

    if workers.target is not None:
        workers.snapshot = Snapshot(source, trainer_control)

    teacher = None
    for ranks, rows in _rows(batch_size, placement.teachers):
        factory = replica_factory(teacher_model, placement.teacher_parallel, ranks, device, placement.teacher_dtype)
        if rank in ranks and rows.stop > rows.start:
            teacher = rows, factory

    # All subgroups exist before a local checkpoint read or engine allocation can fail.
    with ExitStack() as stack:
        if teacher is not None:
            rows, factory = teacher
            adapter = factory()
            target = replica_target(adapter, teacher_model, device=device, target_participant=rank)
            engine = stack.enter_context(workers.engine(adapter, rows.stop - rows.start, num_pages=0,
                                         weight_values=teacher_weights, target_layout=target.layout,
                                         target_participant=rank))
            workers.teacher = rows, engine
        del teacher_weights
        yield workers
