"""Replicate a completed training generation to independent inference weight stores."""
from __future__ import annotations

from dataclasses import asdict

from tierweave.core.comparison import logical_bandwidth
from tierweave.benchmarking.groups import group_case
from tierweave.benchmarking.backends.torch import validate_device
from tierweave.core.comparison import Trial
from tierweave.inference import gpt_adapter, load_weights, weight_target
from tierweave.modeling.gpt import GPTComponents, GPTConfig, build_gpt
from tierweave.orchestration import weight_handoff
from tierweave.runtime import Residency
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore, weight_source


def handoff_case(*, hidden_size, max_staging_bytes, seed=2026, device="cpu", process_group=None):
    """Compare one full-payload budget with a smaller bound over the same weights and roles."""
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(max_staging_bytes) is not int or max_staging_bytes < 4:
        raise ValueError("max_staging_bytes must hold at least one FP32 element")
    config = GPTConfig(vocab_size=64, hidden_size=hidden_size, num_heads=4, num_layers=1, max_seq_len=8)

    def prepare(name, group, target, rank, size, precision, seed):
        import torch
        import torch.distributed as dist

        if torch.get_default_dtype() != torch.float32:
            raise ValueError("The handoff comparison requires FP32 initialization")
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            model = build_gpt(config, GPTComponents(attention="sdpa")).eval()
        values = {key: tensor.detach() for key, tensor in model.named_parameters()}
        payload = sum(value.nbytes for value in values.values())
        total = payload * (size - 1)
        if max_staging_bytes >= payload:
            return "Choose a bounded staging budget smaller than one complete model"
        sending = rank == 0
        if not sending:
            keys = {key: f"serve/{key}" for key in values}
            adapter = gpt_adapter(model, parameter_names=keys)

        def read(store, version):
            store.require_version(version)
            with store.export_weights(keys.values(), version) as tensors:
                return {key: tensors[physical].clone() for key, physical in keys.items()}

        if precision is not None:
            if sending:
                return Trial(dict, formula=dict)
            # Independent local loading exercises the receiver's physical key mapping.
            loaded = load_weights(adapter, values)
            return Trial(lambda: read(loaded, 0), formula=lambda: values)

        budget = total if name == "full" else max_staging_bytes
        metadata = dict(payload_bytes=payload, target_count=size - 1, total_payload_bytes=total,
                        max_staging_bytes=budget, previous_version=0, published_version=1)
        trainer = None
        if sending:
            trainer = ParameterStore(target, rank=dist.get_rank())
            try:
                for key, tensor in values.items():
                    spec = ParameterSpec(key, owner_rank=trainer.rank, dtype="float32", residency=Residency.STREAMED,
                                         gradient_residency="cpu", optimizer=OptimizerConfig(kind="adamw"))
                    trainer.register(spec, torch.zeros_like(tensor))
                endpoint = weight_source(trainer, participant=rank)
            except BaseException:
                trainer.close()
                raise
        else:
            endpoint = weight_target(adapter, device=target, target_participant=rank - 1)

        link = previous = None

        def start():
            nonlocal link, previous
            link = weight_handoff.bind(group=group, endpoint=endpoint, max_staging_bytes=budget)
            if sending:
                link.publish(version=0)
                for key, tensor in values.items():
                    trainer.weights.prepare_publication(key, tensor, 1)
                    trainer.weights.commit_local_publication(key, 1)
            else:
                previous = link.receive()
            metadata["staging_bytes"] = link.staging_bytes
            if not 0 < link.staging_bytes <= budget:
                raise ValueError("Handoff staging exceeds its budget")

        def run():
            return link.publish(version=1) if sending else link.receive()

        def observe(publication):
            if sending:
                trainer.weights.require_version(1)
                trainer.weights.require_drained()
                return {}
            if (previous.version != 0 or publication.version != 1 or publication.store is previous.store
                    or publication.store.rank != dist.get_rank()):
                raise ValueError("Expected a fresh version-one inference store on this rank")
            if any(tensor.count_nonzero().item() for tensor in read(previous.store, 0).values()):
                raise ValueError("Handoff changed the previous inference generation")
            return read(publication.store, 1)

        return Trial(run, start=start, observe=observe, close=trainer.close if sending else lambda: None,
                     metrics=(logical_bandwidth(total, "One full FP32 model per inference receiver"),),
                     metadata=metadata, resource_bytes=lambda _: {
                         "observed": {"staging": link.staging_bytes},
                         "declared": {"communication.logical_payload": total if sending else payload}})

    return group_case(operation="inference.weight_handoff", baseline="full", candidates=("bounded",),
                      seed=seed, device=device, reference_dtype="float32", performance_baseline="full",
                      process_group=process_group, prepare=prepare, conditions={
                          "model": asdict(config), "dtype": "float32", "max_staging_bytes": max_staging_bytes,
                          "roles": "group rank zero sends one complete replica to every other rank"},
                      timing_scope="publish version one through receipt and commit on every inference rank")


def register_handoff(registry):
    def build(point, *, seed, device):
        return handoff_case(**point.definition.parameters, seed=seed, device=device)

    def validate(point):
        spec = point.definition
        if set(spec.parameters) != {"hidden_size", "max_staging_bytes"}:
            raise ValueError("Expected hidden_size and max_staging_bytes")
        if spec.variable is not None or spec.baseline != "full" or spec.candidates != ("bounded",):
            raise ValueError("Weight handoff requires full and bounded staging budgets")
        build(point, device="cpu", seed=0)

    registry.register("inference.weight_handoff", build, validate=validate, candidates=("bounded",), distributed=True)
