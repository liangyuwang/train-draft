"""Numerical checks for sharding direct optimizer fields across a replica group."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _worker(rank, rendezvous, cases):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        group = GroupSpec("copies", "replica", (0, 1))
        topology = ParallelTopology(GroupRegistry(2, (group,)))
        for widths, master, moments in cases:
            with closing(ProcessGroups.create(topology, backend="gloo", warmup=False)) as groups:
                _compare(rank, groups, group, widths, master_location=master, moment_location=moments)
    finally:
        dist.destroy_process_group()


def _compare(rank, groups, group, widths, *, master_location, moment_location):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.runtime import Communicator, Executor, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, ParameterLayoutSpec, ParameterSpec, ParameterStore,
        StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.optimizers import RuntimeOptimizerConfig
    from tierweave.training.planning import plan_bucket_layout

    torch.manual_seed(187)
    model = nn.Sequential(*(nn.Linear(a, b, bias=False) for a, b in zip(widths, widths[1:])))
    weights = dict(model.named_parameters())
    options = dict(dtype="float32", grad_storage_dtype="float32", gradient_residency="device",
                   master_weight_residency=master_location, optimizer_state_residency=moment_location)
    params, specs, reference_groups = [], {}, []
    for i, (key, weight) in enumerate(weights.items()):
        params.append(ParameterLayoutSpec(key, tuple(weight.shape), 0, group.name, owner_rank=1,
                      ready_order=i, residency="resident", state_names=("first_moment", "second_moment"), **options))
        settings = dict(lr=.01 + .02 * i, weight_decay=.2 * i)
        optimizer = RuntimeOptimizerConfig(kind="adamw", **settings, bindings={} if i else {"lr": "first.lr"})
        specs[key] = ParameterSpec(key, optimizer=optimizer, residency=Residency.RESIDENT, **options)
        reference_groups.append(dict(params=[weight], **settings))
    reference = torch.optim.AdamW(reference_groups)
    layout = plan_bucket_layout(params, (group,), rank_stages={0: 0, 1: 0}, bucket_target_bytes=64)
    assert tuple(weights) == layout.parameter_order
    total = sum(p.numel() for p in weights.values())
    segment = (total + 1) // 2
    valid = min(segment, total - rank * segment)
    comm = Communicator(groups, implementations={group.name: {
        "reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}})
    initial = {key: value.detach().clone() for key, value in weights.items()}
    store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank, communicator=comm,
                                     optimizer_partition="sliced")
    calls = (Invocation("layers", FunctionalBlock(deepcopy(model).to("meta"), {k: k for k in weights})),)
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        executor = Executor(backend, capacities={"communication_temporary_bytes": 512})
        engine = TrainingEngine(store, calls, executor, communicator=comm,
            config=EngineConfig(check_finite=True, max_grad_norm=.05, optimizer_window=1),
            behavior=StepBehavior(runtime={"first.lr": StepField("float", .01)}))

        host_fields = 1 if master_location == "cpu" else (2 if moment_location == "cpu" else 0)
        assert engine.required_staging_bytes() == valid * host_fields * 4

        def batch(member, step, micro):
            x = torch.arange(2 * widths[0], dtype=torch.float32).view(2, -1) / 7 + member + micro + .2 * step
            return Microbatch(x, torch.full((2, widths[-1]), 1.2 - member))

        def loss(output, target):
            return (output - target).square().sum()

        submit = comm.shard_collective
        operations = []

        def observe(ctx, call, output, source):
            operations.append((call.operation, source.numel(), output.numel()))
            result = submit(ctx, call, output, source)
            # The CPU reference is synchronous. Poison even a completely idle
            # rank's segment to expose accidental padding in statistics or math.
            if call.operation == "reduce_scatter":
                output[valid:].fill_(float("nan"))
            return result

        with patch.object(comm, "shard_collective", side_effect=observe), patch.object(
                engine, "_certify_pipeline", wraps=engine._certify_pipeline) as certify:
            for step in range(2):
                reference.param_groups[0]["lr"] = rate = .01 / (step + 1)
                batches = [[batch(r, step, i) for i in range(2)] for r in group.ranks]
                reference.zero_grad(set_to_none=True)
                expected = sum(loss(model(b.input), b.target) for pair in batches for b in pair) / 4
                expected.backward()
                gradients = {key: value.grad.flatten().clone() for key, value in weights.items()}
                norm = nn.utils.clip_grad_norm_(model.parameters(), .05)
                assert norm > .05
                reference.step()
                operations.clear()
                result = engine.train_step(batches[rank], loss, loss_scale=.25, controls={"first.lr": rate},
                                           control_group=dist.group.WORLD)
                assert store.pool.active_leases == 0
                assert certify.call_count == 1 and result.version == step + 1
                assert operations == [("reduce_scatter", 2 * segment, segment),
                                      ("all_gather_into_tensor", segment, 2 * segment)]
                actual = torch.tensor(result.local_loss)
                dist.all_reduce(actual)
                torch.testing.assert_close(actual, expected.detach())
                offset = 0
                for key, weight in weights.items():
                    entry = store.entries[key]
                    torch.testing.assert_close(entry.gpu_weight, weight)
                    assert entry.version == step + 1
                    lo = max(0, rank * segment - offset)
                    hi = min(weight.numel(), (rank + 1) * segment - offset)
                    offset += weight.numel()
                    if hi <= lo:
                        assert entry.master is None and not entry.optimizer_state and entry.optimizer_step == 0
                        continue
                    assert entry.master_version == entry.optimizer_step == step + 1
                    torch.testing.assert_close(store.optimizer_gradient(key), gradients[key][lo:hi])
                    torch.testing.assert_close(entry.master, weight.flatten()[lo:hi])
                    for field, name in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                        torch.testing.assert_close(entry.optimizer_state[field],
                            reference.state[weight][name].flatten()[lo:hi], rtol=3e-5, atol=1e-10)

            if host_fields:
                store.check_replicas()

            # A replacement on one rank cannot silently detach the update from
            # the packed arena that AG will read on a warm cache hit.
            if widths == (3, 5):
                entry = store.entries["0.weight"]
                expected_error = "placement" if host_fields else "Sliced optimizer storage"
                if rank == 1:
                    if host_fields:
                        entry.spec = replace(entry.spec, master_weight_residency=(
                            "device" if master_location == "cpu" else "cpu"))
                    else:
                        entry.master = entry.master.clone()
                with patch.object(executor, "run") as run, unittest.TestCase().assertRaisesRegex(
                        RuntimeError, f"rank 1: .*{expected_error}"):
                    engine.train_step(batches[rank], loss, control_group=dist.group.WORLD)
                run.assert_not_called()
                assert engine.version == 2
                return

            # A genuine nonfinite contribution even from an idle optimizer rank
            # must veto the update before any master, moment or replica changes.
            def state():
                return [(e.gpu_weight, e.master, dict(e.optimizer_state), e.optimizer_step, e.version)
                        for e in store.entries.values()]

            before = deepcopy(state())
            invalid = [batch(rank, 2, i) for i in range(2)]
            if rank == 1:
                invalid[-1].target.fill_(float("nan"))
            operations.clear()
            with unittest.TestCase().assertRaises(FloatingPointError):
                engine.train_step(invalid, loss, control_group=dist.group.WORLD)
            assert engine.version == 2 and len(operations) == 1 and store.pool.active_leases == 0
            torch.testing.assert_close(state(), before, rtol=0, atol=0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedAdamWTests(unittest.TestCase):
    def run_cases(self, cases):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(), cases), nprocs=2)

    def test_uneven_cross_key_and_empty_slices_match_global_adamw(self):
        self.run_cases([(widths, "device", "device") for widths in ((3, 5), (5, 1, 7), (1, 1))])

    def test_cpu_fields_share_one_valid_slice_slot_and_reject_changes_on_a_warm_step(self):
        self.run_cases([(widths, master, moments)
                        for master, moments in (("device", "cpu"), ("cpu", "device"), ("cpu", "cpu"))
                        for widths in ((3, 5), (5, 1, 7), (1, 1))])
