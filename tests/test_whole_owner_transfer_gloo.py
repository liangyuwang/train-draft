"""Two whole AdamW owners share one transfer while retaining independent state."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups
    from tierweave.training import ParameterLayoutSpec
    from tierweave.training.planning import plan_bucket_layout

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=35))
    try:
        replica = GroupSpec("replicas", "replica", (0, 1))
        topology = ParallelTopology(GroupRegistry(2, (replica,)))
        placement = dict(dtype="float32", grad_storage_dtype="float32", gradient_residency="device",
                         master_weight_residency="device", optimizer_state_residency="device",
                         gradient_reduction_device="device")
        # Wire order follows owner rank, deliberately opposite to the storage order.
        parameters = [ParameterLayoutSpec(key, (2, 3), 0, replica.name, residency="resident", owner_rank=1 - i,
                         ready_order=i, state_names=("first_moment", "second_moment"), **placement)
                      for i, key in enumerate(("a", "b"))]
        layout = plan_bucket_layout(parameters, (replica,), rank_stages={0: 0, 1: 0}, bucket_target_bytes=24)
        assert [bucket.owner_rank for bucket in layout.buckets] == [1, 0]
        with closing(ProcessGroups.create(topology, backend="gloo", warmup=False)) as groups:
            legacy = _train(rank, groups, layout, placement)
            _train(rank, groups, layout, placement, legacy)
            _train(rank, groups, layout, placement, legacy, divergent=True)
    finally:
        dist.destroy_process_group()


def _train(rank, groups, layout, placement, legacy=None, *, divergent=False):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.runtime import Communicator, Executor, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore,
        StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.checkpointing import ParameterStoreState
    from tierweave.training.compilation import updates
    from tierweave.training.optimizers import RuntimeOptimizerConfig

    # Two distinct backward producers. The constant column restores the second layer's input width.
    torch.manual_seed(412)
    model = nn.Sequential(nn.Sequential(nn.Linear(3, 2, bias=False), nn.ConstantPad1d((0, 1), .5)),
                          nn.Linear(3, 2, bias=False))
    weights = {"a": model[0][0].weight, "b": model[1].weight}
    initial = {key: value.detach().clone() for key, value in weights.items()}
    reference = torch.optim.AdamW([{"params": [weights["a"]], "lr": .01, "weight_decay": 0.},
                                   {"params": [weights["b"]], "lr": .03, "weight_decay": .2}])
    configs = {"a": RuntimeOptimizerConfig(kind="adamw", lr=.01, bindings={"lr": "a.lr"}),
               "b": OptimizerConfig(kind="adamw", lr=.03, weight_decay=.3 if divergent and rank else .2)}
    specs = {key: ParameterSpec(key, optimizer=config, residency=Residency.RESIDENT, **placement)
             for key, config in configs.items()}
    blocks = deepcopy(model).to("meta")
    calls = (Invocation("first", FunctionalBlock(blocks[0], {"0.weight": "a"})),
             Invocation("second", FunctionalBlock(blocks[1], {"weight": "b"})))

    def batch(member, step, index):
        x = torch.tensor([[.2, -.3, .4], [.5, .7, -.1]]) + .2 * member + .1 * step + .05 * index
        return Microbatch(x, x[:, :2].flip(1) * .7)

    def loss(output, target):
        return (output - target).square().sum()

    group = layout.buckets[0].group
    shared = legacy is not None
    choices = {"reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}
    comm = Communicator(groups, implementations={group: choices} if shared else {})
    store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank, communicator=comm)
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        executor = Executor(backend, capacities={"communication_temporary_bytes": 96})
        engine = TrainingEngine(store, calls, executor, communicator=comm,
            config=EngineConfig(check_finite=True, max_grad_norm=.05, optimizer_window=1),
            behavior=StepBehavior(runtime={"a.lr": StepField("float", .01)}),
            _whole_owner_group=group if shared else None)
        snapshot = ParameterStoreState(store)
        if divergent:
            with patch.object(executor, "run") as run, unittest.TestCase().assertRaisesRegex(ValueError, "disagree"):
                engine.train_step([batch(rank, 0, 0)], loss, control_group=dist.group.WORLD)
            run.assert_not_called()
            return

        with (patch.object(engine, "_compile_step", wraps=engine._compile_step) as compile_step,
              patch.object(engine, "_certify_pipeline", wraps=engine._certify_pipeline) as certify,
              patch.object(comm, "shard_collective", wraps=comm.shard_collective) as posted,
              patch.object(updates, "accepted_coefficient", wraps=updates.accepted_coefficient) as accept):
            for step in range(2):
                rate = .01 if step == 0 else .006
                reference.param_groups[0]["lr"] = rate
                batches = [[batch(r, step, i) for i in range(2)] for r in range(2)]
                reference.zero_grad(set_to_none=True)
                expected = sum(loss(model(b.input), b.target) for pair in batches for b in pair) / 4
                expected.backward()
                gradients = {key: value.grad.clone() for key, value in weights.items()}
                norm = nn.utils.clip_grad_norm_(model.parameters(), .05)
                assert norm > .05
                reference.step()

                posted.reset_mock()
                result = engine.train_step(batches[rank], loss, loss_scale=.25, controls={"a.lr": rate},
                                           control_group=dist.group.WORLD)
                assert compile_step.call_count == certify.call_count == 1
                manifest = [c.operation for c in certify.call_args.args[0].manifest if c.group == group]
                transfers = ["reduce_scatter", "all_gather_into_tensor"] if shared else []
                assert sorted(manifest) == sorted(transfers or ["reduce", "broadcast"] * 2)
                assert [call.args[1].operation for call in posted.call_args_list] == transfers
                assert accept.call_count == step + 1
                torch.testing.assert_close(accept.call_args.kwargs["squared_norm"], norm.square().item(),
                                           rtol=2e-5, atol=1e-7)
                total = torch.tensor(result.local_loss)
                dist.all_reduce(total)
                torch.testing.assert_close(total, expected.detach())
                for owner, key in enumerate(("b", "a")):
                    value = weights[key]
                    entry = store.entries[key]
                    assert entry.version == result.version == engine.version == step + 1
                    assert entry.weight.backing_version == 0
                    torch.testing.assert_close(entry.gpu_weight, value)
                    if owner != rank:
                        assert entry.master is None and not entry.optimizer_state
                        continue
                    assert entry.master_version == entry.optimizer_step == step + 1
                    torch.testing.assert_close(entry.master, value)
                    torch.testing.assert_close(store.optimizer_gradient(key), gradients[key])
                    for name, field in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                        torch.testing.assert_close(entry.optimizer_state[name], reference.state[value][field],
                                                   rtol=3e-5, atol=1e-10)

            saved = snapshot.state_dict()
            if not shared:
                return snapshot.descriptor(), saved
            assert snapshot.descriptor() == legacy[0]
            snapshot.validate_state_dict(legacy[1])

            # Changing a static setting must not silently reuse an agreed recipe.
            entry = store.entries["b"]
            original = entry.spec
            entry.spec = replace(original, optimizer=replace(original.optimizer, weight_decay=.4))
            with unittest.TestCase().assertRaisesRegex(ValueError, "rebuild"):
                engine.compile_step(batches[rank], loss)
            entry.spec = original

            # One late nonfinite contribution must veto publication on both ranks.
            invalid = [batch(rank, 2, i) for i in range(2)]
            if rank == 1:
                invalid[-1].target.fill_(float("nan"))
            posted.reset_mock()
            with unittest.TestCase().assertRaisesRegex(FloatingPointError, "Nonfinite"):
                engine.train_step(invalid, loss, loss_scale=.25, control_group=dist.group.WORLD)
            assert [call.args[1].operation for call in posted.call_args_list] == ["reduce_scatter"]
            for key, entry in store.entries.items():
                before = saved["parameters"][key]
                assert engine.version == entry.version == 2 and entry.optimizer_step == before["optimizer_step"]
                if entry.master is not None:
                    assert entry.master_version == 2
                torch.testing.assert_close(entry.gpu_weight, before["backing"], rtol=0, atol=0)
                torch.testing.assert_close(entry.master, before["master"], rtol=0, atol=0)
                torch.testing.assert_close(entry.optimizer_state, before["optimizer_state"], rtol=0, atol=0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class WholeOwnerTransferTests(unittest.TestCase):
    def test_two_owners_match_global_adamw_and_reject_nonfinite_gradients(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=2)
