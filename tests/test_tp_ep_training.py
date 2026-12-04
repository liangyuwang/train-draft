"""Nested TP2/EP4 engine execution against a dense reference on four ranks.

The ordinary suite uses CPU/Gloo. test_nccl_communication_queues reuses the same
worker for opt-in CUDA/NCCL coverage, including empty expert ranks and replay.
"""
from collections import OrderedDict
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def _worker(rank, rendezvous, *, torch_parallel=False, cuda=False):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, SchedulingPolicy, TensorSpec
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import (
        build_expert_parallel_moe, build_tensor_parallel_attention,
        build_torch_tensor_parallel_attention, gelu_mlp, sdpa_attention,
    )
    from tierweave.runtime import (
        Communicator, Executor, ProcessGroups, Residency, TorchBackend, prepare_nccl_environment,
    )
    from tierweave.training import (
        EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore,
        PipelineConfig, TrainingEngine,
    )
    from tierweave.training.adapters import (
        gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
    )
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec

    class DenseMoE(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, 4, bias=False)
            self.experts = nn.ModuleDict({str(index): gelu_mlp(config) for index in range(4)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, hidden.shape[-1])
            scores, choices = self.router(flat).topk(2, dim=-1)
            gates = scores.softmax(dim=-1)
            output = torch.zeros_like(flat)
            for index, expert in self.experts.items():
                rows, slots = (choices == int(index)).nonzero(as_tuple=True)
                if rows.numel():
                    output = output.index_add(0, rows, expert(flat[rows]) * gates[rows, slots, None])
            return output.reshape_as(hidden)

    class Chain(nn.Sequential):
        def execution_blocks(self):
            return tuple(self.named_children())

    def slice_parameter(name, value, declarations):
        declaration = declarations.get(name)
        if declaration is None or declaration[1].axis is None:
            return value
        shard = declaration[1]
        return torch.cat(tuple(value.narrow(shard.axis, start, stop - start)
                               for start, stop in shard.ranges), dim=shard.axis)

    def loss_sum(output, target):
        return (output - target).square().sum()

    torch.set_num_threads(1)
    device, transport = "cpu", "gloo"
    if cuda:
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        prepare_nccl_environment()
        device, transport = f"cuda:{rank}", "nccl"
    dist.init_process_group(transport, init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=45))
    groups = control = None
    try:
        control = (dist.new_group(backend="gloo", timeout=timedelta(seconds=45))
                   if cuda else dist.group.WORLD)
        topology = ParallelTopology(GroupRegistry(4, (
            GroupSpec("tp/0", "tp", (0, 1)), GroupSpec("tp/1", "tp", (2, 3)),
            GroupSpec("ep", "ep", (0, 1, 2, 3)),
            GroupSpec("shard-copy/0", "replica", (0, 2)),
            GroupSpec("shard-copy/1", "replica", (1, 3)),
            *(GroupSpec(f"expert-owner/{owner}", "replica", (owner,)) for owner in range(4)),
        )))
        groups = ProcessGroups.create(topology, backend=transport, warmup=cuda,
                                      timeout=timedelta(seconds=45))
        tp, tp_handle = groups.resolve(f"tp/{rank // 2}")
        ep, ep_handle = groups.resolve("ep")
        config = GPTConfig(vocab_size=17, hidden_size=8, intermediate_size=16,
                           num_heads=4, num_layers=1, bias=False)
        attention = build_torch_tensor_parallel_attention if torch_parallel else build_tensor_parallel_attention
        for policy in ("retain", "recompute"):
            torch.manual_seed(123)
            reference = Chain(OrderedDict((
                ("attention", sdpa_attention(config)), ("moe", DenseMoE(config)),
                ("output", sdpa_attention(config)),
            )))
            # Positive inputs and first-attention weights route to experts 0/1
            # without relying on top-k tie breaking: ranks 2/3 still must
            # participate in all dispatch/combine backward collectives.
            with torch.no_grad():
                reference.attention.qkv.weight.abs_()
                reference.attention.projection.weight.abs_()
                reference.moe.router.weight.copy_(torch.arange(4., 0., -1.)[:, None].expand(4, 8) * .1)
            local = Chain(OrderedDict((
                ("attention", attention(config, tp, tp_handle,
                    input_spec=TensorSpec((1, 3, 8), "float32"))),
                ("moe", build_expert_parallel_moe(config, ep, ep_handle, num_experts=4, top_k=2)),
                ("output", attention(config, tp, tp_handle,
                    input_spec=TensorSpec((1, 3, 8), "float32"))),
            )))
            declarations = collect_parameter_sharding(local)
            reference_parameters = dict(reference.named_parameters())
            names, replicas = {}, {}
            with torch.no_grad():
                for name, parameter in local.named_parameters():
                    parameter.copy_(slice_parameter(name, reference_parameters[name], declarations))
                    shard = declarations.get(name)
                    sharded = shard is not None and shard[1].axis is not None
                    key = f"{name}/tp/{rank % 2}" if sharded else name
                    names[name] = key
                    replicas[key] = (f"shard-copy/{rank % 2}" if sharded else
                                     f"expert-owner/{rank}" if name.startswith("moe.experts.") else "world")
            calls = gpt_invocations(local, activation_policy=policy, parameter_names=names,
                                    invocation_factory=make_parallel_invocation_factory())
            initial = {names[name]: value.detach().clone() for name, value in local.named_parameters()}
            optimizer = OptimizerConfig(kind="adamw", lr=.003, weight_decay=.02)
            specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.STREAMED,
                                        optimizer=optimizer) for key in initial}
            ready = {key: len(calls) - index - 1 for index, call in enumerate(calls)
                     for key in call.block.parameter_keys}
            descriptions = tuple(ParameterLayoutSpec(key, tuple(value.shape), 0, replicas[key],
                dtype="float32", residency="streamed", state_names=("first_moment", "second_moment"),
                ready_order=ready[key]) for key, value in initial.items())
            packets = [None] * 4
            # Exchange actual BlockPlans, including immutable communication and
            # precision metadata; no rank-local plan is copied onto other ranks.
            dist.all_gather_object(packets, (descriptions, tuple(call.plan for call in calls)), group=control)
            registry = {}
            for parameters, _ in packets:
                for item in parameters:
                    assert registry.setdefault(item.key, item) == item
            layout = plan_bucket_layout(tuple(registry[key] for key in sorted(registry)),
                topology.groups(), rank_stages=dict.fromkeys(range(4), 0), bucket_target_bytes=1024)
            communicator = Communicator(groups)
            store = ParameterStore.from_plan(layout, specs, initial, device=device, rank=rank,
                                             communicator=communicator, max_pinned_bytes=8 << 20)
            local.to("meta")
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.003, weight_decay=.02)
            try:
                with TorchBackend(device, cpu_workers=2,
                                  fused_implementations=parallel_fused_implementations()) as backend:
                    engine = TrainingEngine(store, calls, Executor(backend), communicator=communicator,
                        pipeline=PipelineConfig((), layout.placements),
                        block_plans={member: packet[1] for member, packet in enumerate(packets)},
                        scheduling=SchedulingPolicy(), config=EngineConfig(prefetch_depth=1))
                    for step in range(2):
                        generator = torch.Generator().manual_seed(901 + step)
                        batches, expected_loss = [], torch.zeros(())
                        reference_optimizer.zero_grad(set_to_none=True)
                        scale = 1 / (2 * 2 * 6 * 8)
                        for _ in range(2):
                            hidden = torch.rand(2, 6, 8, generator=generator)
                            target = torch.randn(2, 6, 8, generator=generator)
                            loss = loss_sum(reference(hidden), target) * scale
                            loss.backward()
                            expected_loss += loss.detach()
                            batch = slice(rank // 2, rank // 2 + 1)
                            sequence = slice(3 * (rank % 2), 3 * (rank % 2 + 1))
                            batches.append(Microbatch(hidden[batch, sequence].contiguous().to(device),
                                                      target[batch, sequence].contiguous().to(device)))
                        if step == 0:
                            assert all(value.grad is None for name, value in reference_parameters.items()
                                       if name.startswith(("moe.experts.2.", "moe.experts.3.")))
                        for parameter in reference.parameters():
                            if parameter.grad is None:
                                parameter.grad = torch.zeros_like(parameter)
                        reference_optimizer.step()
                        if cuda:
                            # Input copies run on the caller's current stream;
                            # the test gives the engine a drained input boundary.
                            torch.cuda.synchronize(rank)
                        result = engine.train_step(batches, loss_sum, loss_scale=scale,
                                                   control_group=control)
                        actual_loss = torch.tensor(result.local_loss)
                        dist.all_reduce(actual_loss, group=control)
                        torch.testing.assert_close(actual_loss, expected_loss, rtol=3e-5, atol=3e-6)
                        for name, key in names.items():
                            expected = slice_parameter(name, reference_parameters[name], declarations)
                            torch.testing.assert_close(store.entries[key].backing, expected,
                                                       rtol=4e-4, atol=1e-5, msg=f"{policy}/{step}/{name}")
                            assert store.entries[key].version == step + 1
                        assert store.pool.used_bytes == 0
            finally:
                store.close()
    finally:
        if groups is not None:
            groups.close()
        if cuda and control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object certification")
class TensorExpertParallelTrainingTests(unittest.TestCase):
    def run_workers(self, mode):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-ep-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(4)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tp_ep_training", "worker", str(rank), rendezvous, mode],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(4)]
            try:
                deadline = time.monotonic() + 90
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Worker timeout:\n" + "\n".join(path.read_text() for path in paths))
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)

    def test_native_tp_two_ep_four_matches_dense_training_with_empty_expert_ranks(self):
        self.run_workers("native")

    def test_torch_tp_two_ep_four_matches_dense_training_with_empty_expert_ranks(self):
        self.run_workers("torch")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], torch_parallel=sys.argv[4] == "torch")
    else:
        unittest.main()
