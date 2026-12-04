"""Full GPT SP position, residual, replica-gradient and execution-boundary checks."""
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _slice_parameter(name, tensor, declarations):
    import torch

    entry = declarations.get(name)
    if entry is None or entry[1].axis is None:
        return tensor
    spec = entry[1]
    return torch.cat([tensor.narrow(spec.axis, start, stop - start)
                      for start, stop in spec.ranges], dim=spec.axis)


def _dense_moe(config):
    import torch
    from torch import nn
    from tierweave.modeling.gpt.components import gelu_mlp

    class DenseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, 4, bias=False)
            self.experts = nn.ModuleDict({str(index): gelu_mlp(config) for index in range(4)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            scores, choices = self.router(flat).topk(2, dim=-1)
            gates = scores.softmax(dim=-1)
            result = torch.zeros_like(flat)
            for index, expert in self.experts.items():
                rows, slots = (choices == int(index)).nonzero(as_tuple=True)
                if rows.numel():
                    result = result.index_add(0, rows, expert(flat[rows]) * gates[rows, slots, None])
            return result.reshape_as(hidden)

    return DenseMoE()


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec, TensorSpec
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import (
        GPTComponents, GPTConfig, build_gpt, build_sequential_gpt, build_tensor_parallel_attention,
    )
    from tierweave.modeling.gpt.components import learned_embedding
    from tierweave.training.adapters import gpt_invocations, make_parallel_invocation_factory

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        group = GroupSpec("tp", "module", (0, 1))
        config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=4, num_layers=2,
                           intermediate_size=16, max_seq_len=8, bias=True)
        for sp in (True, False):
            torch.manual_seed(97)
            full = build_gpt(config)
            attention_options = {} if sp else {"sequence_parallel": False}
            local = build_gpt(config, GPTComponents(
                attention=partial(build_tensor_parallel_attention, group=group, process_group=None,
                                  input_spec=TensorSpec((2, 4 if sp else 8, 8), "float32"),
                                  **attention_options),
                embedding=partial(learned_embedding, position_offset=rank * 4 if sp else 0),
            ), model_factory=partial(build_sequential_gpt, split_blocks=True))
            declarations = collect_parameter_sharding(local)
            reference = dict(full.named_parameters())
            assert set(dict(local.named_parameters())) == set(reference)

            with torch.no_grad():
                for name, parameter in local.named_parameters():
                    parameter.copy_(_slice_parameter(name, reference[name], declarations))
            for block in local.blocks:
                assert block.mlp.up.weight.shape == (16, 8)
                assert block.attention.qkv.weight.shape == (12, 8)
            tokens = torch.randint(config.vocab_size, (2, 8))
            selected = slice(4 * rank, 4 * (rank + 1)) if sp else slice(None)
            local_tokens = tokens[:, selected].contiguous()
            expected, actual = full(tokens), local(local_tokens)
            torch.testing.assert_close(actual, expected[:, selected], rtol=3e-5, atol=3e-6)
            cotangent = torch.randn_like(expected)
            (expected * cotangent).sum().backward()
            (actual * cotangent[:, selected]).sum().backward()
            for name, parameter in local.named_parameters():
                gradient = parameter.grad.clone()
                spec = declarations.get(name)
                if sp and (spec is None or spec[1].axis is None):
                    dist.all_reduce(gradient)
                torch.testing.assert_close(
                    gradient, _slice_parameter(name, reference[name].grad, declarations),
                    rtol=3e-4, atol=6e-6, msg=name)

            # Each residual side is its own invocation: TP and an independently
            # selected EP backend need not share a communicator.
            names = {name: (f"{name}/tp/{rank}" if name in declarations and declarations[name][1].axis is not None
                            else name) for name, _ in local.named_parameters()}
            calls = gpt_invocations(local, parameter_names=names,
                                    invocation_factory=make_parallel_invocation_factory())
            assert len(calls) == 2 + 2 * config.num_layers
            with torch.no_grad():
                value = local_tokens
                for part in local.execution_blocks():
                    module = part.module if hasattr(part, "module") else part[1]
                    value = module(value)
                torch.testing.assert_close(value, actual)
            if sp and rank == 1:
                try:
                    local.embedding(torch.zeros(2, 5, dtype=torch.long))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Embedding accepted an offset plus length beyond max_seq_len")
    finally:
        dist.destroy_process_group()


def _orthogonal_worker(rank, rendezvous):
    """Two TP groups exchange independent batches through orthogonal EP groups."""
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec, TensorSpec
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import (
        GPTComponents, GPTConfig, build_gpt, build_sequential_gpt, build_tensor_parallel_attention,
    )
    from tierweave.modeling.gpt.components import build_expert_parallel_moe, learned_embedding
    from tierweave.training.adapters import gpt_invocations, make_parallel_invocation_factory

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=40))
    try:
        groups = {}
        for name, ranks in (("tp0", (0, 1)), ("tp1", (2, 3)), ("ep0", (0, 2)), ("ep1", (1, 3))):
            handle = dist.new_group(ranks=ranks)
            if rank in ranks:
                groups[name[:2]] = GroupSpec(name, "module", ranks), handle
        tp, tp_handle = groups["tp"]
        ep, ep_handle = groups["ep"]
        config = GPTConfig(vocab_size=17, max_seq_len=8, num_layers=1,
                           hidden_size=8, num_heads=4, bias=False)
        torch.manual_seed(123)
        full = build_gpt(config, GPTComponents(mlp=_dense_moe))
        choices = GPTComponents(
            attention=partial(build_tensor_parallel_attention, group=tp, process_group=tp_handle,
                              input_spec=TensorSpec((2, 4, 8), "float32")),
            embedding=partial(learned_embedding, position_offset=4 * (rank % 2)),
            mlp=partial(build_expert_parallel_moe, group=ep,
                        process_group=ep_handle, num_experts=4, top_k=2),
        )
        local = build_gpt(config, choices, model_factory=partial(build_sequential_gpt, split_blocks=True))
        declarations = collect_parameter_sharding(local)
        reference = dict(full.named_parameters())
        with torch.no_grad():
            for name, parameter in local.named_parameters():
                parameter.copy_(_slice_parameter(name, reference[name], declarations))

        # TP peers see one sequence; the second TP group owns another batch.
        generator = torch.Generator().manual_seed(778 + rank // 2)
        tokens = torch.randint(17, (2, 8), generator=generator)
        cotangent = torch.randn(2, 8, 17, generator=generator)
        selected = slice(4 * (rank % 2), 4 * (rank % 2 + 1))
        expected, actual = full(tokens), local(tokens[:, selected].contiguous())
        torch.testing.assert_close(actual, expected[:, selected], rtol=3e-5, atol=3e-6)
        (expected * cotangent).sum().backward()
        (actual * cotangent[:, selected]).sum().backward()

        # Sum the two independent reference batches exactly once. Each reference
        # is duplicated within its TP group, hence division by two here only.
        gradients = {}
        for name, parameter in reference.items():
            gradient = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.clone()
            dist.all_reduce(gradient)
            gradients[name] = gradient / 2
        for name, parameter in local.named_parameters():
            gradient = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.clone()
            if name in declarations and declarations[name][1].axis is not None:
                # Equal TP coordinate across the two batches: genuine shard replicas.
                dist.all_reduce(gradient, group=ep_handle)
            elif ".mlp.experts." in name:
                # The EP owner holds a whole expert; TP peers hold its replicas
                # and contribute disjoint sequence positions.
                dist.all_reduce(gradient, group=tp_handle)
            else:
                dist.all_reduce(gradient)
            torch.testing.assert_close(
                gradient, _slice_parameter(name, gradients[name], declarations),
                rtol=8e-4, atol=1e-5, msg=name)

        names = {name: (f"{name}/tp/{rank % 2}" if name in declarations
                        and declarations[name][1].axis is not None else name)
                 for name, _ in local.named_parameters()}
        calls = gpt_invocations(local, parameter_names=names,
                                invocation_factory=make_parallel_invocation_factory())
        assert calls[1].communication.forward.group == tp.name
        assert calls[1].communication.backward.group == tp.name
        assert calls[2].communication.forward.group == ep.name
        assert calls[2].communication.backward.group == ep.name
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class TensorParallelGPTTests(unittest.TestCase):
    def test_full_model_positions_gradients_and_separate_execution_units(self):
        self._run_workers("worker", 2)

    def test_orthogonal_tp_ep_groups_match_full_model_gradients_and_bindings(self):
        self._run_workers("orthogonal-worker", 4)

    def _run_workers(self, mode, world):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-gpt-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tensor_parallel_gpt", mode, str(rank), rendezvous],
                cwd=root, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(world)]
            try:
                results = [worker.communicate(timeout=65)[0] for worker in workers]
                self.assertTrue(all(worker.returncode == 0 for worker in workers), "\n".join(results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "orthogonal-worker":
        _orthogonal_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
