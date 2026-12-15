"""Two-process expert dispatch, empty routes and distributed autograd checks."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _check_logical_reference(config, group, process_group, rank, inputs):
    import torch
    import torch.distributed as dist
    from tierweave.benchmarking import get_benchmark, project_parameters, project_reference
    from tierweave.modeling import gpt
    from tierweave.modeling.gpt.components.ffn import (
        build_expert_parallel_moe, build_local_moe, build_replicated_expert_parallel_moe, gelu_mlp, swiglu_mlp,
    )

    hidden = inputs.unsqueeze(0)
    cotangent = torch.arange(hidden.numel()).float().cos().reshape_as(hidden)
    routing = dict(num_experts=4, top_k=2)
    for activation, expert in (("gelu", gelu_mlp), ("swiglu", swiglu_mlp)):
        torch.manual_seed(73)
        weights = build_local_moe(config, expert_factory=expert, **routing).state_dict()
        local = build_expert_parallel_moe(config, group, process_group, expert_factory=expert,
                                          expert_signature=activation, **routing)
        local.load_state_dict(project_parameters(local, weights))
        comparison = get_benchmark(gpt, f"ffn.moe.{activation}")
        logical = comparison.reference_outputs(hidden, weights, output_gradient=cotangent,
                                               intermediate_size=config.intermediate_size, **routing)
        if activation == "gelu":
            replicated = build_replicated_expert_parallel_moe(config, group, process_group, **routing).eval()
            replicated.load_state_dict(project_parameters(replicated, weights))
            for mode, rows in (("prefill", hidden), ("decode", hidden[:, -1:])):
                full = comparison.reference_outputs(rows, weights, mode=mode,
                                                    intermediate_size=config.intermediate_size, **routing)
                with torch.no_grad():
                    torch.testing.assert_close(replicated(rows), project_reference(replicated, full)["output"])
        # A rank without source tokens can still own experts that receive rows from other ranks.
        for split in (3, 0):
            tokens = slice(0, split) if rank == 0 else slice(split, hidden.shape[1])
            expected = project_reference(local, logical, tokens=tokens)
            local.zero_grad(set_to_none=True)
            rows = hidden[:, tokens].clone().requires_grad_()
            output = local(rows)
            output.backward(cotangent[:, tokens])
            torch.testing.assert_close(output, expected["output"])
            torch.testing.assert_close(rows.grad, expected["input_gradient"])
            gradients = {f"{k}_gradient" for k, _ in local.named_parameters()}
            assert set(expected) == {"output", "input_gradient", *gradients}
            for key, parameter in local.named_parameters():
                gradient = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
                if key == "router.weight":
                    dist.all_reduce(gradient, group=process_group)
                torch.testing.assert_close(gradient, expected[f"{key}_gradient"], rtol=2e-5, atol=2e-6)


def _expert_worker(rank: int, rendezvous: str) -> None:
    import hashlib
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import gelu_mlp
    from tierweave.modeling.gpt.components import build_expert_parallel_moe

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        config = GPTConfig(vocab_size=11, hidden_size=4, num_heads=2, intermediate_size=7)
        group = GroupSpec("ep", "module", (0, 1))
        process_group = dist.group.WORLD

        class DenseMoE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.router = torch.nn.Linear(4, 4, bias=False)
                self.experts = torch.nn.ModuleDict({str(index): gelu_mlp(config) for index in range(4)})

            def forward(self, hidden):
                logits, ids = self.router(hidden).float().topk(2, dim=-1)
                gates = logits.softmax(dim=-1).to(hidden.dtype)
                output = hidden * 0 + gates.sum() * 0
                for expert_id, expert in self.experts.items():
                    rows, choices = (ids == int(expert_id)).nonzero(as_tuple=True)
                    if rows.numel():
                        output = output.index_add(0, rows, expert(hidden[rows]) * gates[rows, choices, None])
                return output

        base = torch.tensor([[2.0, 0.2, -0.5, 0.7], [-1.0, 0.5, 0.2, 0.1],
                             [0.6, -0.2, 0.8, 0.4], [-2.0, 0.3, -0.3, 0.6],
                             [1.1, 0.7, 0.1, -0.8]])
        _check_logical_reference(config, group, process_group, rank, base)
        cases = (
            ("uneven", (3, 2), base, True),
            ("empty_destination", (3, 2), base.abs(), True),
            ("empty_source", (0, 5), base, True),
            ("all_empty", (0, 0), base[:0], True),
            ("no_input_or_router_grad", (3, 2), base.abs(), False),
        )
        for name, counts, inputs, input_grad in cases:
            reference = DenseMoE()
            module = build_expert_parallel_moe(config, group, process_group, num_experts=4, top_k=2)
            assert module.parallel_group is group and module.parallel_process_group is process_group
            with torch.no_grad():
                reference.router.weight.copy_(torch.tensor([
                    [3.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0],
                    [-2.0, 0.0, 0.0, 0.0], [-3.0, 0.0, 0.0, 0.0],
                ]))
                for index, expert in reference.experts.items():
                    for order, parameter in enumerate(expert.parameters()):
                        values = torch.arange(parameter.numel()).reshape(parameter.shape).float()
                        parameter.copy_(0.1 * (values + 0.7 * int(index) + order).sin())
                module.router.weight.copy_(reference.router.weight)
                for index, expert in module.experts.items():
                    expert.load_state_dict(reference.experts[index].state_dict())
            if not input_grad:
                reference.router.weight.requires_grad_(False)
                module.router.weight.requires_grad_(False)
            start = sum(counts[:rank])
            stop = start + counts[rank]
            global_input = inputs.clone().requires_grad_(input_grad)
            local_input = inputs[start:stop].clone().requires_grad_(input_grad)
            cotangent = torch.arange(inputs.numel()).reshape(inputs.shape).float().cos()
            expected = reference(global_input)
            actual = module(local_input)
            torch.testing.assert_close(actual, expected[start:stop], msg=f"{name}: forward rank {rank}")
            (expected * cotangent).sum().backward()
            (actual * cotangent[start:stop]).sum().backward()
            if input_grad:
                torch.testing.assert_close(local_input.grad, global_input.grad[start:stop],
                                           msg=f"{name}: input gradient rank {rank}")
                router_grad = module.router.weight.grad
                if router_grad is None:
                    router_grad = torch.zeros_like(module.router.weight)
                dist.all_reduce(router_grad, group=process_group)
                expected_router = reference.router.weight.grad
                if expected_router is None:
                    expected_router = torch.zeros_like(reference.router.weight)
                torch.testing.assert_close(router_grad, expected_router, rtol=2e-5, atol=2e-6,
                                           msg=f"{name}: summed router gradient")
            for index, expert in module.experts.items():
                expected_parameters = dict(reference.experts[index].named_parameters())
                for key, parameter in expert.named_parameters():
                    actual_grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
                    wanted = expected_parameters[key].grad
                    expected_grad = torch.zeros_like(parameter) if wanted is None else wanted
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6,
                                               msg=f"{name}: expert {index}.{key}")
            assert tuple(module.experts) == (("0", "1") if rank == 0 else ("2", "3"))
            assert list(module.named_buffers()) == []
            signature = torch.tensor(list(hashlib.sha256(module.parallel_signature.encode()).digest()))
            signatures = [torch.empty_like(signature), torch.empty_like(signature)]
            dist.all_gather(signatures, signature)
            assert torch.equal(signatures[0], signatures[1])
        module = build_expert_parallel_moe(config, group, process_group, num_experts=4, top_k=2)
        mismatch = torch.ones(2, 4, dtype=torch.float32 if rank == 0 else torch.float64)
        try:
            module(mismatch)
        except ValueError as error:
            assert "common hidden width and floating dtype" in str(error)
        else:
            raise AssertionError("Mismatched rank dtypes must be rejected collectively")
        malformed = torch.ones((2, 4) if rank == 0 else (4,))
        try:
            module(malformed)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed rank shapes must be rejected collectively")
        print(f"rank {rank}: EP forward, backward and empty-route cases passed", flush=True)
    finally:
        dist.destroy_process_group()


class ExpertParallelMetadataTests(unittest.TestCase):
    def test_invalid_expert_layout_and_missing_custom_recipe_fail_before_execution(self):
        from tierweave.core import GroupSpec
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components import build_expert_parallel_moe

        config = GPTConfig(vocab_size=11, hidden_size=4, num_heads=2)
        group = GroupSpec("ep", "module", (0, 1))
        for options in ({"num_experts": 3}, {"num_experts": True},
                        {"num_experts": 4, "top_k": 0}, {"num_experts": 4, "top_k": 5},
                        {"num_experts": 4, "expert_factory": lambda _: None},
                        {"num_experts": 4, "expert_signature": "unused"}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                build_expert_parallel_moe(config, group, None, **options)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ExpertParallelTests(unittest.TestCase):
    def test_two_rank_dispatch_and_gradients_match_dense_experts(self):
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
        with tempfile.TemporaryDirectory(prefix="tierweave-ep-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            processes = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_parallel_experts", "--worker", str(rank), rendezvous],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            outputs = []
            try:
                for process in processes:
                    output, _ = process.communicate(timeout=60)
                    outputs.append(output)
                for rank, process in enumerate(processes):
                    self.assertEqual(process.returncode, 0, f"rank {rank}:\n" + "\n".join(outputs))
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _expert_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
