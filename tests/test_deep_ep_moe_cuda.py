"""Real two-GPU DeepEP/DeepGEMM BF16 numerical smoke; never installs packages.

Runs automatically only with the optional builds, two SM90/SM100 CUDA devices
and NCCL 2.32.3+. The GPUs must share the NVLink domain required by DeepEP;
the external CUDA 13.1+ toolkit/DeepJIT build requirements still apply. Initial
kernel compilation may take several minutes. This is correctness validation,
not a throughput benchmark or a substitute for a full engine integration run.
"""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def _reference(config, num_experts, top_k):
    import torch
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = torch.nn.ModuleDict({str(index): swiglu_mlp(config)
                                               for index in range(num_experts)})

        def forward(self, hidden):
            selected, ids = self.router(hidden).float().topk(top_k, dim=-1)
            gates = selected.softmax(-1).to(hidden.dtype)
            output = hidden * 0
            for name, expert in self.experts.items():
                rows, slots = (ids == int(name)).nonzero(as_tuple=True)
                if rows.numel():
                    contribution = expert(hidden[rows]) * gates[rows, slots, None]
                    output = output.index_add(0, rows, contribution)
            return output

    return Reference()


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from deep_ep import EPBuffer
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components.ffn.moe import build_deep_ep_deepgemm_moe

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=300))
    buffer = None
    failures = []
    try:
        device = torch.device("cuda", rank)
        config = GPTConfig(vocab_size=16, hidden_size=128, intermediate_size=128,
                           num_heads=4, num_layers=1, bias=False, dropout=0)
        experts, top_k, capacity = 4, 2, 16
        # This is the reviewed V2.6 spelling. The caller owns collective
        # allocation/destruction, entirely outside model forward/backward.
        buffer = EPBuffer(dist.group.WORLD, num_max_tokens_per_rank=capacity,
                          hidden=config.hidden_size, num_topk=top_k,
                          use_fp8_dispatch=False, explicitly_destroy=True)
        group = GroupSpec("ep", "ep", (0, 1))
        module = build_deep_ep_deepgemm_moe(
            config, group, dist.group.WORLD, buffer=buffer,
            num_experts=experts, top_k=top_k, max_tokens_per_rank=capacity,
        ).to(device=device, dtype=torch.bfloat16)
        # Construct the same full-expert reference on both ranks. Global IDs
        # identify the independent complete expert matrices owned by each rank.
        reference = _reference(config, experts, top_k)
        with torch.no_grad():
            reference.router.weight.zero_()
            reference.router.weight[:, 0] = torch.tensor([1.5, 0.5, -0.5, -1.5])
            for name, expert in reference.experts.items():
                for order, value in enumerate(expert.parameters()):
                    offset = torch.arange(value.numel()).reshape(value.shape).float()
                    value.copy_(0.04 * (offset * 0.13 + int(name) * 0.7 + order).sin())
        reference.to(device=device, dtype=torch.bfloat16)
        local_names = set(module.state_dict())
        module.load_state_dict({name: value for name, value in reference.state_dict().items()
                                if name in local_names})

        def close(actual, expected, label, *, rtol=0.06, atol=0.002):
            try:
                torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol,
                                           msg=f"rank {rank}: {label}")
            except AssertionError as error:
                failures.append(str(error))

        for case, counts in (("uneven", (7, 9)), ("empty_origin", (0, 11))):
            module.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            generator = torch.Generator().manual_seed(902)
            source = torch.randn(sum(counts), config.hidden_size, generator=generator) * 0.2
            source[:, 0] = torch.where(torch.arange(sum(counts)) % 2 == 0, 1.0, -1.0)
            all_input = source.to(device=device, dtype=torch.bfloat16).requires_grad_()
            start, stop = sum(counts[:rank]), sum(counts[:rank + 1])
            local_input = all_input[start:stop].detach().clone().requires_grad_()
            cotangent = torch.cos(torch.arange(all_input.numel(), device=device).float() * 0.09)
            cotangent = cotangent.reshape(all_input.shape).to(torch.bfloat16)
            expected = reference(all_input)
            actual = module(local_input)
            expected.backward(cotangent)
            actual.backward(cotangent[start:stop].contiguous())
            # Each local router sees only its source tokens. Expert gradients
            # already include remote dispatched tokens and must not be SUMmed
            # across distinct global experts.
            router_grad = module.router.weight.grad.float()
            dist.all_reduce(router_grad, group=dist.group.WORLD)
            torch.cuda.synchronize(device)
            close(actual, expected[start:stop], f"{case}: output", rtol=0.04, atol=0.0005)
            close(local_input.grad, all_input.grad[start:stop], f"{case}: input gradient")
            close(router_grad, reference.router.weight.grad, f"{case}: summed router gradient",
                  rtol=0.08, atol=0.003)
            reference_parameters = dict(reference.named_parameters())
            for name, value in module.named_parameters():
                if name == "router.weight":
                    continue
                close(value.grad, reference_parameters[name].grad, f"{case}: {name}")
            expected_ids = ("0", "1") if rank == 0 else ("2", "3")
            if tuple(module.experts) != expected_ids:
                failures.append(f"rank {rank}: incorrect global expert IDs {tuple(module.experts)}")
            # Retire Python autograd contexts (including their routing handles)
            # before buffer teardown or the next shape's test.
            del actual, expected, local_input, all_input, cotangent
        gathered_failures = [None, None]
        dist.all_gather_object(gathered_failures, failures)
        if any(gathered_failures):
            raise AssertionError("\n".join(problem for rank_errors in gathered_failures for problem in rank_errors))
        print(f"rank {rank}: real DeepEP/DG forward and gradient smoke passed", flush=True)
    finally:
        # DeepEP's explicitly-owned buffers require matching collective destroy
        # calls. Drain launched kernels before retiring any symmetric storage.
        try:
            torch.cuda.synchronize(rank)
            if buffer is not None:
                buffer.destroy()
        finally:
            dist.destroy_process_group()


class DeepEPCudaTests(unittest.TestCase):
    def test_two_gpu_forward_and_gradients_match_full_expert_reference(self):
        for name in ("torch", "deep_ep", "deep_gemm"):
            if importlib.util.find_spec(name) is None:
                self.skipTest(f"Optional {name} is not installed; no installation attempted")
        import torch
        import torch.distributed as dist

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            self.skipTest("Requires two existing CUDA devices and NCCL")
        if any(torch.cuda.get_device_capability(index)[0] not in (9, 10) for index in (0, 1)):
            self.skipTest("Requires two SM90/SM100 Hopper or Blackwell GPUs")
        if not torch.cuda.can_device_access_peer(0, 1) or not torch.cuda.can_device_access_peer(1, 0):
            self.skipTest("The two CUDA devices cannot access each other")
        from tierweave.runtime.communication_policy import _nccl_version

        nccl = _nccl_version(torch)
        if nccl is None or nccl < (2, 32, 3):
            self.skipTest("The reviewed DeepEP V2.6 requires NCCL 2.32.3 or newer")
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
        timeout = float(os.environ.get("TIERWEAVE_DEEP_EP_SMOKE_TIMEOUT", "600"))
        with tempfile.TemporaryDirectory(prefix="tierweave-deepep-cuda-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            logs = [(Path(directory) / f'rank-{rank}.log').open('w+') for rank in range(2)]
            processes = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_deep_ep_moe_cuda", "--worker", str(rank), rendezvous],
                cwd=root, env=environment, stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            outputs = []
            deadline = time.monotonic() + timeout
            try:
                for process in processes:
                    try:
                        process.wait(timeout=max(1.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        self.fail(f"DeepEP/DG CUDA smoke exceeded {timeout:g} seconds")
                for log in logs:
                    log.flush()
                    log.seek(0)
                    outputs.append(log.read())
                for rank, process in enumerate(processes):
                    self.assertEqual(process.returncode, 0, f"rank {rank}:\n" + "\n".join(outputs))
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
                for log in logs:
                    log.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
