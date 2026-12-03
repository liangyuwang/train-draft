"""Real two-GPU FlashComm BF16 numerical smoke; never installs packages.

Runs only with the optional FlashComm/CuTeDSL builds, two peer-accessible
SM90/SM100 CUDA devices and NCCL. The caller must provide a compatible
single-node installation of the reviewed upstream source. Kernel compilation
can take several minutes. CPU substitutes do not validate these CUDA kernels;
this test is skipped when the required environment is absent.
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
    from torch.nn import functional as F
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = torch.nn.ModuleDict({str(index): swiglu_mlp(config)
                                               for index in range(num_experts)})

        def forward(self, hidden):
            selected, ids = self.router(hidden).float().topk(top_k, dim=-1)
            gates = selected.softmax(-1)
            output = hidden * 0
            for name, expert in self.experts.items():
                rows, slots = (ids == int(name)).nonzero(as_tuple=True)
                if rows.numel():
                    # Match the FlashComm recipe: BF16 FC1/SiLU, then FP32
                    # gate/up/router multiplication, cast to BF16 before FC2.
                    gate = F.silu(expert.gate(hidden[rows])).float()
                    up = expert.up(hidden[rows]).float()
                    weighted = (gate * up * gates[rows, slots, None]).to(hidden.dtype)
                    output = output.index_add(0, rows, expert.down(weighted))
            return output

    return Reference()


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from flash_comm.ep_overlap import EPOverlapKernels
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components.ffn.moe import build_flash_comm_moe

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=300))
    kernels = None
    failures = []
    records = []
    try:
        device = torch.device("cuda", rank)
        config = GPTConfig(vocab_size=16, hidden_size=128, intermediate_size=128,
                           num_heads=4, num_layers=1, bias=False, dropout=0)
        experts, top_k, capacity = 4, 2, 16
        # Context allocation/finalization belongs to the caller and happens
        # collectively, outside every component forward/backward.
        kernels = EPOverlapKernels(
            max_m=capacity, hidden=config.hidden_size, topk=top_k, num_experts=experts,
            local_world_size=2, ep_group=dist.group.WORLD,
            expert_alignment=EPOverlapKernels.cluster_tile_m, num_worst_tokens=-1,
        )
        group = GroupSpec("ep", "ep", (0, 1))
        module = build_flash_comm_moe(
            config, group, dist.group.WORLD, kernels=kernels,
            num_experts=experts, top_k=top_k,
        ).to(device=device, dtype=torch.bfloat16)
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
            if actual is None or expected is None:
                failures.append(f"rank {rank}: {label}: missing gradient")
                return
            try:
                torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol,
                                           msg=f"rank {rank}: {label}")
            except AssertionError as error:
                failures.append(str(error))

        # Exercise the current-stream contract instead of relying on CUDA's
        # default stream. The setup copies above finish before this stream runs.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for case, counts, seed in (("uneven_a", (7, 9), 902), ("uneven_b", (5, 6), 903)):
                source = torch.randn(sum(counts), config.hidden_size,
                                     generator=torch.Generator().manual_seed(seed)) * 0.2
                # Positive rows select experts 0/1, negative rows 3/2. Every
                # source has both signs and every destination rank gets tokens.
                source[:, 0] = torch.where(torch.arange(sum(counts)) % 2 == 0, 1.0, -1.0)
                all_input = source.to(device=device, dtype=torch.bfloat16).requires_grad_()
                start, stop = sum(counts[:rank]), sum(counts[:rank + 1])
                local_input = all_input[start:stop].detach().clone().requires_grad_()
                cotangent = torch.cos(torch.arange(all_input.numel(), device=device).float() * 0.09)
                cotangent = cotangent.reshape(all_input.shape).to(torch.bfloat16)
                expected = reference(all_input)
                actual = module(local_input)
                records.append((case, start, stop, all_input, local_input, cotangent, expected, actual))

            # Keep two forward graphs alive while the shared FlashComm scratch
            # is reused, then run one backward per graph in reverse order.
            for case, start, stop, all_input, local_input, cotangent, expected, actual in reversed(records):
                expected.backward(cotangent)
                actual.backward(cotangent[start:stop].contiguous())
                close(actual, expected[start:stop], f"{case}: output", rtol=0.04, atol=0.0005)
                close(local_input.grad, all_input.grad[start:stop], f"{case}: input gradient")

            # Router replicas receive gradients for local source tokens only.
            # Expert parameters already include remote tokens and use global IDs.
            router_grad = module.router.weight.grad.float()
            dist.all_reduce(router_grad, group=dist.group.WORLD)
            close(router_grad, reference.router.weight.grad, "summed router gradient",
                  rtol=0.08, atol=0.003)
            reference_parameters = dict(reference.named_parameters())
            for name, value in module.named_parameters():
                if name != "router.weight":
                    close(value.grad, reference_parameters[name].grad, name)
            expected_ids = ("0", "1") if rank == 0 else ("2", "3")
            if tuple(module.experts) != expected_ids:
                failures.append(f"rank {rank}: incorrect global expert IDs {tuple(module.experts)}")
        torch.cuda.synchronize(device)
        gathered_failures = [None, None]
        dist.all_gather_object(gathered_failures, failures)
        if any(gathered_failures):
            raise AssertionError("\n".join(problem for rank_errors in gathered_failures for problem in rank_errors))
        print(f"rank {rank}: real FlashComm forward/native-backward smoke passed", flush=True)
    finally:
        # finalize() retires collective CUDA IPC/symmetric allocations. Drain
        # all CUDA streams before releasing that caller-owned storage.
        try:
            torch.cuda.synchronize(rank)
            records.clear()
            if kernels is not None:
                kernels.finalize()
        finally:
            dist.destroy_process_group()


class FlashCommCudaTests(unittest.TestCase):
    def test_two_gpu_forward_and_gradients_match_full_expert_reference(self):
        for name in ("torch", "flash_comm", "cutlass"):
            if importlib.util.find_spec(name) is None:
                self.skipTest(f"Optional {name} is not installed; no installation attempted")
        import torch
        import torch.distributed as dist

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not dist.is_nccl_available():
            self.skipTest("Requires two existing CUDA devices and NCCL")
        if any(torch.cuda.get_device_capability(index) not in ((9, 0), (10, 0)) for index in (0, 1)):
            self.skipTest("Requires two SM90/SM100 Hopper or Blackwell GPUs")
        if not torch.cuda.can_device_access_peer(0, 1) or not torch.cuda.can_device_access_peer(1, 0):
            self.skipTest("Requires peer access between the two single-node CUDA devices")
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
        timeout = float(os.environ.get("TIERWEAVE_FLASH_COMM_SMOKE_TIMEOUT", "600"))
        with tempfile.TemporaryDirectory(prefix="tierweave-flashcomm-cuda-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            processes = []
            logs = [Path(directory) / f"rank-{rank}.log" for rank in range(2)]
            deadline = time.monotonic() + timeout
            try:
                # Compiler diagnostics can exceed a pipe's capacity. Separate
                # files avoid blocking one rank while its peer is being waited.
                for rank, path in enumerate(logs):
                    with path.open("w") as log:
                        processes.append(subprocess.Popen(
                            [sys.executable, "-B", "-m", "tests.test_flash_comm_moe_cuda",
                             "--worker", str(rank), rendezvous],
                            cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT, text=True,
                        ))
                for process in processes:
                    try:
                        process.wait(timeout=max(1.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        output = "\n".join(path.read_text() for path in logs)
                        self.fail(f"FlashComm CUDA smoke exceeded {timeout:g} seconds\n{output}")
                outputs = [path.read_text() for path in logs]
                for rank, process in enumerate(processes):
                    self.assertEqual(process.returncode, 0, f"rank {rank}:\n" + "\n".join(outputs))
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
