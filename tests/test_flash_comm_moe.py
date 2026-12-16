"""Real Gloo replay with a CPU substitute for FlashComm's forward-only API."""
from contextlib import contextmanager
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock


@contextmanager
def _cpu_flash_kernels(config, group, process_group, *, max_tokens=8):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from tests.communication_substitutes import cpu_collectives

    class EPOverlapKernels:
        cluster_tile_m = 128

        def __init__(self):
            self.ep_group = process_group
            self._finalized = False
            self.calls = []
            self.expert_alignment = 128
            self.num_worst_tokens = -1
            self.check_num_worst_tokens = False
            self.capacity_coeff = 1.2
            self.control_devices = []
            self.config = SimpleNamespace(hidden=config.hidden_size, topk=2, num_experts=4,
                                          world_size=group.size, local_world_size=group.size,
                                          nnodes=1, rank=dist.get_rank(process_group),
                                          max_m=max_tokens, token_dtype=torch.bfloat16,
                                          weight_dtype=torch.float32, offset_dtype=torch.int32)

        def dispatch_group_gemm(self, hidden, indices, B, layout_desc, *, topk_weights):
            assert layout_desc is None and not torch.is_grad_enabled()
            assert indices.dtype == torch.int32
            assert hidden.is_contiguous() and topk_weights.dtype == torch.float32
            assert B.shape == (2 * config.intermediate_size, config.hidden_size, 4 // group.size)
            assert B.stride() == (config.hidden_size, 1, 2 * config.intermediate_size * config.hidden_size)
            local_count, rank = 4 // group.size, self.config.rank
            token_ids = torch.arange(hidden.shape[0]).repeat_interleave(2)
            expert_ids = indices.flatten().long()
            destinations = expert_ids // local_count
            order = destinations.argsort(stable=True)
            send_counts = torch.bincount(destinations, minlength=group.size)
            receive_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(receive_counts, send_counts, group=process_group)
            send, receive = send_counts.tolist(), receive_counts.tolist()
            received_ids = torch.empty(sum(receive), dtype=torch.long)
            received = hidden.new_empty((sum(receive), hidden.shape[1]))
            weights = topk_weights.new_empty(sum(receive))
            for target, source in ((received_ids, expert_ids[order]),
                                   (received, hidden[token_ids[order]]),
                                   (weights, topk_weights.flatten()[order])):
                dist.all_to_all_single(target, source.contiguous(), output_split_sizes=receive,
                                      input_split_sizes=send, group=process_group)
            rows, projected, gathered_weights, expert_slots = [], [], [], []
            for expert in range(local_count):
                chosen = (received_ids == rank * local_count + expert).nonzero(as_tuple=False).flatten()
                rows.extend([chosen, torch.full((1,), -1, dtype=torch.long)])
                projected.extend([F.linear(received[chosen], B[:, :, expert]),
                                  hidden.new_full((1, B.shape[0]), float("nan"))])
                gathered_weights.extend([weights[chosen], weights.new_full((1,), float("nan"))])
                expert_slots.extend([torch.full((chosen.numel(),), expert), torch.full((1,), expert)])
            layout = SimpleNamespace(token_src_rank_topk_and_indices=torch.cat(rows),
                                     rows=torch.cat(rows), expert_slots=torch.cat(expert_slots),
                                     send=send, receive=receive, order=order,
                                     token_ids=token_ids, tokens=hidden.shape[0])
            self.calls.append("dispatch")
            return torch.cat(projected), torch.cat(gathered_weights), layout

        def group_gemm_combine(self, activated, B, layout, *, run_reduce):
            assert not torch.is_grad_enabled() and run_reduce
            assert activated.dtype == torch.bfloat16 and activated.is_contiguous()
            assert torch.isfinite(activated).all(), "padding NaNs must be masked before FC2"
            assert B.shape == (config.hidden_size, config.intermediate_size, 4 // group.size)
            assert B.stride() == (config.intermediate_size, 1, config.hidden_size * config.intermediate_size)
            computed = activated.new_zeros((sum(layout.receive), config.hidden_size))
            for expert in range(4 // group.size):
                chosen = ((layout.expert_slots == expert) & (layout.rows >= 0)).nonzero(as_tuple=False).flatten()
                computed[layout.rows[chosen]] = F.linear(activated[chosen], B[:, :, expert])
            returned = activated.new_empty((sum(layout.send), config.hidden_size))
            dist.all_to_all_single(returned, computed, output_split_sizes=layout.send,
                                  input_split_sizes=layout.receive, group=process_group)
            output = activated.new_zeros((layout.tokens, config.hidden_size))
            self.calls.append("combine")
            return output.index_add(0, layout.token_ids[layout.order], returned), None

    package, overlap = ModuleType("flash_comm"), ModuleType("flash_comm.ep_overlap")
    overlap.EPOverlapKernels = EPOverlapKernels
    kernels = EPOverlapKernels()
    original_tensor = torch.tensor

    def tensor_on_cpu(*args, **kwargs):
        device = kwargs.get("device")
        if isinstance(device, torch.device) and device.type == "cuda":
            kernels.control_devices.append(device)
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    with mock.patch.dict(sys.modules, {"flash_comm": package, "flash_comm.ep_overlap": overlap}), \
            mock.patch("tierweave.modeling.gpt.components.ffn.moe.bind_communication", side_effect=cpu_collectives), \
            mock.patch("torch.tensor", side_effect=tensor_on_cpu), \
            mock.patch("torch.distributed.get_backend", return_value="nccl"), \
            mock.patch("torch.cuda.is_available", return_value=True), \
            mock.patch("torch.cuda.get_device_capability", return_value=(9, 0)), \
            mock.patch("torch.cuda.current_device", return_value=None), \
            mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)):
        yield kernels


def _reference(config):
    import torch
    from torch.nn import functional as F
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Linear(config.hidden_size, 4, bias=False)
            self.experts = torch.nn.ModuleDict({str(index): swiglu_mlp(config) for index in range(4)})

        def forward(self, x):
            selected, ids = self.router(x).float().topk(2, -1)
            scores = selected.softmax(-1)
            output = x * 0
            for index, expert in enumerate(self.experts.values()):
                activated = F.silu(expert.gate(x)).float() * expert.up(x).float()
                coefficient = (scores * (ids == index)).sum(-1, keepdim=True)
                output = output + expert.down((activated * coefficient).to(x.dtype))
            return output

    return Reference().bfloat16()


def _flash_worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components.ffn.moe import build_flash_comm_moe
    from tierweave.training.adapters import FunctionalBlock

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        config = GPTConfig(vocab_size=17, hidden_size=128, num_heads=4, intermediate_size=128, bias=False)
        group = GroupSpec("flash", "module", (0, 1))
        torch.manual_seed(14)
        base = torch.randn(5, 128).bfloat16()
        base[:, 0] = torch.tensor([1., -1., 2., -2., 3.])
        cotangent = torch.linspace(-0.2, 0.2, 5 * 128).reshape(5, 128).bfloat16()
        with _cpu_flash_kernels(config, group, dist.group.WORLD) as kernels:
            module = build_flash_comm_moe(config, group, dist.group.WORLD, kernels=kernels, num_experts=4)
            module.bfloat16()
            assert not list(module.named_buffers())
            assert tuple(module.experts) == (("0", "1") if rank == 0 else ("2", "3"))
            assert module.parallel_buffer is kernels and module.parallel_adapter == "flash_comm"
            names = {name: name for name, _ in module.named_parameters()}
            module.to("meta")
            for policy in ("retain", "recompute"):
                for version, (case, counts, inputs) in enumerate((
                    ("uneven", (3, 2), base), ("uneven_reverse", (2, 3), base.flip(0)),
                    ("empty_expert", (3, 2), base.abs()),
                )):
                    torch.manual_seed(21 + version)
                    reference = _reference(config)
                    with torch.no_grad():
                        reference.router.weight.zero_()
                        router_values = [3, -2, 2, -3] if case == "empty_expert" else [3, 2, -2, -3]
                        reference.router.weight[:, 0] = torch.tensor(router_values, dtype=torch.bfloat16)
                    x = inputs.clone().requires_grad_()
                    expected = reference(x)
                    gradient = cotangent[:len(inputs)]
                    expected.backward(gradient)
                    start, end = sum(counts[:rank]), sum(counts[:rank + 1])
                    local = inputs[start:end].clone()
                    parameters = dict(reference.named_parameters())
                    lease = SimpleNamespace(version=version, released=False,
                                            tensors={name: parameters[name].detach().clone() for name in names})
                    block = FunctionalBlock(module, names, activation_policy=policy)
                    record = block.forward(local, lease, version)

                    class Sink:
                        def __init__(self):
                            self.gradients = {}

                        def parameter_version(self, key):
                            return version

                        def accumulate(self, key, gradient):
                            self.gradients[key] = gradient.clone()

                    sink = Sink()
                    dx = block.backward(record, gradient[start:end], lease, sink)
                    tolerance = {"rtol": 6e-2, "atol": 6e-3}
                    torch.testing.assert_close(record.output, expected[start:end], **tolerance,
                                               msg=f"{policy}/{case} output rank {rank}")
                    torch.testing.assert_close(dx, x.grad[start:end], **tolerance,
                                               msg=f"{policy}/{case} dx rank {rank}")
                    router_gradient = sink.gradients["router.weight"]
                    dist.all_reduce(router_gradient)
                    torch.testing.assert_close(router_gradient, reference.router.weight.grad, **tolerance,
                                               msg=f"{policy}/{case} router rank {rank}")
                    for name, grad in sink.gradients.items():
                        if name != "router.weight":
                            torch.testing.assert_close(grad, parameters[name].grad, **tolerance,
                                                       msg=f"{policy}/{case} {name} rank {rank}")
                    record.release()
                    assert all(value.is_meta for value in module.parameters())

            # One invalid rank is collectively rejected before either calls a
            # FlashComm kernel. Metadata never inspects a DTensor/subclass.
            real_parameters = {name: value.detach().clone() for name, value in parameters.items() if name in names}
            before = len(kernels.calls)
            for bad in (base[:2].float() if rank else base[:2],
                        base[:0] if rank else base[:2], base[:0]):
                try:
                    torch.func.functional_call(module, real_parameters, (bad,), strict=True)
                except ValueError as error:
                    assert "ranks require" in str(error)
                else:
                    raise AssertionError("invalid input or empty source must reject collectively")
            # A changed current device on just one rank rejects the whole launch.
            with mock.patch("torch.cuda.current_device", return_value=1 if rank else None):
                try:
                    torch.func.functional_call(module, real_parameters, (base[:2],), strict=True)
                except ValueError as error:
                    assert "ranks require" in str(error)
                else:
                    raise AssertionError("one wrong current device must reject collectively")
            # A malformed parameter must not determine the NCCL control device.
            wrong_device = dict(real_parameters)
            if rank:
                wrong_device["router.weight"] = wrong_device["router.weight"].to("meta")
            try:
                torch.func.functional_call(module, wrong_device, (base[:2],), strict=True)
            except ValueError as error:
                assert "ranks require" in str(error)
            else:
                raise AssertionError("one meta router must reject collectively")
            assert kernels.control_devices and all(device.type == "cuda" for device in kernels.control_devices)
            real_parameters["router.weight"].zero_()
            real_parameters["router.weight"][:, 0] = torch.tensor([3, 2, -2, -3], dtype=torch.bfloat16)
            try:
                torch.func.functional_call(module, real_parameters, (base[:2].abs(),), strict=True)
            except ValueError as error:
                assert "destination rank" in str(error)
            else:
                raise AssertionError("empty destination must reject collectively")
            assert len(kernels.calls) == before

            for name, replacement in (("num_worst_tokens", 64), ("expert_alignment", 1)):
                original = getattr(kernels, name)
                setattr(kernels, name, replacement)
                try:
                    build_flash_comm_moe(config, group, dist.group.WORLD, kernels=kernels, num_experts=4)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"unsupported {name}")
                setattr(kernels, name, original)
            for owner, name, replacement in ((kernels, "check_num_worst_tokens", True),
                                              (kernels, "capacity_coeff", 2.0),
                                              (kernels.config, "offset_dtype", torch.int64),
                                              (kernels.config, "max_m", 9)):
                original = getattr(owner, name)
                setattr(owner, name, replacement)
                try:
                    torch.func.functional_call(module, real_parameters, (base[:2],), strict=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"changed context {name}")
                setattr(owner, name, original)
            kernels._finalized = True
            try:
                torch.func.functional_call(module, real_parameters, (base[:1],), strict=True)
            except ValueError as error:
                assert "live" in str(error)
            else:
                raise AssertionError("finalized kernels must be rejected")
        print(f"rank {rank}: FlashComm forward substitute/native backward passed", flush=True)
    finally:
        dist.destroy_process_group()


class FlashCommMetadataTests(unittest.TestCase):
    def test_lazy_registration_and_shape_guards(self):
        source = """
            import sys
            class ForbiddenImports:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in ('torch', 'flash_comm', 'cutlass', 'triton'):
                        raise AssertionError(fullname)
            sys.meta_path.insert(0, ForbiddenImports())
            from tierweave.core import GroupSpec
            from tierweave.modeling.gpt import GPTConfig, get_component_info
            from tierweave.modeling.gpt.components.ffn.moe import build_flash_comm_moe
            info = get_component_info('mlp', 'flash_comm')
            assert info.modes == ('training', 'prefill', 'decode')
            assert info.parameter_schema == 'moe.router_global_swiglu_experts.v1'
            try:
                build_flash_comm_moe(GPTConfig(vocab_size=17), GroupSpec('ep','module',(0,)),
                                     None, kernels=None, num_experts=4)
            except ValueError as error:
                assert 'bias=False' in str(error)
            else:
                raise AssertionError('bias not supported')
            try:
                build_flash_comm_moe(GPTConfig(vocab_size=17, bias=False), GroupSpec('ep','module',(0,)),
                                     None, kernels=None, num_experts=1025)
            except ValueError as error:
                assert '1..1024' in str(error)
            else:
                raise AssertionError('expert count limit not checked before imports')
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class FlashCommReplayTests(unittest.TestCase):
    def test_two_rank_cpu_substitute_and_native_autograd(self):
        root = Path(__file__).resolve().parents[1]
        environment = {**os.environ, "PYTHONPATH": str(root), "OMP_NUM_THREADS": "1"}
        with tempfile.TemporaryDirectory() as temporary:
            rendezvous = Path(temporary, "rendezvous").as_uri()
            workers = [subprocess.Popen([sys.executable, "-B", __file__, "worker", str(rank), rendezvous],
                                        cwd=root, env=environment, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True) for rank in range(2)]
            try:
                for worker in workers:
                    output, _ = worker.communicate(timeout=90)
                    self.assertEqual(worker.returncode, 0, output)
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait()
                    if worker.stdout is not None:
                        worker.stdout.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _flash_worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
