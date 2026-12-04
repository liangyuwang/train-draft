"""Official PyTorch TP/SP over canonical, lease-compatible local parameters."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _worker(global_rank, rendezvous):
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    import torch.distributed.tensor.parallel as tp
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    from tierweave.core import GroupSpec, TensorSpec
    from tierweave.communication.backends.torch_distributed import group_device
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import (
        build_tensor_parallel_attention, build_torch_tensor_parallel_attention, sdpa_attention,
    )
    from tests.test_tensor_parallel_attention import _slice_parameter

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=global_rank, world_size=3,
                            timeout=timedelta(seconds=40))
    try:
        handle = dist.new_group((1, 2), backend="gloo", timeout=timedelta(seconds=40))
        group = GroupSpec("tp", "module", (1, 2))
        if global_rank == 0:
            try:
                build_torch_tensor_parallel_attention(GPTConfig(17, hidden_size=16, num_heads=4), group, handle)
            except ValueError:
                pass
            else:
                raise AssertionError("Official TP accepted a nonmember")
            dist.barrier()
            return
        rank = dist.get_rank(handle)
        for sp in (True, False):
            for bias in (True, False):
                config = GPTConfig(17, hidden_size=16, num_heads=4, num_layers=1, bias=bias)
                spec = TensorSpec((2, 3 if sp else 6, 16), "float64")
                torch.manual_seed(613)
                full = sdpa_attention(config).double()
                native = build_tensor_parallel_attention(config, group, handle,
                    sequence_parallel=sp, input_spec=spec).double()
                with patch.object(tp, "parallelize_module", wraps=tp.parallelize_module) as parallelize, \
                        patch.object(DeviceMesh, "from_group", wraps=DeviceMesh.from_group) as meshes, \
                        patch("tierweave.modeling.gpt.components.attention.softmax.group_device",
                              wraps=group_device) as placement, \
                        patch.object(dist, "new_group", side_effect=AssertionError("Unexpected process group")):
                    local = build_torch_tensor_parallel_attention(config, group, handle,
                        sequence_parallel=sp, input_spec=spec).double()
                assert parallelize.called and meshes.called, "Backend did not use official TP construction"
                assert placement.call_count == 1, "TP construction resolved placement more than once"
                assert collect_parameter_sharding(local) == collect_parameter_sharding(native)
                weights = {name: _slice_parameter(name, value, rank)
                           for name, value in full.state_dict().items()}
                local.load_state_dict(weights)
                native.load_state_dict(weights)
                assert all(type(value) is torch.nn.Parameter and not isinstance(value, DTensor)
                           for value in local.parameters())
                interval = slice(rank * 3, (rank + 1) * 3) if sp else slice(None)

                for replay in (False, True):
                    torch.manual_seed(811 + int(replay))
                    hidden = torch.randn(2, 6, 16, dtype=torch.float64)
                    cotangent = torch.randn_like(hidden)
                    full_input = hidden.clone().requires_grad_(True)
                    native_input = hidden[:, interval].clone().requires_grad_(True)
                    local_input = native_input.detach().clone().requires_grad_(True)
                    reference = full(full_input)
                    reference_gradients = torch.autograd.grad(reference, (*full.parameters(), full_input), cotangent)
                    expected = native(native_input)
                    native_gradients = torch.autograd.grad(expected, (*native.parameters(), native_input),
                                                           cotangent[:, interval])
                    with patch.object(tp, "parallelize_module", side_effect=AssertionError("Warm repartition")), \
                            patch.object(DeviceMesh, "from_group", side_effect=AssertionError("Warm mesh construction")), \
                            patch("tierweave.modeling.gpt.components.attention.softmax.group_device",
                                  side_effect=AssertionError("Warm device selection")), \
                            patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member discovery")), \
                            patch.object(dist, "all_gather", side_effect=AssertionError("Native gather or metadata in warm path")), \
                            patch.object(dist, "all_reduce", side_effect=AssertionError("Native reduction in official path")):
                        with set_checkpoint_early_stop(False):
                            actual = checkpoint(local, local_input, use_reentrant=False) if replay else local(local_input)
                        gradients = torch.autograd.grad(actual, (*local.parameters(), local_input),
                                                        cotangent[:, interval])
                    assert type(actual) is torch.Tensor, "An async collective wrapper escaped forward"
                    assert all(type(value) is torch.Tensor for value in gradients), "Async or DTensor gradient escaped"
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                    torch.testing.assert_close(actual, reference[:, interval], rtol=1e-10, atol=1e-10)
                    for gradient, native_gradient in zip(gradients, native_gradients):
                        torch.testing.assert_close(gradient, native_gradient, rtol=1e-9, atol=1e-10)
                    for (name, _), gradient, reference_gradient in zip(
                            local.named_parameters(), gradients, reference_gradients):
                        if sp and name == "projection.bias":
                            gradient = gradient.clone()
                            dist.all_reduce(gradient, group=handle)
                        torch.testing.assert_close(gradient, _slice_parameter(name, reference_gradient, rank),
                                                   rtol=1e-9, atol=1e-10)
                    torch.testing.assert_close(gradients[-1], reference_gradients[-1][:, interval],
                                               rtol=1e-9, atol=1e-10)

                with torch.inference_mode():
                    prefill = local(hidden[:, interval].contiguous())
                torch.testing.assert_close(prefill, reference[:, interval], rtol=1e-10, atol=1e-10)

                # Changing lease values must affect execution; no initial DTensor
                # weights or graph-connected views may survive a forward call.
                new_weights = {name: value.detach().clone().add_(0.03).requires_grad_(True)
                               for name, value in local.named_parameters()}
                native.load_state_dict(new_weights)
                local.to("meta")
                input = hidden[:, interval].clone().requires_grad_(True)
                with patch.object(DTensor, "from_local", wraps=DTensor.from_local) as wrapped:
                    injected = torch.func.functional_call(local, new_weights, (input,), strict=True)
                wrapped_sources = {id(call.args[0]) for call in wrapped.call_args_list}
                assert all(id(value) in wrapped_sources for name, value in new_weights.items()
                           if name != "projection.bias"), "Weights were copied or repacked before wrapping"
                injected_grads = torch.autograd.grad(injected, (*new_weights.values(), input), cotangent[:, interval])
                torch.testing.assert_close(injected, native(input.detach()), rtol=1e-10, atol=1e-10)
                assert all(type(value) is torch.Tensor for value in injected_grads)
                with torch.device("meta"):
                    meta = build_torch_tensor_parallel_attention(config, group, handle,
                        sequence_parallel=sp, input_spec=spec)
                assert all(value.device.type == "meta" for value in meta.parameters())
                result = torch.func.functional_call(meta, new_weights, (input.detach(),), strict=True)
                torch.testing.assert_close(result, injected, rtol=1e-10, atol=1e-10)
                # from_local may silently transfer mismatched-device tensors.
                # Placeholder or externally distributed weights must fail first.
                for name in ("qkv.weight", "projection.bias" if bias else "projection.weight"):
                    invalid_weights = dict(new_weights)
                    invalid_weights[name] = torch.empty_like(new_weights[name], device="meta")
                    with patch.object(DTensor, "from_local", wraps=DTensor.from_local) as wrapped:
                        try:
                            torch.func.functional_call(local, invalid_weights, (input.detach(),), strict=True)
                        except ValueError as error:
                            assert "materialized" in str(error)
                        else:
                            raise AssertionError("Meta weights entered official TP execution")
                    assert all(call.args[0].device.type != "meta" for call in wrapped.call_args_list)
                mesh = DeviceMesh.from_group(handle, "cpu")
                external = DTensor.from_local(input.detach(), mesh,
                    (Shard(1) if sp else Replicate(),), run_check=False)
                try:
                    local(external)
                except TypeError as error:
                    assert "ordinary local Tensor" in str(error)
                else:
                    raise AssertionError("External DTensor bypassed input layout admission")
                invalid_weights = dict(new_weights)
                invalid_weights["qkv.weight"] = DTensor.from_local(new_weights["qkv.weight"], mesh,
                                                                  (Replicate(),), run_check=False)
                try:
                    torch.func.functional_call(local, invalid_weights, (input.detach(),), strict=True)
                except ValueError as error:
                    assert "ordinary local Tensor" in str(error)
                else:
                    raise AssertionError("External DTensor bypassed parameter layout admission")
                for invalid in (torch.empty(2, spec.shape[1] + 1, 16, dtype=torch.float64),
                                torch.empty(spec.shape), torch.empty(spec.shape, dtype=torch.float64, device="meta")):
                    try:
                        local(invalid)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Official TP accepted an invalid prepared input")
        dynamic = build_torch_tensor_parallel_attention(config, group, handle)
        with patch.object(DTensor, "from_local", side_effect=AssertionError("Invalid input reached DTensor")):
            try:
                dynamic(torch.empty(2, 3, 16, device="meta"))
            except ValueError:
                pass
            else:
                raise AssertionError("Dynamic official TP silently changed the input device")
        dist.destroy_process_group(handle)
        try:
            local(input.detach())
        except ValueError:
            pass
        else:
            raise AssertionError("Official TP accepted a destroyed native group")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class TorchTensorParallelAttentionTests(unittest.TestCase):
    def test_official_subgroup_tp_sp_matches_native_and_dense_with_local_storage(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-torch-tp-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_torch_tensor_parallel_attention", "worker", str(rank), rendezvous],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(3)]
            try:
                results = [(worker.wait(timeout=90), worker.stdout.read()) for worker in workers]
                self.assertTrue(all(code == 0 for code, _ in results), "\n".join(output for _, output in results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
