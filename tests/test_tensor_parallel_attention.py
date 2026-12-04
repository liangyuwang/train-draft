"""Real TP/SP attention collectives versus the complete causal MHA reference."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _slice_parameter(name, value, rank):
    if name.startswith("qkv."):
        width = value.shape[0] // 3
        return value.reshape(3, width, *value.shape[1:])[:, rank * (width // 2):(rank + 1) * (width // 2)].reshape(
            -1, *value.shape[1:]
        ).contiguous()
    if name == "projection.weight":
        return value.chunk(2, dim=1)[rank].contiguous()
    return value.clone()


def _check_prepared_attention(full, config, group, handle, rank, sp):
    """Prepared warm/recompute calls retain data collectives, not discovery."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    from tierweave.core import TensorSpec
    from tierweave.communication.backends.torch_distributed import group_device
    from tierweave.modeling.gpt.components import build_tensor_parallel_attention

    spec = TensorSpec((2, 3 if sp else 6, 16), "float64")
    with patch.object(dist, "all_gather", wraps=dist.all_gather) as prepare, \
            patch("tierweave.modeling.gpt.components.attention.softmax.group_device",
                  wraps=group_device) as placement:
        local = build_tensor_parallel_attention(config, group, handle, sequence_parallel=sp,
                                                input_spec=spec).double()
        assert prepare.call_count == 1
        assert placement.call_count == 1
        assert prepare.call_args.args[1].dtype == torch.int64
    local.load_state_dict({name: _slice_parameter(name, value, rank)
                           for name, value in full.state_dict().items()})
    interval = slice(rank * 3, (rank + 1) * 3) if sp else slice(None)
    torch.manual_seed(817)
    hidden = torch.randn(2, 6, 16, dtype=torch.float64)
    cotangent = torch.randn_like(hidden)
    gather = dist.all_gather

    def gather_data(output, value, **kwargs):
        assert value.dtype != torch.int64, "Prepared warm execution exchanged metadata"
        return gather(output, value, **kwargs)

    for recompute in (False, True):
        full.zero_grad(set_to_none=True)
        local.zero_grad(set_to_none=True)
        expected_input = hidden.clone().requires_grad_(True)
        local_input = hidden[:, interval].clone().requires_grad_(True)
        expected = full(expected_input)
        (expected * cotangent).sum().backward()
        with patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member discovery")), \
                patch("tierweave.modeling.gpt.components.attention.softmax.group_device",
                      side_effect=AssertionError("Warm device selection")), \
                patch.object(torch.Tensor, "tolist", side_effect=AssertionError("Warm metadata readback")), \
                patch.object(dist, "all_gather", side_effect=gather_data) as gathered, \
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduced:
            with set_checkpoint_early_stop(False):
                actual = checkpoint(local, local_input, use_reentrant=False) if recompute else local(local_input)
            (actual * cotangent[:, interval]).sum().backward()
            expected_calls = 3 if recompute else 2
            assert gathered.call_count == (expected_calls if sp else 0)
            # Gloo implements sequence reduce-scatter as all-reduce plus slice.
            assert reduced.call_count == expected_calls
        torch.testing.assert_close(actual, expected[:, interval], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(local_input.grad, expected_input.grad[:, interval], rtol=1e-9, atol=1e-10)
        reference = dict(full.named_parameters())
        for name, parameter in local.named_parameters():
            gradient = parameter.grad.clone()
            if sp and name == "projection.bias":
                dist.all_reduce(gradient, group=handle)
            torch.testing.assert_close(gradient, _slice_parameter(name, reference[name].grad, rank),
                                       rtol=1e-9, atol=1e-10)

    # Preparation binds tensor metadata, not parameter objects or their devices.
    weights = {name: value.detach().clone() for name, value in local.named_parameters()}
    local.to("meta")
    with torch.no_grad(), patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm discovery")), \
            patch.object(dist, "all_gather", side_effect=gather_data):
        injected = torch.func.functional_call(local, weights, (local_input.detach(),), strict=True)
    torch.testing.assert_close(injected, actual, rtol=1e-10, atol=1e-10)
    with torch.device("meta"):
        meta_local = build_tensor_parallel_attention(config, group, handle, sequence_parallel=sp, input_spec=spec)
    assert all(parameter.device.type == "meta" for parameter in meta_local.parameters())
    with torch.no_grad():
        injected = torch.func.functional_call(meta_local, weights, (local_input.detach(),), strict=True)
    torch.testing.assert_close(injected, actual, rtol=1e-10, atol=1e-10)
    with patch.object(dist, "all_gather", side_effect=AssertionError("Invalid input entered collective")):
        for value in (torch.empty(2, spec.shape[1] + 1, 16, dtype=torch.float64),
                      torch.empty(spec.shape), torch.empty(spec.shape, dtype=torch.float64, device="meta")):
            try:
                local(value)
            except ValueError:
                pass
            else:
                raise AssertionError("Prepared TP accepted input outside its specialization")
        with patch.object(dist, "group", SimpleNamespace(WORLD=object())):
            try:
                local(local_input.detach())
            except RuntimeError as error:
                assert "lifecycle" in str(error)
            else:
                raise AssertionError("Prepared TP accepted a changed WORLD lifecycle")


def _worker(global_rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupSpec, TensorSpec
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import build_tensor_parallel_attention, sdpa_attention

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=global_rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        handle = dist.new_group(ranks=(1, 2), backend="gloo", timeout=timedelta(seconds=30))
        group = GroupSpec("tp", "module", (1, 2))
        if global_rank == 0:
            try:
                build_tensor_parallel_attention(GPTConfig(17, hidden_size=16, num_heads=4), group, handle)
            except ValueError:
                pass
            else:
                raise AssertionError("TP accepted a nonmember process")
            dist.barrier()
            return
        rank = dist.get_rank(handle)
        for sp in (True, False):
            for bias in (True, False):
                config = GPTConfig(17, hidden_size=16, num_heads=4, num_layers=1, bias=bias)
                torch.manual_seed(438)
                full = sdpa_attention(config).double()
                local = build_tensor_parallel_attention(config, group, handle, sequence_parallel=sp).double()
                local.load_state_dict({name: _slice_parameter(name, value, rank)
                                       for name, value in full.state_dict().items()})
                assert not list(local.named_buffers())
                contracts = collect_parameter_sharding(local)
                assert set(contracts) == set(dict(local.named_parameters()))
                assert contracts["qkv.weight"][1].global_shape == (48, 16)
                assert contracts["qkv.weight"][1].local_shape == (24, 16)
                assert contracts["projection.weight"][1].axis == 1
                if bias:
                    assert contracts["projection.bias"][1].gradient_reduction == ("sum" if sp else "none")

                # Batch one also covers aliasing in transpose/contiguous helpers.
                for batch_size in (1, 2):
                    full.zero_grad(set_to_none=True)
                    local.zero_grad(set_to_none=True)
                    torch.manual_seed(513 + batch_size)
                    hidden = torch.randn(batch_size, 6, 16, dtype=torch.float64)
                    cotangent = torch.randn_like(hidden)
                    interval = slice(rank * 3, (rank + 1) * 3) if sp else slice(None)
                    expected_input = hidden.clone().requires_grad_(True)
                    local_input = hidden[:, interval].clone().requires_grad_(True)
                    expected = full(expected_input)
                    actual = local(local_input)
                    torch.testing.assert_close(actual, expected[:, interval], rtol=1e-10, atol=1e-10)
                    (expected * cotangent).sum().backward()
                    (actual * cotangent[:, interval]).sum().backward()
                    torch.testing.assert_close(local_input.grad, expected_input.grad[:, interval],
                                               rtol=1e-9, atol=1e-10)
                    reference = dict(full.named_parameters())
                    for name, parameter in local.named_parameters():
                        gradient = parameter.grad.clone()
                        if sp and name == "projection.bias":
                            dist.all_reduce(gradient, group=handle)
                        torch.testing.assert_close(gradient, _slice_parameter(name, reference[name].grad, rank),
                                                   rtol=1e-9, atol=1e-10)
                    # Changing future positions must not change earlier outputs.
                    changed = hidden.clone()
                    changed[:, 3:] += 9
                    after = local(changed[:, interval])
                    if not sp:
                        torch.testing.assert_close(after[:, :3], actual[:, :3])
                    elif rank == 0:
                        torch.testing.assert_close(after, actual)

                weights = {name: value.detach().clone() for name, value in local.named_parameters()}
                local.to("meta")
                with torch.no_grad():
                    injected = torch.func.functional_call(local, weights, (local_input.detach(),), strict=True)
                torch.testing.assert_close(injected, actual, rtol=1e-10, atol=1e-10)
                _check_prepared_attention(full, config, group, handle, rank, sp)

        # Unequal metadata must fail collectively before variable-size payloads.
        config = GPTConfig(17, hidden_size=16, num_heads=4, num_layers=1)
        local = build_tensor_parallel_attention(config, group, handle)
        for hidden in (torch.randn(1, 2 + rank, 16), torch.randn(1, 3, 15), torch.empty(1, 0, 16),
                       torch.randn(1, 3, 16, dtype=torch.float64 if rank else torch.float32)):
            try:
                local(hidden)
            except ValueError:
                pass
            else:
                raise AssertionError("TP accepted incompatible input metadata")
        mismatched = build_tensor_parallel_attention(config, group, handle, sequence_parallel=bool(rank))
        try:
            mismatched(torch.randn(1, 3, 16))
        except ValueError:
            pass
        else:
            raise AssertionError("TP accepted inconsistent SP configurations")
        # Preparation rejects incompatible declarations collectively too.
        for spec, sp in ((TensorSpec((1, 2 + rank, 16)), True),
                         (TensorSpec((1, 3, 16), "float64" if rank else "float32"), True),
                         (TensorSpec((1, 3, 16)), bool(rank)),
                         (TensorSpec((1, 3, 15)), True),
                         (TensorSpec((1, 3) if rank else (1, 3, 16)), True)):
            try:
                build_tensor_parallel_attention(config, group, handle, input_spec=spec, sequence_parallel=sp)
            except ValueError:
                pass
            else:
                raise AssertionError("Prepared TP accepted incompatible input declarations")
        for candidate in (GPTConfig(17, hidden_size=16, num_heads=4, dropout=0.1 if rank else 0),
                          GPTConfig(17, hidden_size=12, num_heads=3 if rank else 4)):
            try:
                build_tensor_parallel_attention(candidate, group, handle,
                                                input_spec=TensorSpec((1, 3, candidate.hidden_size)))
            except ValueError:
                pass
            else:
                raise AssertionError("Prepared TP accepted incompatible attention configurations")
        prepared = build_tensor_parallel_attention(config, group, handle, input_spec=TensorSpec((1, 3, 16)))
        dist.destroy_process_group(handle)
        try:
            prepared(torch.randn(1, 3, 16))
        except ValueError:
            pass
        else:
            raise AssertionError("Prepared TP accepted a destroyed native subgroup")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TensorParallelConfigurationTests(unittest.TestCase):
    def test_invalid_configuration_before_distributed_initialization(self):
        from tierweave.core import GroupSpec
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components import build_tensor_parallel_attention
        group = GroupSpec("tp", "module", (0, 1))
        with self.assertRaisesRegex(ValueError, "dropout=0"):
            build_tensor_parallel_attention(GPTConfig(17, dropout=0.1), group, None)
        with self.assertRaisesRegex(ValueError, "num_heads divisible"):
            build_tensor_parallel_attention(GPTConfig(17, hidden_size=12, num_heads=3), group, None)
        with self.assertRaisesRegex(TypeError, "sequence_parallel must be a bool"):
            build_tensor_parallel_attention(GPTConfig(17), group, None, sequence_parallel=1)
        with self.assertRaisesRegex(TypeError, "input_spec must be a TensorSpec"):
            build_tensor_parallel_attention(GPTConfig(17), group, None, input_spec=(1, 3, 16))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class TensorParallelAttentionTests(unittest.TestCase):
    def test_prepared_group_type_is_checked_before_resolving_placement(self):
        from unittest.mock import patch
        import torch.distributed as dist
        from tierweave.core import GroupSpec, TensorSpec
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components import build_tensor_parallel_attention

        module = "tierweave.modeling.gpt.components.attention.softmax"
        group, handle = GroupSpec("tp", "module", (0, 1)), object()
        with patch(f"{module}._validate_process_group", return_value=handle), \
                patch.object(dist, "get_rank", return_value=0), \
                patch.object(dist, "get_backend", return_value="nccl"), \
                patch(f"{module}.bind_communication"), \
                patch(f"{module}.group_device", side_effect=AssertionError("Premature device query")), \
                self.assertRaisesRegex(TypeError, "native process group"):
            build_tensor_parallel_attention(GPTConfig(17, hidden_size=16, num_heads=4), group, handle,
                                            input_spec=TensorSpec((1, 3, 16)))

    def test_subgroup_outputs_gradients_sp_modes_bias_and_functional_injection(self):
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tensor_parallel_attention", "worker", str(rank), rendezvous],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(3)]
            try:
                results = [(worker.wait(timeout=60), worker.stdout.read()) for worker in workers]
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
