"""Local-head cached TP attention and dense TP forward/backward equivalence."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class _DenseState:
    """Test computation state; storage/lifetimes are independent of inference."""

    def __init__(self, spec, batch, capacity, dtype):
        import torch

        self.spec, self.dtype, self.device = spec, dtype, torch.device("cpu")
        self.keys = torch.zeros(batch, capacity, spec.num_heads, spec.head_dim, dtype=dtype)
        self.values = torch.zeros_like(self.keys)
        self.valid = torch.zeros(batch, capacity, dtype=torch.bool)
        self.positions = None

    def append(self, keys, values):
        for row in range(keys.shape[0]):
            self.keys[row, self.positions[row]] = keys[row]
            self.values[row, self.positions[row]] = values[row]
            self.valid[row, self.positions[row]] = True

    def read(self):
        return self.keys, self.values, self.valid


def _check_attention(rank, group, handle):
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from tierweave.core.model_state import KVCacheSpec
    from tierweave.modeling.gpt.config import GPTConfig
    from tierweave.modeling.gpt.components.attention.softmax import (
        build_tensor_parallel_attention, build_torch_tensor_parallel_attention, sdpa_attention,
    )
    from tests.test_tensor_parallel_attention import _slice_parameter

    config = GPTConfig(19, hidden_size=16, num_heads=4, num_layers=1)
    for factory in (build_tensor_parallel_attention, build_torch_tensor_parallel_attention):
        torch.manual_seed(468)
        full = sdpa_attention(config).double().eval()
        local = factory(config, group, handle, sequence_parallel=False).double().eval()
        local.load_state_dict({name: _slice_parameter(name, value, rank)
                               for name, value in full.state_dict().items()})
        spec = local.cache_spec("shared-key")
        assert spec == KVCacheSpec("shared-key", 2, 4)
        assert local.parallel_token_layout == "replicated"
        assert local.parallel_cache_head_range == (2 * rank, 2 * (rank + 1))
        assert local.parallel_cache_global_heads == 4
        hidden = torch.randn(2, 7, 16, dtype=torch.float64)
        for inference_mode in (False, True):
            cache = _DenseState(spec, 2, 9, torch.float64)
            actual = []
            with torch.inference_mode(inference_mode), torch.no_grad(), \
                    patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member scan")):
                expected = full(hidden)
                start = 0
                # Two prefill chunks, followed by two individual decode tokens.
                for length in (3, 2, 1, 1):
                    cache.positions = torch.arange(start, start + length).expand(2, -1)
                    actual.append(local(hidden[:, start:start + length],
                                        positions=cache.positions, cache=cache))
                    start += length
                torch.testing.assert_close(torch.cat(actual, dim=1), expected, rtol=1e-10, atol=1e-10)
                _, keys, values = full.qkv(hidden).reshape(2, 7, 3, 4, 4).unbind(dim=2)
                torch.testing.assert_close(cache.keys[:, :7], keys[:, :, 2 * rank:2 * (rank + 1)])
                torch.testing.assert_close(cache.values[:, :7], values[:, :, 2 * rank:2 * (rank + 1)])
                assert not cache.valid[:, 7:].any()

        # Admission failures must not mutate state or enter a collective.
        cache.positions = torch.zeros(2, 1, dtype=torch.long)
        with patch.object(dist, "all_gather", side_effect=AssertionError("Invalid cached call entered collective")):
            try:
                local(hidden[:, :1], positions=cache.positions, cache=cache)
            except RuntimeError as error:
                assert "eval and no_grad" in str(error)
            else:
                raise AssertionError("Cached TP attention accepted autograd")
            bad = _DenseState(KVCacheSpec("shared-key", 4, 4), 2, 9, torch.float64)
            bad.positions = cache.positions
            with torch.no_grad():
                try:
                    local(hidden[:, :1], positions=bad.positions, cache=bad)
                except ValueError as error:
                    assert "geometry" in str(error)
                else:
                    raise AssertionError("Cached TP attention accepted global heads as local geometry")
                assert not bad.valid.any()
                try:
                    local(hidden[:, :1], positions=cache.positions + 1, cache=cache)
                except ValueError as error:
                    assert "positions" in str(error)
                else:
                    raise AssertionError("Cached TP attention accepted mismatched explicit positions")
                with patch.object(dist, "group", SimpleNamespace(WORLD=object())):
                    try:
                        local(hidden[:, :1], positions=cache.positions, cache=cache)
                    except RuntimeError as error:
                        assert "lifecycle changed" in str(error)
                    else:
                        raise AssertionError("Cached TP attention accepted a replaced WORLD")

        sp = factory(config, group, handle, sequence_parallel=True).eval()
        assert sp.cache_spec("state") == KVCacheSpec("state", 2, 4)
        with patch.object(dist, "all_gather", side_effect=AssertionError("SP cache entered collective")):
            try:
                sp(hidden[:, :1], positions=cache.positions, cache=cache)
            except ValueError as error:
                assert "sequence_parallel=False" in str(error)
            else:
                raise AssertionError("Cached SP attention was admitted")


def _check_mlp(rank, group, handle):
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from tierweave.benchmarking import get_benchmark, project_parameters, project_reference
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling import gpt
    from tierweave.modeling.gpt.config import GPTConfig
    from tierweave.modeling.gpt.components.ffn.dense import (
        gelu_mlp, swiglu_mlp, tensor_parallel_gelu_mlp, tensor_parallel_swiglu_mlp,
    )

    def slice_parameter(name, value):
        if name == "down.bias":
            return value.clone()
        return value.chunk(2, dim=1 if name == "down.weight" else 0)[rank].contiguous()

    for activation, factory, reference in (("gelu", tensor_parallel_gelu_mlp, gelu_mlp),
                                           ("swiglu", tensor_parallel_swiglu_mlp, swiglu_mlp)):
        comparison = get_benchmark(gpt, f"ffn.dense.{activation}")
        for bias in (True, False):
            config = GPTConfig(19, hidden_size=16, num_heads=4, intermediate_size=24, bias=bias)
            torch.manual_seed(834)
            full = reference(config).double()
            local = factory(config, group, handle).double()
            weights = full.state_dict()
            projected = project_parameters(local, weights)
            for name, value in projected.items():
                torch.testing.assert_close(value, slice_parameter(name, weights[name]), rtol=0, atol=0)
            local.load_state_dict(projected)
            declarations = collect_parameter_sharding(local)
            assert declarations.keys() == dict(local.named_parameters()).keys()
            assert declarations["up.weight"][1].global_shape == (24, 16)
            assert declarations["up.weight"][1].local_shape == (12, 16)
            assert declarations["down.weight"][1].axis == 1
            if bias:
                assert declarations["down.bias"][1].gradient_reduction == "none"
            for length in (3, 1):
                hidden = torch.randn(2, length, 16, dtype=torch.float64)
                cotangent = torch.randn_like(hidden)
                expected_input, local_input = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
                full.zero_grad(set_to_none=True)
                local.zero_grad(set_to_none=True)
                with patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member scan")):
                    expected, actual = full(expected_input), local(local_input)
                    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
                    (expected * cotangent).sum().backward()
                    (actual * cotangent).sum().backward()
                torch.testing.assert_close(local_input.grad, expected_input.grad, rtol=1e-10, atol=1e-10)
                logical = comparison.reference_outputs(
                    hidden, weights, output_gradient=cotangent, dtype="float64",
                    intermediate_size=config.intermediate_size, bias=bias,
                )
                checks = project_reference(local, logical)
                torch.testing.assert_close(actual, checks["output"], rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(local_input.grad, checks["input_gradient"], rtol=1e-10, atol=1e-10)
                parameters = dict(full.named_parameters())
                for name, parameter in local.named_parameters():
                    torch.testing.assert_close(parameter.grad, slice_parameter(name, parameters[name].grad),
                                               rtol=1e-10, atol=1e-10)
                    torch.testing.assert_close(parameter.grad, checks[f"{name}_gradient"], rtol=1e-10, atol=1e-10)
            with torch.inference_mode(), \
                    patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm member scan")):
                inferred = local(hidden)
            torch.testing.assert_close(inferred, actual, rtol=1e-10, atol=1e-10)
            weights = {name: value.detach().clone() for name, value in local.named_parameters()}
            local.to("meta")
            with torch.no_grad():
                injected = torch.func.functional_call(local, weights, (hidden,), strict=True)
            torch.testing.assert_close(injected, actual, rtol=1e-10, atol=1e-10)

        # Equal metadata is required before reducing projected outputs.
        local = factory(config, group, handle)
        for hidden in (torch.randn(1, 2 + rank, 16),
                       torch.randn(1, 2, 16, dtype=torch.float64 if rank else torch.float32)):
            try:
                local(hidden)
            except ValueError as error:
                assert "equal input" in str(error)
            else:
                raise AssertionError("TP dense MLP accepted different rank metadata")


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core.communication import GroupSpec

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        group = GroupSpec("tp", "tensor", (0, 1))
        _check_attention(rank, group, dist.group.WORLD)
        _check_mlp(rank, group, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class TensorParallelCachedComponentsTests(unittest.TestCase):
    def test_tp_chunks_decode_dense_forward_gradients_and_cache_guards(self):
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-cached-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tensor_parallel_cached_components",
                 "worker", str(rank), rendezvous],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                results = [(worker.wait(timeout=90), worker.stdout.read()) for worker in workers]
                self.assertTrue(all(code == 0 for code, _ in results), "\n".join(output for _, output in results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)

    def test_dense_rejects_sp_and_unpartitionable_width_before_group_setup(self):
        from tierweave.core.communication import GroupSpec
        from tierweave.modeling.gpt.config import GPTConfig
        from tierweave.modeling.gpt.components.ffn.dense import tensor_parallel_gelu_mlp

        group = GroupSpec("tp", "tensor", (0, 1))
        with self.assertRaisesRegex(ValueError, "sequence_parallel=False"):
            tensor_parallel_gelu_mlp(GPTConfig(19), group, None, sequence_parallel=True)
        with self.assertRaisesRegex(ValueError, "intermediate_size divisible"):
            tensor_parallel_gelu_mlp(GPTConfig(19, intermediate_size=15), group, None)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
