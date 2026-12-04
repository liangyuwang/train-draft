"""Registered native communication preserves component math and admission."""
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
import importlib.util
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch


def _worker(rank, path):
    import torch
    import torch.distributed as dist
    from tierweave.communication.registry import (
        register_communication_implementation, resolve_communication_implementation,
    )
    from tierweave.core import GroupSpec, TensorSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import (
        build_context_parallel_attention, build_expert_parallel_moe, build_tensor_parallel_attention,
    )
    from tierweave.training.adapters.parallel import _describe
    from tierweave.training.adapters.schema import ModuleSchema

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        group = GroupSpec("model", "module", (0, 1))
        config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, intermediate_size=12)
        calls, choices = {}, {}
        for operation, fallback in (
            ("all_gather", None), ("all_reduce", None), ("all_to_all", None),
            ("differentiable_all_to_all", None),
            ("all_gather_into_tensor", "torch_all_gather_concat"),
            ("reduce_scatter", "torch_all_reduce_slice"),
        ):
            original = resolve_communication_implementation(operation, "gloo", name=fallback)
            name = "test.modeling." + operation

            def execute(bound, *args, _original=original, _operation=operation, **kwargs):
                calls[_operation] = calls.get(_operation, 0) + 1
                return _original.execute(bound, *args, **kwargs)

            register_communication_implementation(replace(original.info, name=name,
                provider="test.modeling", conditions=tuple(replace(condition, topologies=("single_node",))
                    for condition in original.info.conditions)), execute)
            choices[operation] = name

        cases = (
            (build_context_parallel_attention, {}, (1, 2, 8),
             ("all_gather", "differentiable_all_to_all")),
            (build_expert_parallel_moe, {"num_experts": 4}, (rank + 1, 8),
             ("all_gather", "all_to_all", "differentiable_all_to_all")),
            (build_tensor_parallel_attention, {"sequence_parallel": False,
                "input_spec": TensorSpec((1, 4, 8), "float64")}, (1, 4, 8),
             ("all_gather", "all_reduce")),
            (build_tensor_parallel_attention, {"sequence_parallel": True,
                "input_spec": TensorSpec((1, 2, 8), "float64")}, (1, 2, 8),
             ("all_gather", "all_gather_into_tensor", "reduce_scatter")),
        )
        for factory, options, shape, operations in cases:
            torch.manual_seed(17)
            reference = factory(config, group, dist.group.WORLD, **options).double()
            requested = {operation: choices[operation] for operation in operations}
            # Topology-restricted alternatives require explicit evidence.
            try:
                factory(config, group, dist.group.WORLD, communication_implementations=requested, **options)
            except ValueError:
                pass
            else:
                raise AssertionError("Unknown topology admitted a constrained implementation")
            selected = factory(config, group, dist.group.WORLD,
                communication_implementations=requested, communication_topology="single_node", **options).double()
            selected.load_state_dict(reference.state_dict())
            assert reference.parallel_signature != selected.parallel_signature
            assert _describe(reference)[2] != _describe(selected)[2]
            assert dict(selected.parallel_communication.implementations) == requested
            requested.clear()  # Caller mutation cannot change the prepared recipe.
            assert len(selected.parallel_communication.implementations) == len(operations)
            signatures = [None, None]
            dist.all_gather_object(signatures, selected.parallel_signature)
            assert signatures[0] == signatures[1]
            try:
                selected.parallel_communication.backend = "nccl"
            except FrozenInstanceError:
                pass
            else:
                raise AssertionError("Prepared communication was mutable")

            x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
            xr = x.detach().clone().requires_grad_()
            expected = reference(xr)
            gradient = torch.randn_like(expected)
            expected.backward(gradient)
            before = dict(calls)
            guards = [patch("tierweave.communication.binding.resolve_communication_implementation",
                            side_effect=AssertionError("Warm registry resolution"))]
            if "input_spec" in options:
                guards.append(patch.object(dist, "get_process_group_ranks",
                                          side_effect=AssertionError("Warm group rediscovery")))
            from contextlib import ExitStack
            with ExitStack() as stack:
                for guard in guards:
                    stack.enter_context(guard)
                output = selected(x)
                output.backward(gradient)
            torch.testing.assert_close(output, expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(x.grad, xr.grad, atol=1e-12, rtol=1e-12)
            for name, parameter in selected.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad,
                                           atol=1e-12, rtol=1e-12, msg=name)
            for operation in operations:
                if operation != "all_gather" or "input_spec" not in options:
                    assert calls[operation] > before.get(operation, 0), operation

            schema = ModuleSchema(selected)
            selected.parallel_communication = reference.parallel_communication
            try:
                schema.check_metadata()
            except RuntimeError:
                pass
            else:
                raise AssertionError("Training adapter accepted a replaced communication binding")
            try:
                selected(x.detach())
            except RuntimeError as error:
                assert "binding changed" in str(error)
            else:
                raise AssertionError("Component accepted a replaced communication binding")
    finally:
        dist.destroy_process_group()


class ModelingCommunicationMetadataTests(unittest.TestCase):
    def test_fused_owners_remain_whole_and_native_operations_are_queryable(self):
        from tierweave.modeling.gpt.components import get_component_info

        for kind, name, owner, opaque in (
            ("attention", "context_parallel", "tierweave.communication", False),
            ("attention", "tensor_parallel", "tierweave.communication", False),
            ("attention", "torch_tensor_parallel", "torch.dtensor", True),
            ("attention", "te_context_parallel", "transformer_engine.context_parallel", True),
            ("mlp", "expert_parallel", "tierweave.communication", False),
            ("mlp", "deep_ep_deepgemm", "deep_ep", False),
            ("mlp", "flash_comm", "flash_comm.ep_overlap", True),
        ):
            with self.subTest(component=name):
                info = get_component_info(kind, name)
                for contract in info.contracts:
                    communication, = contract.communication
                    self.assertEqual(communication.implementation, owner)
                    self.assertEqual(communication.opaque, opaque)
                    self.assertTrue(communication.operations)
                    self.assertEqual(pickle.loads(pickle.dumps(communication)), communication)
                    self.assertEqual(communication.to_dict()["operations"], list(communication.operations))
                    with self.assertRaises(ValueError):
                        replace(communication, operations=("all_reduce", "all_reduce"))
                    with self.assertRaises(TypeError):
                        replace(communication, opaque="yes")
                    with self.assertRaises(ValueError):
                        replace(communication, implementation=None, opaque=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_registered_collective_selection_preserves_two_rank_forward_backward(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_worker, args=(str(Path(directory) / "init"),), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
