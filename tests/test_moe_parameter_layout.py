"""MoE physical views, exercised with CPU substitutes for external kernels.

These tests verify layout wiring and autograd equivalence, not CUDA performance.
"""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest import mock

from tierweave.core.communication import GroupSpec
from tierweave.modeling.gpt import GPTConfig, get_component_info
from tierweave.modeling.gpt.components.ffn import moe


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class MoEParameterLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def assert_layout_members(self, module):
        parameters = dict(module.named_parameters())
        layouts = module.parameter_layouts()
        keys = [member.key for layout in layouts for member in layout.members]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), set(parameters) - {"router.weight"})
        for layout in layouts:
            offset = 0
            for member in layout.members:
                self.assertEqual(member.offset_elements, offset)
                self.assertEqual(member.shape, tuple(parameters[member.key].shape))
                self.assertEqual(member.numel, parameters[member.key].numel())
                self.assertEqual(len(member.shape), 1 if member.key.endswith("bias") else 2)
                offset += member.numel
            self.assertEqual(offset, layout.numel)
        self.assertFalse(list(module.named_buffers()))

    def test_local_backend_declarations_include_biases_and_compute_permutations(self):
        from test_moe_backends import _cpu_kernel_spy
        from test_sonic_moe import _cpu_sonic_spy

        config = GPTConfig(vocab_size=19, hidden_size=16, num_heads=2, intermediate_size=32)
        for bias in (False, True):
            with self.subTest(backend="sonicmoe", bias=bias), _cpu_sonic_spy():
                module = moe.build_sonicmoe(replace(config, bias=bias), num_experts=12)
                self.assert_layout_members(module)
                layouts = {layout.name: layout for layout in module.parameter_layouts()}
                self.assertEqual(layouts["gate_up.weight"].shape, (12, 64, 16))
                self.assertEqual(layouts["gate_up.weight"].permutation, (1, 2, 0))
                self.assertEqual(layouts["down.weight"].shape, (12, 16, 32))
                self.assertEqual(layouts["down.weight"].permutation, (1, 2, 0))
                self.assertEqual(layouts["gate_up.weight"].keys, tuple(
                    f"experts.{index}.{projection}.weight"
                    for index in range(12) for projection in ("gate", "up")))
                if bias:
                    self.assertEqual(layouts["gate_up.bias"].shape, (12, 64))
                    self.assertEqual(layouts["gate_up.bias"].permutation, ())
                    self.assertEqual(layouts["down.bias"].shape, (12, 16))
            with self.subTest(backend="scattermoe", bias=bias), _cpu_kernel_spy():
                module = moe.build_scattermoe(replace(config, bias=bias), num_experts=12)
                self.assert_layout_members(module)
                layouts = {layout.name: layout for layout in module.parameter_layouts()}
                self.assertEqual(layouts["up.weight"].shape, (12, 32, 16))
                self.assertEqual(layouts["down.weight"].shape, (12, 16, 32))
                self.assertEqual(layouts["up.weight"].permutation, (0, 2, 1))
                self.assertEqual(layouts["down.weight"].permutation, (0, 2, 1))
                if bias:
                    self.assertEqual(layouts["up.bias"].shape, (12, 32))
                    self.assertEqual(layouts["down.bias"].permutation, ())

    def test_ep_backend_declarations_preserve_global_expert_identities(self):
        from test_deep_ep_moe import _Buffer, _substitutes
        from test_flash_comm_moe import _cpu_flash_kernels

        config = GPTConfig(vocab_size=19, hidden_size=128, num_heads=2, intermediate_size=128, bias=False)
        group = GroupSpec("experts", "ep", (0, 1))
        buffer = _Buffer()
        with _substitutes(buffer, distributed=True), mock.patch("torch.distributed.get_rank", return_value=1):
            deep = moe.build_deep_ep_deepgemm_moe(config, group, None, buffer=buffer,
                                                num_experts=4, max_tokens_per_rank=8)
        process_group = object()
        with mock.patch("torch.distributed.get_rank", return_value=1), \
                mock.patch.object(moe, "_validate_process_group", return_value=process_group), \
                _cpu_flash_kernels(config, group, process_group) as kernels:
            flash = moe.build_flash_comm_moe(config, group, process_group, kernels=kernels, num_experts=4)
        for module in (deep, flash):
            self.assert_layout_members(module)
            layouts = {layout.name: layout for layout in module.parameter_layouts()}
            self.assertEqual(layouts["gate_up.weight"].shape, (2, 256, 128))
            self.assertEqual(layouts["down.weight"].shape, (2, 128, 128))
            self.assertEqual(layouts["gate_up.weight"].permutation, ())
            self.assertEqual(layouts["down.weight"].permutation, ())
            self.assertEqual(layouts["gate_up.weight"].keys, (
                "experts.2.gate.weight", "experts.2.up.weight",
                "experts.3.gate.weight", "experts.3.up.weight"))

    def test_registry_exposes_layout_recipe_separately_from_logical_schema(self):
        for backend in ("sonicmoe", "deep_ep_deepgemm", "flash_comm", "scattermoe"):
            with self.subTest(backend=backend):
                info = get_component_info("mlp", backend)
                family = "gelu" if backend == "scattermoe" else "swiglu"
                self.assertEqual(info.parameter_layout_recipe, f"moe.{family}_expert_major.v1")
                self.assertEqual(info.to_dict()["parameter_layout_recipe"], info.parameter_layout_recipe)
                self.assertIsNotNone(info.parameter_schema)

    def test_planned_sonic_and_scatter_match_all_gradients_without_weight_packing(self):
        from test_moe_backends import _cpu_kernel_spy, _dense_moe as gelu_reference
        from test_sonic_moe import _cpu_sonic_spy, _reference as swiglu_reference

        for backend, factory, substitute, reference in (
            ("sonicmoe", moe.build_sonicmoe, _cpu_sonic_spy, swiglu_reference),
            ("scattermoe", moe.build_scattermoe, _cpu_kernel_spy, gelu_reference),
        ):
            for policy in ("retain", "recompute"):
                for bias in (False, True):
                    with self.subTest(backend=backend, policy=policy, bias=bias), substitute():
                        self._planned_case(factory, reference, policy, bias, backend == "sonicmoe")

    def _planned_case(self, factory, reference, policy, bias, low_precision):
        import torch
        from tierweave.core.parameter_layout import get_parameter_view
        from tierweave.runtime.parameter_layout import split_packed
        from tierweave.training.adapters.functional import FunctionalBlock
        from tierweave.training.optimizers import OptimizerConfig
        from tierweave.training.planning.buckets import plan_bucket_layout
        from tierweave.training.state import ParameterSpec, ParameterStore
        from tierweave.training.state.layout import ParameterLayoutSpec

        torch.manual_seed(73)
        config = GPTConfig(vocab_size=19, hidden_size=16, num_heads=2, intermediate_size=32, bias=bias)
        dtype = torch.float16 if low_precision else torch.float32
        module, expected = factory(config).to(dtype), reference(config).to(dtype)
        expected.load_state_dict(module.state_dict())
        names = {name: f"moe.{name}" for name, _ in module.named_parameters()}
        block = FunctionalBlock(module, names, activation_policy=policy)
        initial = {names[name]: value.detach().clone() for name, value in module.named_parameters()}
        dtype_name = str(dtype).removeprefix("torch.")
        optimizer = OptimizerConfig(kind="adamw")
        descriptions = tuple(ParameterLayoutSpec(
            key, tuple(value.shape), 0, "world", dtype=dtype_name,
            state_names=("first_moment", "second_moment"),
        ) for key, value in initial.items())
        layout_plan = plan_bucket_layout(descriptions, (GroupSpec("world", "dp", (0,)),),
                                        rank_stages={0: 0}, bucket_target_bytes=1024,
                                        parameter_layouts=block.parameter_layouts)
        specs = {key: ParameterSpec(key, dtype=dtype_name, optimizer=optimizer) for key in initial}
        store = ParameterStore.from_plan(layout_plan, specs, initial, device="cpu")
        module.to("meta")
        staging = store.stage_weights(block.parameter_keys, 0)
        lease = store.load_weights(staging, SimpleNamespace(retain=lambda *values: None))
        try:
            x = torch.randn(5, 16, dtype=dtype, requires_grad=True)
            expected_output = expected(x)
            dy = torch.randn_like(expected_output)
            expected_output.backward(dy)

            class Sink:
                def __init__(self):
                    self.gradients, self.packs = {}, []

                def parameter_version(self, key):
                    return 0

                def accumulate(self, key, gradient):
                    self.gradients[key] = gradient.detach().clone()

                def accumulate_packed(self, layout, gradient):
                    self.packs.append(layout.name)
                    self.gradients.update({key: value.detach().clone()
                                           for key, value in split_packed(gradient, layout).items()})

            sink = Sink()
            # The CPU substitute's backward can legitimately concatenate
            # activation gradients internally. Trap Python weight packing for
            # both phases; profile forward operators separately.
            with mock.patch("torch.stack", side_effect=AssertionError("weight stack in planned execution")), \
                    mock.patch("torch.cat", side_effect=AssertionError("weight cat in planned execution")):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                    record = block.forward(x.detach(), lease, 0)
                dx = block.backward(record, dy, lease, sink)
            operations = {event.key for event in profile.key_averages()}
            self.assertNotIn("aten::stack", operations)
            self.assertNotIn("aten::cat", operations)
            self.assertEqual(set(sink.packs), {layout.name for layout in block.parameter_layouts})
            self.assertEqual(set(sink.gradients), set(initial))
            tolerance = {"rtol": 3e-2, "atol": 2e-3} if low_precision else {"rtol": 1e-5, "atol": 1e-6}
            torch.testing.assert_close(record.output, expected_output, **tolerance)
            torch.testing.assert_close(dx, x.grad, **tolerance)
            for name, parameter in expected.named_parameters():
                with self.subTest(parameter=name):
                    torch.testing.assert_close(sink.gradients[names[name]], parameter.grad, **tolerance)
            self.assertTrue(all(parameter.is_meta for parameter in module.parameters()))
            self.assertTrue(all(get_parameter_view(module, layout.name) is None
                                for layout in module.parameter_layouts()))
            record.release()
        finally:
            store.release_weights(lease)
            staging.release()
            store.close()


if __name__ == "__main__":
    unittest.main()
