"""MoE boundary/routing and inference adaptation with independent CPU math.

The bound test implementation computes ordinary BF16 SwiGLU experts. These
tests validate model/adapter contracts, not native FP8 or NVFP4 kernels.
"""
from contextlib import contextmanager
from functools import partial
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref


CHOICES = ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe")


def _expert_outputs(hidden, weights):
    import torch
    from torch.nn import functional as F

    return torch.stack([
        F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)
        for gate, up, down in zip(weights[0::3], weights[1::3], weights[2::3])
    ], dim=1)


def _reference_kernel(hidden, expert_ids, gates, weights):
    outputs = _expert_outputs(hidden, weights)
    selected = outputs.gather(1, expert_ids[..., None].expand(-1, -1, hidden.shape[-1]))
    return (selected.float() * gates[..., None]).sum(dim=1).to(hidden.dtype)


def _dense_moe(config, *, num_experts, top_k):
    """Independent dense evaluation of every expert, followed by sparse weights."""
    import torch
    from torch import nn
    from tierweave.modeling.gpt.components.ffn.dense import swiglu_mlp

    class DenseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): swiglu_mlp(config) for index in range(num_experts)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            logits = self.router(flat).float()
            indices = logits.argsort(dim=-1, descending=True)[:, :top_k]
            selected_logits = logits.gather(1, indices)
            unnormalized = (selected_logits - selected_logits.amax(dim=-1, keepdim=True)).exp()
            selected_gates = unnormalized / unnormalized.sum(dim=-1, keepdim=True)
            gates = torch.zeros_like(logits).scatter(1, indices, selected_gates)
            outputs = torch.stack([expert(flat) for expert in self.experts.values()], dim=1)
            return (outputs.float() * gates[..., None]).sum(dim=1).to(hidden.dtype).reshape(hidden.shape)

    return DenseMoE()


def _factory(name):
    from tierweave.modeling.gpt.components.ffn import moe

    return getattr(moe, name)


def _model(config, name, *, num_experts=4, top_k=2):
    from tierweave.modeling.gpt import build_gpt, build_sequential_gpt, use_components

    @use_components(mlp=partial(_factory(name), num_experts=num_experts, top_k=top_k))
    def build(builder):
        return build_sequential_gpt(builder)

    return build_gpt(config, model_factory=build)


class LowPrecisionMoEMetadataTests(unittest.TestCase):
    def test_catalogue_import_is_lazy_and_declares_local_bf16_inference(self):
        source = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'flashinfer', 'triton'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.modeling.gpt import get_component_info
for name in ('flashinfer_fp8_moe', 'flashinfer_nvfp4_moe'):
    info = get_component_info('mlp', name)
    assert info.modes == ('prefill', 'decode')
    assert info.dtypes == ('bfloat16',)
    assert info.parameter_schema == 'moe.router_global_swiglu_experts.v1'
    assert info.parameter_layout_kind == 'direct'
    for contract in info.contracts:
        assert dict(contract.forward.inputs) == {'activation': 'bfloat16', 'weight': 'bfloat16'}
        assert dict(contract.forward.outputs) == {'activation': 'bfloat16'}
        assert not contract.forward.guarantees
        assert not contract.communication
        assert contract.backward is None
assert not any(name.startswith(('tierweave.inference', 'tierweave.runtime')) for name in sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class LowPrecisionMoEComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)

    def config(self, *, bias=False, width=8):
        from tierweave.modeling.gpt import GPTConfig

        return GPTConfig(vocab_size=23, hidden_size=width, intermediate_size=2 * width,
                         num_heads=2, num_layers=1, max_seq_len=12, bias=bias)

    @contextmanager
    def bind(self, module, kernel=_reference_kernel):
        from tierweave.modeling.gpt.components.utils import bind_component_kernels

        with bind_component_kernels({id(module): kernel}):
            yield

    def test_both_implementations_preserve_selected_topk_softmax_and_expert_schema(self):
        from tierweave.core.parameter_layout import validate_parameter_layout_contract

        torch = self.torch
        config = self.config()
        for name in CHOICES:
            for top_k in (1, 2, 4):
                with self.subTest(component=name, top_k=top_k):
                    module = _factory(name)(config, num_experts=4, top_k=top_k).to(dtype=torch.bfloat16).eval()
                    with torch.no_grad():
                        module.router.weight.zero_()
                        module.router.weight[:, 0] = torch.tensor([3, 1, -1, -3], dtype=torch.bfloat16)
                    reference = _dense_moe(config, num_experts=4, top_k=top_k).to(dtype=torch.bfloat16).eval()
                    reference.load_state_dict(module.state_dict())
                    hidden = torch.tensor([[1, 2, 0, 0, 0, 0, 0, 0],
                                           [-1, 0, 2, 0, 0, 0, 0, 0]], dtype=torch.bfloat16)
                    observed = []

                    def kernel(values, indices, gates, weights):
                        observed.append((indices.clone(), gates.clone()))
                        self.assertEqual(gates.dtype, torch.float32)
                        self.assertEqual(indices.dtype, torch.int64)
                        torch.testing.assert_close(gates.sum(-1), torch.ones(values.shape[0]))
                        expected_weights = tuple(getattr(expert, field).weight for expert in module.experts.values()
                                                 for field in ("gate", "up", "down"))
                        self.assertTrue(all(actual is expected for actual, expected in zip(weights, expected_weights)))
                        return _reference_kernel(values, indices, gates, weights)

                    with torch.no_grad(), self.bind(module, kernel):
                        actual, expected = module(hidden), reference(hidden)
                    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
                    indices, gates = observed[0]
                    self.assertFalse(torch.equal(indices[0], indices[1]))
                    with torch.no_grad():
                        whole_softmax = module.router(hidden).float().softmax(-1).gather(1, indices)
                    if top_k < 4:
                        self.assertFalse(torch.allclose(gates, whole_softmax))
                    if top_k == 1:
                        torch.testing.assert_close(gates, torch.ones_like(gates), rtol=0, atol=0)
                    expected_names = {"router.weight"} | {
                        f"experts.{index}.{field}.weight" for index in range(4) for field in ("gate", "up", "down")}
                    self.assertEqual(set(dict(module.named_parameters())), expected_names)
                    layout = validate_parameter_layout_contract(module)
                    self.assertEqual(layout.recipe, "moe.swiglu_experts.direct.v1")
                    self.assertEqual({entry.key for entry in layout.direct}, expected_names)
                    self.assertEqual(layout.packs, ())

    def test_router_and_component_hooks_use_current_inputs_and_routing(self):
        torch = self.torch
        module = _factory(CHOICES[0])(self.config(), num_experts=4, top_k=1).to(dtype=torch.bfloat16).eval()
        with torch.no_grad():
            module.router.weight.zero_()
            module.router.weight[:, 0] = torch.tensor([3, 1, -1, -3], dtype=torch.bfloat16)
        hooks, routed = [], []

        def router_input(owner, arguments):
            hooks.append("router")
            return (-arguments[0],)

        def output_hook(owner, arguments, output):
            hooks.append("moe")
            return output + 1

        module.router.register_forward_pre_hook(router_input)
        module.register_forward_hook(output_hook)

        def kernel(hidden, indices, gates, weights):
            routed.append((hidden.clone(), indices.clone(), gates.clone()))
            return hidden.clone()

        hidden = torch.ones(1, 2, 8, dtype=torch.bfloat16)
        with torch.no_grad(), self.bind(module, kernel):
            first, second = module(hidden), module(-hidden)
        torch.testing.assert_close(first, hidden + 1)
        torch.testing.assert_close(second, -hidden + 1)
        self.assertEqual(hooks, ["router", "moe", "router", "moe"])
        self.assertTrue((routed[0][1] == 3).all())
        self.assertTrue((routed[1][1] == 0).all())
        torch.testing.assert_close(routed[0][0], hidden.reshape(-1, 8))
        torch.testing.assert_close(routed[1][0], -hidden.reshape(-1, 8))

    def test_bias_invalid_routing_modes_and_missing_binding_are_rejected(self):
        torch = self.torch
        for name in CHOICES:
            factory = _factory(name)
            with self.subTest(component=name), self.assertRaisesRegex(ValueError, "bias=False"):
                factory(self.config(bias=True))
            for experts, top_k in ((0, 1), (True, 1), (4, 0), (4, 5), (4, True)):
                with self.subTest(experts=experts, top_k=top_k), self.assertRaises(ValueError):
                    factory(self.config(), num_experts=experts, top_k=top_k)
        module = _factory(CHOICES[0])(self.config(), num_experts=4, top_k=2).to(dtype=torch.bfloat16)
        hidden = torch.ones(1, 2, 8, dtype=torch.bfloat16)
        with torch.no_grad(), self.bind(module), self.assertRaisesRegex(RuntimeError, "eval"):
            module(hidden)
        module.eval()
        with self.bind(module), self.assertRaisesRegex(RuntimeError, "gradients"):
            module(hidden)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), self.bind(module), \
                self.assertRaisesRegex(RuntimeError, "explicit precision"):
            module(hidden)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "prepared adapter"):
            module(hidden)

    def test_partial_component_selection_and_topology_guards(self):
        from tierweave.inference import gpt_adapter

        torch = self.torch
        for name in CHOICES:
            model = _model(self.config(), name, num_experts=4, top_k=3).to(dtype=torch.bfloat16).eval()
            mixture = model.blocks[0].mlp
            self.assertEqual(mixture._tierweave_component_info.name, name)
            self.assertEqual((mixture.num_experts, mixture.top_k), (4, 3))
            for field, value in (("top_k", 2), ("num_experts", 8), ("hidden_size", 16),
                                 ("intermediate_size", 32), ("moe_backend", "unknown")):
                original = getattr(mixture, field)
                adapter = gpt_adapter(model)
                setattr(mixture, field, value)
                try:
                    with self.subTest(component=name, field=field), self.assertRaisesRegex(RuntimeError, "changed"):
                        adapter.check()
                finally:
                    setattr(mixture, field, original)
            with self.assertRaisesRegex(ValueError, "does not support"):
                gpt_adapter(model.to(dtype=torch.float16))

    def test_loaded_experts_cached_execution_and_adapter_resource_lifetime(self):
        from tierweave.inference import InferenceEngine, gpt_adapter
        from tierweave.modeling.gpt import GPTComponents, build_gpt

        torch = self.torch
        for name in CHOICES:
            with self.subTest(component=name):
                config = self.config(width=128)
                with torch.random.fork_rng():
                    torch.manual_seed(321)
                    reference = build_gpt(config, GPTComponents(mlp=partial(
                        _dense_moe, num_experts=4, top_k=2))).to(dtype=torch.bfloat16).eval()
                    selected = _model(config, name, num_experts=4, top_k=2).to(dtype=torch.bfloat16).eval()
                selected.load_state_dict(reference.state_dict())
                values = {key: value.detach().clone() for key, value in selected.named_parameters()}
                with torch.no_grad():
                    for value in selected.parameters():
                        value.zero_()
                canonical = {key: "loaded/" + key for key in values}
                tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
                with torch.no_grad():
                    expected = reference(tokens)
                created, closed = [], []
                test = self

                class ReferenceBackend:
                    def __init__(self, implementation, hidden, intermediate, experts, top_k, dtype, device):
                        test.assertEqual((implementation, hidden, intermediate, experts, top_k, dtype),
                                         (name, 128, 256, 4, 2, torch.bfloat16))
                        test.assertEqual(device, torch.device("cpu"))
                        self.storage = None
                        self.calls, self.sources = 0, ()
                        created.append(self)

                    @property
                    def nbytes(self):
                        return 0 if self.storage is None else self.storage.numel() * self.storage.element_size()

                    def run(self, hidden, indices, gates, weights):
                        if self.storage is None:
                            self.storage = torch.empty(17, dtype=torch.uint8)
                            self.sources = tuple(weakref.ref(value) for value in weights)
                        else:
                            test.assertTrue(all(source() is value for source, value in zip(self.sources, weights)))
                        self.calls += 1
                        test.assertEqual(gates.dtype, torch.float32)
                        return _reference_kernel(hidden, indices, gates, weights)

                    def close(self):
                        self.storage = None
                        closed.append("component")

                adapter = gpt_adapter(selected, parameter_names=canonical)
                with mock.patch("tierweave.modeling.backends.flashinfer_moe.FlashInferMoEBackend", ReferenceBackend), \
                        InferenceEngine(adapter, weight_values=values, num_pages=8, page_size=2) as engine:
                    runtime_close = engine.backend.close

                    def drain():
                        closed.append("runtime")
                        runtime_close()

                    engine.backend.close = drain
                    engine.create("agent")
                    outputs = [engine.prefill(("agent",), tokens[:, :3])]
                    with mock.patch.object(selected, "named_modules", side_effect=AssertionError("rediscovered")), \
                            mock.patch.object(selected, "named_parameters", side_effect=AssertionError("rediscovered")):
                        outputs.append(engine.prefill(("agent",), tokens[:, 3:5]))
                        outputs.append(engine.decode(("agent",), tokens[:, 5:]))
                    actual = torch.cat(outputs, dim=1)
                    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
                    self.assertEqual(engine.cached_length("agent"), 6)
                    self.assertEqual(len(created), 1)
                    self.assertEqual(created[0].calls, 3)
                    self.assertEqual(adapter.nbytes, 17)
                    self.assertEqual(adapter._compute.nbytes, 17)
                    identity, = adapter._compute._backends
                    expected_keys = tuple(canonical[f"blocks.0.mlp.experts.{index}.{field}.weight"]
                                          for index in range(4) for field in ("gate", "up", "down"))
                    self.assertEqual(identity[0], expected_keys)
                    self.assertTrue(all(source() is engine.weights.entries[key].gpu_weight
                                        for source, key in zip(created[0].sources, expected_keys)))
                    self.assertTrue(all(value.count_nonzero().item() == 0 for value in selected.parameters()))
                    self.assertTrue(all(entry.active_leases == 0 for entry in engine.weights.entries.values()))
                    with self.assertRaisesRegex(RuntimeError, "version changed"):
                        with adapter._compute.bind(SimpleNamespace(version=1, released=False)):
                            self.fail("Changed model version was accepted")
                    self.assertEqual(engine.cached_length("agent"), 6)
                self.assertEqual(closed, ["runtime", "component"])
                self.assertEqual(adapter.nbytes, 0)
                self.assertEqual(created[0].nbytes, 0)


if __name__ == "__main__":
    unittest.main()
