"""Explicit component recipes bind storage, phase ports and shared plan identity."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.communication import GroupSpec
from tierweave.core.precision import AdapterCommunicationPrecision, AdapterComputePrecision
from tierweave.modeling.gpt.components.contracts import ComponentCommunication, ComponentContract
from tierweave.modeling.gpt.components.registry import ComponentInfo, bind_component_contract
from tierweave.training.adapters.functional import FunctionalBlock
from tierweave.training.adapters.parallel import make_parallel_invocation_factory
from tierweave.training.adapters.contracts import Invocation
from tierweave.training.policy.precision import resolve_invocation_precision
from tierweave.training.state.store import ParameterSpec


def recipe(dtype="float32", *, name=None, modes=("training",), communication=(), token_dtype=None):
    input_dtype = token_dtype or dtype
    backward_outputs = {"weight_gradient": dtype}
    if token_dtype is None:
        backward_outputs["input_gradient"] = dtype
    return ComponentContract(
        name or dtype, modes,
        AdapterComputePrecision("test.component.forward.v1", {"activation": input_dtype, "weight": dtype},
                                {"activation": dtype}, {"accumulator": "backend_defined"}),
        AdapterComputePrecision("test.component.backward.v1",
                                {"activation": input_dtype, "output_gradient": dtype, "weight": dtype},
                                backward_outputs) if "training" in modes else None,
        communication=communication,
    )


def select(module, *contracts, name=None, mode="training"):
    module._tierweave_component_info = ComponentInfo(
        "norm", "test_component", modes=tuple(dict.fromkeys(mode for item in contracts for mode in item.modes)),
        contracts=contracts,
    )
    bind_component_contract(module, name or contracts[0].name, mode=mode)
    return module


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch environment")
class ComponentAdapterPrecisionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def block(self, module, policy="recompute", *, key_prefix="store."):
        return FunctionalBlock(module, {name: key_prefix + name for name, _ in module.named_parameters()},
                               activation_policy=policy)

    def lease(self, block, dtype=None):
        torch = self.torch
        tensors = {block.parameter_names[name]: parameter.detach().to(dtype or parameter.dtype).clone()
                   for name, parameter in block.module.named_parameters()}
        return SimpleNamespace(tensors=tensors, version=0, released=False)

    def sink(self):
        gradients = {}
        return SimpleNamespace(parameter_version=lambda key: 0,
                               accumulate=lambda key, value: gradients.__setitem__(key, value),
                               gradients=gradients)

    def test_explicit_selection_uses_lease_precision_not_initial_fp32_parameters(self):
        torch = self.torch
        module = select(torch.nn.Linear(3, 2), recipe("bfloat16"))
        self.assertEqual(module.weight.dtype, torch.float32)
        block = self.block(module)
        call = Invocation("linear", block)
        specs = {key: ParameterSpec(key, dtype="bfloat16") for key in block.parameter_keys}
        resolved = resolve_invocation_precision((call,), specs)[0]
        self.assertEqual(resolved.precision.adapter, block.precision_profile)
        with self.assertRaisesRegex(ValueError, "disagrees with storage"):
            resolve_invocation_precision((call,), {key: replace(spec, dtype="float32") for key, spec in specs.items()})
        lease = self.lease(block, torch.bfloat16)
        value = torch.randn(4, 3, dtype=torch.bfloat16)
        record = block.forward(value, lease, 0)
        gradient = block.backward(record, torch.ones_like(record.output), lease, self.sink())
        self.assertEqual((record.output.dtype, gradient.dtype), (torch.bfloat16, torch.bfloat16))
        self.assertEqual(module.weight.dtype, torch.float32)

    def test_both_policies_preserve_forward_and_backward_arithmetic(self):
        torch = self.torch
        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                module = select(torch.nn.Linear(3, 2), recipe())
                block = self.block(module, policy)
                value = torch.randn(4, 3, requires_grad=True)
                expected = module(value)
                expected.sum().backward()
                lease, sink = self.lease(block), self.sink()
                record = block.forward(value.detach(), lease, 0)
                result = block.backward(record, torch.ones_like(record.output), lease, sink)
                torch.testing.assert_close(record.output, expected.detach())
                torch.testing.assert_close(result, value.grad)
                for name, parameter in module.named_parameters():
                    torch.testing.assert_close(sink.gradients[block.parameter_names[name]], parameter.grad)

    def test_wrong_runtime_weights_inputs_outputs_and_output_gradients_rejected(self):
        torch = self.torch
        block = self.block(select(torch.nn.Linear(3, 2), recipe()))
        value = torch.randn(4, 3)
        with self.assertRaisesRegex(ValueError, "weight.*dtype"):
            block.forward(value, self.lease(block, torch.bfloat16), 0)
        lease = self.lease(block)
        with self.assertRaisesRegex(ValueError, "activation input"):
            block.forward(value.to(torch.bfloat16), lease, 0)
        record = block.forward(value, lease, 0)
        with self.assertRaisesRegex(ValueError, "output gradient"):
            block.backward(record, torch.ones_like(record.output, dtype=torch.bfloat16), lease, self.sink())
        bad_output = replace(recipe(), forward=replace(recipe().forward, outputs={"activation": "bfloat16"}))
        wrong = self.block(select(torch.nn.Linear(3, 2), bad_output))
        with self.assertRaisesRegex(ValueError, "activation dtype"):
            wrong.forward(value, self.lease(wrong), 0)

    def test_retained_backward_rechecks_actual_lease_dtype(self):
        torch = self.torch
        block = self.block(select(torch.nn.Linear(3, 2), recipe()), "retain")
        lease = self.lease(block)
        record = block.forward(torch.randn(4, 3), lease, 0)
        lease.tensors[block.parameter_keys[0]] = lease.tensors[block.parameter_keys[0]].to(torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "weight.*dtype"):
            block.backward(record, torch.ones_like(record.output), lease, self.sink())

    def test_wrong_produced_gradient_precision_rejected_before_sink_accumulation(self):
        torch = self.torch
        for port in ("input_gradient", "weight_gradient"):
            with self.subTest(port=port):
                contract = recipe()
                outputs = {**contract.backward.outputs, port: "bfloat16"}
                contract = replace(contract, backward=replace(contract.backward, outputs=outputs))
                block = self.block(select(torch.nn.Linear(3, 2), contract))
                lease, sink = self.lease(block), self.sink()
                record = block.forward(torch.randn(4, 3), lease, 0)
                with self.assertRaisesRegex(ValueError, "gradient.*dtype"):
                    block.backward(record, torch.ones_like(record.output), lease, sink)
                self.assertEqual(sink.gradients, {})

    def test_changed_selection_requires_rebuilding_adapter(self):
        torch = self.torch
        module = select(torch.nn.Linear(3, 2), recipe(), recipe("bfloat16"))
        block = self.block(module)
        bind_component_contract(module, "bfloat16")
        with self.assertRaisesRegex(RuntimeError, "bindings changed"):
            block.forward(torch.randn(4, 3), self.lease(block), 0)
        with self.assertRaisesRegex(RuntimeError, "bindings changed"):
            resolve_invocation_precision((Invocation("block", block),),
                                         {key: ParameterSpec(key) for key in block.parameter_keys})

    def test_binding_drift_between_forward_and_backward_is_rejected(self):
        torch = self.torch
        module = select(torch.nn.Linear(3, 2), recipe(), recipe("bfloat16"))
        block = self.block(module)
        lease = self.lease(block)
        record = block.forward(torch.randn(4, 3), lease, 0)
        bind_component_contract(module, "bfloat16")
        with self.assertRaisesRegex(RuntimeError, "bindings changed"):
            block.backward(record, torch.ones_like(record.output), lease, self.sink())

    def test_inference_selection_and_conflicting_profile_rejected(self):
        torch = self.torch
        module = select(torch.nn.Linear(3, 2), recipe(modes=("training", "prefill")), mode="prefill")
        with self.assertRaisesRegex(ValueError, "training mode"):
            self.block(module)
        first = self.block(select(torch.nn.Linear(3, 2), recipe()))
        second = select(torch.nn.Linear(3, 2), recipe("bfloat16"))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            FunctionalBlock(second, {name: name for name, _ in second.named_parameters()},
                            precision_profile=first.precision_profile)

    def test_autocast_cannot_silently_change_a_selected_recipe(self):
        torch = self.torch
        block = self.block(select(torch.nn.Linear(3, 2), recipe()))
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaisesRegex(ValueError, "autocast disabled"):
            block.forward(torch.randn(4, 3), self.lease(block), 0)

    def test_embedding_integer_port_has_no_input_gradient(self):
        torch = self.torch
        module = select(torch.nn.Embedding(8, 3), recipe(token_dtype="int64"))
        block = self.block(module)
        lease = self.lease(block)
        record = block.forward(torch.tensor([1, 2]), lease, 0)
        self.assertIsNone(block.backward(record, torch.ones_like(record.output), lease, self.sink()))

    def test_composite_preserves_component_facts_without_guessing_outer_activation_ports(self):
        torch = self.torch
        module = torch.nn.Sequential(select(torch.nn.Linear(3, 3), recipe()),
                                     select(torch.nn.Linear(3, 3), recipe("bfloat16")))
        block = self.block(module)
        forward = block.precision_profile.phases["forward"].roles["local"]
        self.assertNotIn("activation", forward.inputs)
        self.assertNotIn("activation", forward.outputs)
        self.assertNotIn("weight", forward.inputs)
        self.assertEqual(forward.inputs["component:0:weight"], "float32")
        self.assertEqual(forward.inputs["component:1:weight"], "bfloat16")
        specs = {key: ParameterSpec(key, dtype="float32" if key.startswith("store.0.") else "bfloat16")
                 for key in block.parameter_keys}
        resolve_invocation_precision((Invocation("mixed", block),), specs)
        key = "store.1.weight"
        with self.assertRaisesRegex(ValueError, "disagrees with storage"):
            resolve_invocation_precision((Invocation("mixed", block),),
                                         {**specs, key: replace(specs[key], dtype="float32")})

    def test_rank_local_parameter_keys_do_not_change_common_profile_signature(self):
        torch = self.torch
        module = select(torch.nn.Linear(3, 2), recipe())
        first = self.block(module, key_prefix="experts.0.")
        second = self.block(module, key_prefix="experts.8.")
        self.assertEqual(first.precision_profile.signature, second.precision_profile.signature)
        changed = replace(recipe(), forward=replace(recipe().forward, recipe="test.component.forward.v2"))
        third = self.block(select(torch.nn.Linear(3, 2), changed))
        self.assertNotEqual(first.precision_profile.signature, third.precision_profile.signature)

    def test_unknown_component_parameter_ports_cannot_bypass_precision_checks(self):
        for phase, field, port in (("forward", "inputs", "weight:typo"),
                                   ("backward", "outputs", "weight_gradient:typo")):
            with self.subTest(port=port):
                contract = recipe()
                compute = getattr(contract, phase)
                compute = replace(compute, **{field: {**getattr(compute, field), port: "bfloat16"}})
                contract = replace(contract, **{phase: compute})
                with self.assertRaisesRegex(ValueError, "unknown parameter port"):
                    self.block(select(self.torch.nn.Linear(3, 2), contract))

    def test_only_outermost_binding_contributes_to_profile(self):
        torch = self.torch
        inner = select(torch.nn.Linear(3, 2), recipe("bfloat16"))
        outer = select(torch.nn.Sequential(inner), recipe())
        block = self.block(outer)
        inputs = block.precision_profile.phases["forward"].roles["local"].inputs
        self.assertEqual(inputs["weight"], "float32")
        self.assertFalse(any(name.startswith("component:") for name in inputs))

    def test_unbound_modules_keep_unknown_precision_and_metadata_only_compatibility(self):
        module = SimpleNamespace(named_parameters=lambda **_: (("w", object()),), named_buffers=lambda: ())
        self.assertIsNone(FunctionalBlock(module, {"w": "weight"}).precision_profile)
        self.assertIsNone(self.block(self.torch.nn.Linear(3, 2)).precision_profile)

    def marked(self, *, backends=("gloo", "nccl")):
        module = self.torch.nn.Linear(3, 2)
        group = GroupSpec("experts", "ep", (0, 1))
        module.parallel_group = group
        module.parallel_process_group = object()
        module.parallel_signature = "test.parallel.v1"
        requirement = ComponentCommunication(
            "ep", "native", "tierweave.parallel.forward.v1", "tierweave.parallel.backward.v1",
            backends=backends, forward=(AdapterCommunicationPrecision("tokens", "float32"),),
            backward=(AdapterCommunicationPrecision("gradients", "float32"),),
        )
        return select(module, recipe(communication=(requirement,)))

    def test_communication_requires_correct_adapter_and_binds_group_roles(self):
        module = self.marked()
        with self.assertRaisesRegex(ValueError, "dedicated"):
            self.block(module)
        with patch("tierweave.training.adapters.parallel._validate_process_group", return_value=module.parallel_process_group), \
                patch("torch.distributed.get_backend", return_value="gloo"):
            call = make_parallel_invocation_factory()("ep", module,
                {name: name for name, _ in module.named_parameters()}, activation_policy="recompute")
        profile = call.block.precision_profile
        self.assertEqual(dict(profile.rank_roles), {0: "local", 1: "local"})
        self.assertEqual(profile.phases["forward"].communication[0].name, "root:ep:tokens")
        specs = {key: ParameterSpec(key, dtype="float32") for key in call.block.parameter_keys}
        resolved = resolve_invocation_precision((call,), specs)
        resolved[0].plan.contract("forward")

    def test_bound_communication_backend_and_group_mismatch_rejected(self):
        module = self.marked(backends=("nccl",))
        with patch("tierweave.training.adapters.parallel._validate_process_group", return_value=module.parallel_process_group), \
                patch("torch.distributed.get_backend", return_value="gloo"), \
                self.assertRaisesRegex(ValueError, "backend is unsupported"):
            make_parallel_invocation_factory()("ep", module,
                {name: name for name, _ in module.named_parameters()}, activation_policy="recompute")
        module.parallel_group = GroupSpec("other", "ep", (0, 1))
        with self.assertRaisesRegex(ValueError, "group differs"):
            self.block(module)

    def test_parallel_unit_with_only_local_component_binding_still_has_participant_roles(self):
        torch = self.torch
        communicating = self.marked()
        del communicating._tierweave_component_binding
        local = select(torch.nn.Linear(2, 2), recipe())
        module = torch.nn.Sequential(communicating, local)
        with patch("tierweave.training.adapters.parallel._validate_process_group",
                   return_value=communicating.parallel_process_group):
            call = make_parallel_invocation_factory()("mixed", module,
                {name: name for name, _ in module.named_parameters()}, activation_policy="recompute")
        profile = call.block.precision_profile
        self.assertEqual(dict(profile.rank_roles), {0: "local", 1: "local"})
        profile.validate_participants((0, 1), phase="backward", replay=True)

    def test_default_gpt_catalog_bindings_execute_bf16_leases_for_both_policies(self):
        from tierweave.modeling.gpt import GPTConfig, build_gpt
        from tierweave.training.adapters.gpt import gpt_invocations

        torch = self.torch
        config = GPTConfig(vocab_size=19, max_seq_len=8, num_layers=2,
                           hidden_size=8, num_heads=2, intermediate_size=16)
        model = build_gpt(config)
        selected_kinds = set()
        for _, component in model.named_modules():
            info = getattr(component, "_tierweave_component_info", None)
            if info is not None:
                selected_kinds.add(info.kind)
                name = "int64-bfloat16" if info.kind == "embedding" else "bfloat16"
                bind_component_contract(component, name)
        self.assertEqual(selected_kinds, {"embedding", "attention", "mlp", "norm", "head"})
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        reference = build_gpt(config).to(dtype=torch.bfloat16)
        reference.load_state_dict(model.state_dict())
        tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int64)
        expected = reference(tokens)
        upstream = torch.randn_like(expected)
        expected.backward(upstream)
        expected_gradients = {name: parameter.grad for name, parameter in reference.named_parameters()}
        specs = {name: ParameterSpec(name, dtype="bfloat16") for name, _ in model.named_parameters()}
        for policy in ("recompute", "retain"):
            with self.subTest(policy=policy):
                calls = resolve_invocation_precision(gpt_invocations(model, activation_policy=policy), specs)
                self.assertEqual(len(calls), config.num_layers + 2)
                self.assertTrue(all(call.precision.adapter is not None for call in calls))
                embedding_ports = calls[0].precision.adapter.phases["forward"].roles["local"].inputs
                self.assertEqual(embedding_ports["activation"], "int64")
                block_ports = calls[1].precision.adapter.phases["forward"].roles["local"].inputs
                self.assertNotIn("activation", block_ports)
                self.assertEqual(block_ports["component:attention:activation"], "bfloat16")
                value, records, leases = tokens, [], []
                for call in calls:
                    lease = self.lease(call.block, torch.bfloat16)
                    record = call.block.forward(value, lease, 0)
                    self.assertEqual(record.output.dtype, torch.bfloat16)
                    records.append(record)
                    leases.append(lease)
                    value = record.output
                torch.testing.assert_close(value, expected.detach())
                gradient, sink = upstream, self.sink()
                for call, record, lease in reversed(tuple(zip(calls, records, leases))):
                    gradient = call.block.backward(record, gradient, lease, sink)
                    record.release()
                self.assertIsNone(gradient)
                self.assertEqual(set(sink.gradients), set(expected_gradients))
                for name, expected_gradient in expected_gradients.items():
                    self.assertEqual(sink.gradients[name].dtype, torch.bfloat16)
                    torch.testing.assert_close(sink.gradients[name], expected_gradient)
                self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
