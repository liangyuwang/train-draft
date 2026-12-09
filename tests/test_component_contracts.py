"""Queryable component precision combinations and explicit communication binding."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest

from tierweave.core import GroupSpec
from tierweave.core.precision import AdapterCommunicationPrecision, AdapterComputePrecision
from tierweave.modeling.gpt.components import (
    ComponentInfo, bind_component_contract, get_component_binding, get_component_info,
    list_components, register_component,
)
from tierweave.modeling.gpt.components.contracts import (
    BoundComponentContract, ComponentCommunication, ComponentContract,
)


ROOT = Path(__file__).resolve().parents[1]


def recipe(name="bf16", dtype="bfloat16", *, modes=("training", "prefill"),
           output_dtype=None, communication=()):
    output_dtype = dtype if output_dtype is None else output_dtype
    return ComponentContract(
        name=name, modes=modes,
        forward=AdapterComputePrecision(
            "test.component.forward.v1", inputs={"activation": dtype, "weight": dtype},
            outputs={"activation": output_dtype},
            guarantees={"matmul_accumulation": "backend_defined", "normalization": "float32"},
        ),
        backward=AdapterComputePrecision(
            "test.component.backward.v1", inputs={"output_gradient": output_dtype, "weight": dtype},
            outputs={"input_gradient": dtype, "weight_gradient": dtype},
            guarantees={"weight_gradient_accumulation": "backend_defined"},
        ) if "training" in modes else None,
        communication=communication,
    )


def transport(group="ep", adapter="native"):
    return ComponentCommunication(
        group=group, adapter=adapter,
        forward_protocol="tierweave.parallel.forward.v1",
        backward_protocol="tierweave.parallel.backward.v1",
        backends=("gloo", "nccl"),
        forward=(AdapterCommunicationPrecision("activation", "bfloat16"),
                 AdapterCommunicationPrecision("indices", "int64")),
        backward=(AdapterCommunicationPrecision("input_gradient", "bfloat16", reduction="sum",
                                                 reduction_dtype="backend_defined"),),
    )


def info(*records, name="contract_example", modes=("training", "prefill")):
    return ComponentInfo("mlp", name, modes=modes, contracts=records)


class ComponentContractQueryTests(unittest.TestCase):
    def test_graph_capabilities_preserve_mode_and_precision_correlations(self):
        training = recipe("training", modes=("training",))
        decode = replace(recipe("decode", modes=("decode",)), native_graph_backends=("cuda_graph",))
        fp32 = recipe("fp32", "float32", modes=("decode",))
        declared = info(training, decode, fp32, modes=("training", "decode"))
        self.assertEqual(declared.find_contracts(native_graph_backend="cuda_graph"), (decode,))
        self.assertEqual(declared.find_contracts(mode="training", native_graph_backend="cuda_graph"), ())
        self.assertEqual(declared.find_contracts(inputs={"activation": "float32"},
                                                native_graph_backend="cuda_graph"), ())
        self.assertEqual(declared.find_contracts(mode="training"), (training,))
        self.assertEqual(ComponentInfo("mlp", "unknown_graph").find_contracts(native_graph_backend="cuda_graph"), ())
        factory = register_component("mlp", "test_graph_correlations", modes=declared.modes,
                                     contracts=declared.contracts)(lambda cfg: None)
        selected = get_component_info("mlp", factory)
        self.assertIn(selected, list_components("mlp", mode="decode", native_graph_backend="cuda_graph"))
        self.assertNotIn(selected, list_components("mlp", mode="training", native_graph_backend="cuda_graph"))
        self.assertNotIn(selected, list_components("mlp", input_dtype="float32", native_graph_backend="cuda_graph"))
        with self.assertRaises(ValueError):
            declared.find_contracts(native_graph_backend="")
        with self.assertRaises(ValueError):
            list_components(native_graph_backend="")

    def test_graph_declaration_is_immutable_and_part_of_execution_identity(self):
        candidates = ["cuda_graph"]
        original = recipe()
        declared = replace(original, native_graph_backends=candidates)
        candidates.clear()
        self.assertEqual(original.native_graph_backends, ())
        self.assertEqual(declared.native_graph_backends, ("cuda_graph",))
        self.assertNotEqual(original.signature, declared.signature)
        self.assertEqual(declared.to_dict()["native_graph_backends"], ["cuda_graph"])
        for invalid in ("cuda_graph", ("",), ("cuda_graph", "cuda_graph")):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                replace(original, native_graph_backends=invalid)
        with self.assertRaises(ValueError):
            replace(declared, backward=None)

    def test_graph_catalogue_marks_only_explicit_recipes(self):
        for kind, name in (("mlp", "gelu"), ("mlp", "swiglu"), ("norm", "rms_norm"), ("head", "linear")):
            with self.subTest(kind=kind, name=name):
                declared = get_component_info(kind, name)
                for mode in declared.modes:
                    self.assertTrue(declared.find_contracts(mode=mode, native_graph_backend="cuda_graph"))
        for kind, name in (("attention", "sdpa"), ("mlp", "expert_parallel"),
                           ("norm", "torch_rms_norm"), ("norm", "liger_rms_norm")):
            with self.subTest(kind=kind, name=name):
                self.assertEqual(get_component_info(kind, name).find_contracts(native_graph_backend="cuda_graph"), ())

    def test_flashinfer_prepared_math_graphs_preserve_inference_only_admission(self):
        for family in ("fp8", "nvfp4"):
            for quantized in ("", "_quantized"):
                names = (("head", f"flashinfer_{family}{quantized}"),
                         *(("mlp", f"flashinfer_{family}{quantized}_{kind}")
                           for kind in ("gelu", "swiglu", "moe")))
                for kind, name in names:
                    with self.subTest(kind=kind, name=name):
                        declaration = get_component_info(kind, name)
                        for mode in ("prefill", "decode"):
                            self.assertTrue(declaration.find_contracts(mode=mode, native_graph_backend="cuda_graph"))
                        self.assertEqual(declaration.find_contracts(mode="training", native_graph_backend="cuda_graph"), ())

    def test_precision_filters_preserve_correlations_and_modes(self):
        low, high = recipe(), recipe("fp32", "float32")
        decode = recipe("decode_cast", modes=("decode",), output_dtype="float32")
        declared = info(low, high, decode, modes=("training", "prefill", "decode"))
        self.assertEqual(declared.find_contracts(mode="training", inputs={"activation": "bfloat16"}), (low,))
        self.assertEqual(declared.find_contracts(mode="training", inputs={"activation": "bfloat16"},
                                                outputs={"activation": "float32"}), ())
        self.assertEqual(declared.find_contracts(mode="decode", inputs={"activation": "bfloat16"},
                                                outputs={"activation": "float32"}), (decode,))
        self.assertEqual(declared.find_contracts(inputs={"activation": "bfloat16", "weight": "float32"}), ())
        self.assertEqual(declared.find_contracts(inputs={"missing_port": "bfloat16"}), ())
        self.assertIs(declared.get_contract("fp32", mode="training"), high)
        for name, mode in (("absent", None), ("bf16", "decode")):
            with self.subTest(name=name, mode=mode), self.assertRaises(ValueError):
                declared.get_contract(name, mode=mode)
        with self.assertRaises(ValueError):
            declared.find_contracts(mode="train")

    def test_catalogue_filters_match_one_complete_record(self):
        name = "test_contract_correlated_catalogue"
        records = (recipe(), recipe("fp32", "float32"))
        factory = register_component("mlp", name, modes=("training", "prefill"), contracts=records)(lambda cfg: None)
        selected = get_component_info("mlp", factory)
        self.assertIn(selected, list_components("mlp", mode="training", input_dtype="bfloat16",
                                                output_dtype="bfloat16", weight_dtype="bfloat16"))
        self.assertNotIn(selected, list_components("mlp", mode="training", input_dtype="bfloat16",
                                                   output_dtype="float32"))
        self.assertNotIn(selected, list_components("mlp", input_dtype="bfloat16", weight_dtype="float32"))

    def test_unknown_contracts_do_not_mean_local_or_all_precisions(self):
        unknown = ComponentInfo("mlp", "test_unknown_contract")
        known = info(recipe())
        self.assertIsNone(unknown.contracts)
        self.assertEqual(unknown.find_contracts(inputs={"activation": "float32"}), ())
        self.assertIsNone(unknown.to_dict()["contracts"])
        self.assertEqual(known.contracts[0].communication, ())
        with self.assertRaises(ValueError):
            unknown.get_contract("fp32")
        registered = "test_unknown_precision_filter"
        register_component("mlp", registered)(lambda cfg: None)
        self.assertFalse(any(row.name == registered for row in list_components("mlp", input_dtype="float32")))

    def test_modes_backward_and_names_cannot_be_incomplete_or_ambiguous(self):
        record = recipe()
        with self.assertRaises(ValueError):
            replace(record, backward=None)
        with self.assertRaises(ValueError):
            info(record, record)
        with self.assertRaises(ValueError):
            info(record, modes=("training", "prefill", "decode"))
        with self.assertRaises(ValueError):
            info()
        with self.assertRaises(ValueError):
            replace(record, modes=("train",))
        with self.assertRaises(ValueError):
            replace(record, communication=(transport(), transport()))

    def test_records_copy_freeze_and_serialize_core_precision_maps(self):
        inputs = {"activation": "bfloat16", "weight": "bfloat16"}
        compute = AdapterComputePrecision("test.immutable.v1", inputs=inputs,
                                          outputs={"activation": "bfloat16"},
                                          guarantees={"accumulation": "unknown"})
        record = replace(recipe(), forward=compute)
        declared = info(record)
        signature = record.signature
        inputs["activation"] = "float32"
        self.assertEqual(record.signature, signature)
        with self.assertRaises(FrozenInstanceError):
            record.autocast = "changed"
        with self.assertRaises(TypeError):
            record.forward.inputs["activation"] = "float32"
        document = declared.to_dict()
        self.assertEqual(json.loads(json.dumps(document)), document)
        self.assertIn("backend_defined", json.dumps(document))
        self.assertIn("unknown", json.dumps(document))
        document["contracts"][0]["forward"]["inputs"]["activation"] = "float32"
        self.assertEqual(record.forward.inputs["activation"], "bfloat16")

    def test_all_builtin_modes_have_typed_precision_and_explicit_communication(self):
        # A subprocess observes just the builtin catalogue, independent of test
        # order and custom registrations in other test classes.
        source = """
            import json
            from tierweave.modeling.gpt.components import list_components
            for info in list_components():
                assert info.contracts, (info.kind, info.name)
                for mode in info.modes:
                    variants = info.find_contracts(mode=mode)
                    assert variants, (info.name, mode)
                    for record in variants:
                        assert record.forward.inputs and record.forward.outputs, (info.name, record.name)
                        assert isinstance(record.communication, tuple), info.name
                        if mode == 'training':
                            assert record.backward is not None, info.name
                json.dumps(info.to_dict())
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class ComponentContractBindingTests(unittest.TestCase):
    @staticmethod
    def module(*, communicating=False, adapter="native"):
        communication = (transport(adapter=adapter),) if communicating else ()
        module = SimpleNamespace(_tierweave_component_info=info(recipe(communication=communication)))
        if communicating:
            module.parallel_group = GroupSpec("experts/model", "module", (0, 2))
            module.parallel_process_group = object()
            module.parallel_signature = "test.explicit-layout.v1"
            module.parallel_adapter = adapter
        return module

    def test_local_binding_does_not_inspect_parameter_or_input_dtypes(self):
        module = self.module()

        def forbidden():
            raise AssertionError("Static binding must not infer precision from construction-time parameters")

        module.parameters = forbidden
        module.dtype = "float32"
        self.assertIsNone(get_component_binding(module))
        bound = bind_component_contract(module, "bf16", mode="training")
        self.assertIsInstance(bound, BoundComponentContract)
        self.assertIs(get_component_binding(module), bound)
        self.assertEqual(bound.contract.forward.inputs["weight"], "bfloat16")
        self.assertEqual(bound.mode, "training")
        self.assertEqual(dict(bound.groups), {})

    def test_group_binding_is_explicit_immutable_and_contains_no_live_handle(self):
        module = self.module(communicating=True)
        bound = bind_component_contract(module, "bf16")
        self.assertEqual(dict(bound.groups), {"ep": module.parallel_group})
        groups = {"ep": module.parallel_group}
        explicit = bind_component_contract(module, "bf16", groups=groups)
        groups.clear()
        self.assertEqual(explicit.signature, bound.signature)
        with self.assertRaises(TypeError):
            explicit.groups["ep"] = GroupSpec("other", "ep", (0, 2))
        encoded = json.dumps(explicit.to_dict())
        self.assertIn("experts/model", encoded)
        self.assertNotIn("parallel_process_group", encoded)
        self.assertNotIn("object at", encoded)

    def test_missing_mismatched_extra_and_multigroup_bindings_are_rejected(self):
        module = self.module(communicating=True)
        wrong = GroupSpec("other", "ep", (0, 2))
        for groups in ({}, {"ep": wrong}, {"other": module.parallel_group},
                       {"ep": module.parallel_group, "extra": module.parallel_group}):
            with self.subTest(groups=groups), self.assertRaises((TypeError, ValueError)):
                bind_component_contract(module, "bf16", groups=groups)
        module.parallel_adapter = "deep_ep"
        with self.assertRaises(ValueError):
            bind_component_contract(module, "bf16")
        absent = SimpleNamespace(_tierweave_component_info=self.module(communicating=True)._tierweave_component_info)
        with self.assertRaises(ValueError):
            bind_component_contract(absent, "bf16", groups={"ep": wrong})
        multiple = replace(recipe(), communication=(transport("ep"), transport("cp")))
        module = self.module(communicating=True)
        module._tierweave_component_info = info(multiple)
        declared = BoundComponentContract(multiple, "training",
                                          {"ep": module.parallel_group, "cp": module.parallel_group})
        self.assertEqual(set(declared.groups), {"ep", "cp"})
        with self.assertRaises(ValueError):
            bind_component_contract(module, "bf16", groups={"ep": module.parallel_group, "cp": module.parallel_group})

    def test_unknown_and_false_local_declarations_cannot_bind(self):
        for module in (SimpleNamespace(), SimpleNamespace(_tierweave_component_info=ComponentInfo("mlp", "unknown"))):
            with self.subTest(module=module), self.assertRaises((TypeError, ValueError)):
                bind_component_contract(module, "bf16")
        marked = self.module(communicating=True)
        marked._tierweave_component_info = info(recipe())
        with self.assertRaises(ValueError):
            bind_component_contract(marked, "bf16")
        custom = self.module()
        custom._tierweave_contracts_unknown = True
        with self.assertRaises(ValueError):
            bind_component_contract(custom, "bf16")

    def test_existing_binding_cannot_hide_changed_group_markers(self):
        module = self.module(communicating=True)
        bind_component_contract(module, "bf16")
        module.parallel_group = GroupSpec("replacement", "module", (0, 2))
        with self.assertRaises(ValueError):
            get_component_binding(module)

    def test_local_binding_cannot_hide_parallel_or_unknown_descendants(self):
        for child in (self.module(communicating=True),
                      SimpleNamespace(_tierweave_contracts_unknown=True)):
            with self.subTest(child=child):
                parent = self.module()
                parent.named_modules = lambda: iter((("", parent), ("wrapper.child", child)))
                with self.assertRaises(ValueError):
                    bind_component_contract(parent, "bf16")

    def test_single_group_binding_checks_nested_communication_and_unknown_experts(self):
        parent = self.module(communicating=True)
        child = self.module(communicating=True)
        # Native CP and EP implementations can use distinct signatures while
        # sharing the selected group and adapter. No native handle is probed.
        child.parallel_signature = "test.another-native-algorithm.v1"
        del child.parallel_adapter  # Missing marker explicitly defaults to native.
        parent.named_modules = lambda: iter((("", parent), ("experts.child", child)))
        bound = bind_component_contract(parent, "bf16")
        self.assertIs(get_component_binding(parent), bound)
        for marker, value in (("parallel_group", GroupSpec("other", "module", (0, 2))),
                              ("parallel_adapter", "deep_ep"),
                              ("_tierweave_contracts_unknown", True)):
            with self.subTest(marker=marker):
                child = self.module(communicating=True)
                setattr(child, marker, value)
                with self.assertRaises(ValueError):
                    bind_component_contract(parent, "bf16")

    def test_existing_binding_cannot_hide_nested_group_drift_or_new_communication(self):
        parent = self.module(communicating=True)
        child = self.module(communicating=True)
        parent.named_modules = lambda: iter((("", parent), ("experts.child", child)))
        bind_component_contract(parent, "bf16")
        child.parallel_group = GroupSpec("replacement", "module", (0, 2))
        with self.assertRaises(ValueError):
            get_component_binding(parent)
        parent = self.module()
        child = SimpleNamespace()
        parent.named_modules = lambda: iter((("", parent), ("wrapper.child", child)))
        bind_component_contract(parent, "bf16")
        child.parallel_group = GroupSpec("new", "module", (0, 2))
        with self.assertRaises(ValueError):
            get_component_binding(parent)

    def test_catalogue_query_and_binding_do_not_import_dependencies_or_create_groups(self):
        source = """
            import json, sys
            from types import SimpleNamespace
            class NoRuntime:
                def find_spec(self, fullname, path=None, target=None):
                    root = fullname.split('.')[0]
                    if root in {'torch','triton','fla','sonicmoe','deep_ep','deep_gemm','flash_comm'}:
                        raise AssertionError('Dependency import: ' + fullname)
                    if fullname.startswith(('tierweave.runtime', 'tierweave.training')):
                        raise AssertionError('Layer import: ' + fullname)
            sys.meta_path.insert(0, NoRuntime())
            from tierweave.core import GroupSpec
            from tierweave.modeling.gpt.components import (
                get_component_info, bind_component_contract, list_components,
            )
            info = get_component_info('mlp', 'deep_ep_deepgemm')
            selected = info.find_contracts(mode='training', inputs={'weight':'bfloat16'})[0]
            module = SimpleNamespace(_tierweave_component_info=info,
                                     parallel_group=GroupSpec('ep', 'module', (0, 1)),
                                     parallel_process_group=object(),
                                     parallel_signature='test.bf16.ep.v1', parallel_adapter='deep_ep')
            bound = bind_component_contract(module, selected.name)
            assert bound.groups
            json.dumps(bound.to_dict())
            for info in list_components(mode='training', input_dtype='bfloat16', output_dtype='bfloat16'):
                json.dumps(info.to_dict())
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(source)],
                                cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
