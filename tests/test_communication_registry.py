"""Communication metadata is inert, correlated and independent of selection state."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.communication import (
    CommunicationConditions, CommunicationImplementation, bind_communication,
    get_communication_implementation, list_communication_implementations,
    register_communication_implementation, resolve_communication_implementation,
)
from tierweave.core.communication import GroupSpec, P2PTransfer


def _provider():
    return SimpleNamespace(get_backend=lambda group: "gloo", get_process_group_ranks=lambda group: [2, 5],
                           get_rank=lambda group: 0, ReduceOp=SimpleNamespace(SUM="sum", MAX="max"),
                           all_reduce=Mock(), all_gather=Mock(), barrier=Mock(),
                           isend=object(), irecv=object(),
                           P2POp=lambda operation, tensor, peer, group: (operation, tensor, peer, group),
                           batch_isend_irecv=Mock(return_value=(object(), object())))


class _Tensor:
    def __init__(self, dtype="torch.float32", shape=(2,), contiguous=True):
        self.dtype, self.shape, self.ndim = dtype, shape, len(shape)
        self.device = SimpleNamespace(type="cpu")
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


class CommunicationRegistryTests(unittest.TestCase):
    def test_graph_filter_preserves_transport_split_and_async_conditions(self):
        captured = CommunicationConditions("nccl", ("cuda",), ("bfloat16",),
                                            async_modes=(False,), native_graph_backends=("cuda_graph",))
        variable = replace(captured, split_modes=("variable",), native_graph_backends=())
        cpu = CommunicationConditions("gloo", ("cpu",), ("float32",))
        info = CommunicationImplementation("test.graph_conditions", "test.graph_operation", "test.provider",
                                           (captured, variable, cpu), "test.graph_operation.v1")
        request = {"backend": "nccl", "device": "cuda", "dtype": "bfloat16"}
        self.assertTrue(info.supports(**request, native_graph_backend="cuda_graph"))
        self.assertTrue(info.supports(**request, split_mode="variable"))
        self.assertFalse(info.supports(**request, split_mode="variable", native_graph_backend="cuda_graph"))
        self.assertFalse(info.supports(**request, async_op=True, native_graph_backend="cuda_graph"))
        self.assertFalse(info.supports(backend="gloo", device="cpu", dtype="float32", native_graph_backend="cuda_graph"))
        with self.assertRaises(ValueError):
            info.require(**request, split_mode="variable", native_graph_backend="cuda_graph")
        register_communication_implementation(info, lambda *_: None)
        self.assertEqual(list_communication_implementations(operation=info.operation, **request,
                                                            native_graph_backend="cuda_graph"), (info,))
        self.assertEqual(list_communication_implementations(operation=info.operation, **request,
                         split_mode="variable", native_graph_backend="cuda_graph"), ())

    def test_graph_conditions_freeze_and_invalidate_metadata_identity(self):
        original = CommunicationConditions("nccl", ("cuda",), ("float32",))
        candidates = ["cuda_graph"]
        captured = replace(original, native_graph_backends=candidates)
        candidates.clear()
        self.assertEqual(original.native_graph_backends, ())
        self.assertEqual(captured.native_graph_backends, ("cuda_graph",))
        self.assertNotEqual(original.signature, captured.signature)
        self.assertEqual(captured.to_dict()["native_graph_backends"], ["cuda_graph"])
        for invalid in ("cuda_graph", ("",), ("cuda_graph", "cuda_graph")):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                replace(original, native_graph_backends=invalid)
        with self.assertRaises(ValueError):
            captured.matches(backend="nccl", device="cuda", dtype="float32", native_graph_backend="")

    def test_catalogue_import_and_export_do_not_import_torch(self):
        code = """import json,sys
from tierweave.communication import list_communication_backends,list_communication_implementations
print(json.dumps({'backends':[x.to_dict() for x in list_communication_backends()],
                  'implementations':[x.to_dict() for x in list_communication_implementations()]}))
assert 'torch' not in sys.modules
"""
        result = subprocess.run([sys.executable, "-B", "-c", code],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        catalogue = json.loads(result.stdout)
        self.assertEqual({item["name"] for item in catalogue["backends"]}, {"nccl", "gloo"})
        self.assertIn("deep_ep.dispatch", {item["name"] for item in catalogue["implementations"]})

    def test_correlated_conditions_reject_unknown_topology_and_cross_product(self):
        info = CommunicationImplementation("test.correlated", "test.operation", "test.provider", (
            CommunicationConditions("gloo", ("cpu",), ("float32",), topologies=("single_host",)),
            CommunicationConditions("nccl", ("cuda",), ("bfloat16",), min_group_size=2)),
            "test.operation.v1")
        self.assertTrue(info.supports(backend="gloo", device="cpu", dtype="float32", topology="single_host"))
        self.assertFalse(info.supports(backend="gloo", device="cpu", dtype="float32"))
        self.assertFalse(info.supports(backend="nccl", device="cpu", dtype="bfloat16", group_size=2))
        self.assertFalse(info.supports(backend="nccl", device="cuda", dtype="bfloat16", group_size=1))
        self.assertFalse(info.supports(backend="nccl", device="cuda", dtype="bfloat16"))
        self.assertEqual(json.loads(json.dumps(info.to_dict()))["name"], "test.correlated")
        json.dumps(info.signature)

    def test_alternative_implementation_preserves_the_operation_semantics(self):
        base = get_communication_implementation("torch_all_reduce")
        invalid = replace(base, name="test.changed_all_reduce", semantics="test.different_math.v1")
        with self.assertRaisesRegex(ValueError, "semantic identity"):
            register_communication_implementation(invalid, lambda *_: None)
        self.assertEqual(resolve_communication_implementation("all_reduce", "gloo").info, base)
        functional = get_communication_implementation("torch_differentiable_all_to_all")
        self.assertEqual(functional.semantics, get_communication_implementation("torch_all_to_all").semantics)

    def test_declared_native_and_reference_variants_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "No registered"):
            resolve_communication_implementation("reduce_scatter", "gloo")
        explicit = resolve_communication_implementation("reduce_scatter", "gloo", name="torch_all_reduce_slice")
        self.assertEqual(explicit.info.operation, "reduce_scatter")
        self.assertFalse(explicit.info.supports(backend="gloo", device="cpu", dtype="float32", reduction="sum", async_op=True))
        self.assertEqual(list_communication_implementations(operation="all_gather", backend="gloo",
                         device="cpu", dtype="float64")[0].name, "torch_all_gather")

    def test_selected_callable_is_prepared_and_source_mapping_is_not_retained(self):
        calls = []
        info = replace(get_communication_implementation("torch_all_reduce"), name="test.prepared_all_reduce",
                       coalescing_compatible=False)
        register_communication_implementation(info, lambda context, tensor, **kwargs: calls.append((tensor, kwargs)))
        settings = {"all_reduce": info.name}
        provider = _provider()
        bound = bind_communication(object(), group_spec=GroupSpec("tp", "tp", (2, 5)),
            implementations=settings, operations=("all_reduce",), dist_module=provider)
        settings["all_reduce"] = "missing"
        with patch("tierweave.communication.registry.resolve_communication_implementation", side_effect=AssertionError("warm lookup")), \
             patch("tierweave.communication.binding.resolve_communication_implementation", side_effect=AssertionError("warm lookup")):
            bound.all_reduce(_Tensor(), async_op=True)
            bound.all_reduce(_Tensor(), op="max")
        self.assertEqual(len(calls), 2)
        self.assertFalse(bound.coalescing_compatible)
        self.assertEqual(bound.implementations["all_reduce"], info.name)
        with self.assertRaises(TypeError):
            bound.implementations["all_reduce"] = "other"
        json.dumps(bound.signature)

    def test_mismatched_backend_members_operation_and_payload_fail_before_native_call(self):
        provider, group = _provider(), object()
        for kwargs in ({"backend": "nccl"}, {"group_spec": GroupSpec("other", "tp", (0, 1))},
                       {"operations": ("all_reduce",), "implementations": {"all_reduce": "torch_broadcast"}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bind_communication(group, dist_module=provider, **kwargs)
        bound = bind_communication(group, dist_module=provider, operations=("all_reduce", "all_gather"))
        for tensor in (_Tensor("torch.int16"), _Tensor(contiguous=False)):
            with self.assertRaises(ValueError):
                bound.all_reduce(tensor)
        with self.assertRaises(ValueError):
            bound.all_gather([_Tensor()], _Tensor())
        with self.assertRaises(TypeError):
            bound.all_reduce(_Tensor(), async_op=1)
        provider.all_reduce.assert_not_called()
        provider.all_gather.assert_not_called()

    def test_p2p_messages_can_have_different_dtypes(self):
        provider = _provider()
        bound = bind_communication(object(), dist_module=provider, operations=("p2p",))
        transfers = (P2PTransfer("send", _Tensor("torch.float32"), 5),
                     P2PTransfer("recv", _Tensor("torch.int64"), 5))
        self.assertEqual(len(bound.batch_p2p(transfers)), 2)
        self.assertEqual(provider.batch_isend_irecv.call_count, 1)

    def test_barrier_enforces_declared_completion(self):
        base = get_communication_implementation("torch_barrier")
        info = replace(base, name="test.blocking_barrier", conditions=tuple(
            replace(item, async_modes=(False,)) for item in base.conditions))
        execute = Mock()
        register_communication_implementation(info, execute)
        bound = bind_communication(object(), dist_module=_provider(), operations=("barrier",),
                                   implementations={"barrier": info.name})
        with self.assertRaisesRegex(ValueError, "completion mode"):
            bound.barrier(async_op=True)
        execute.assert_not_called()
        bound.barrier()
        execute.assert_called_once()

    def test_default_torch_binding_does_not_select_external_routing(self):
        bound = bind_communication(object(), dist_module=_provider())
        self.assertNotIn("dispatch", bound.implementations)
        self.assertNotIn("combine", bound.implementations)


if __name__ == "__main__":
    unittest.main()
