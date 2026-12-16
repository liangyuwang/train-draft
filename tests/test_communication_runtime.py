"""Shared implementation selection preserves runtime routing and completion."""
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.communication import catalog
from tierweave.communication.binding import bind_communication
from tierweave.communication.contracts import CommunicationBackend
from tierweave.communication.registry import (
    get_communication_implementation, register_communication_backend, register_communication_implementation,
    resolve_communication_implementation,
)
from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology, P2PTransfer
from tierweave.core.graph import Lane, TaskContext
from tierweave.runtime.distributed import Communicator, ProcessGroups
from tierweave.runtime.communication_policy import CommunicationCapability


@dataclass(frozen=True)
class _Device:
    type: str = "cpu"


class _Tensor:
    def __init__(self, dtype="float32"):
        self.dtype = "torch." + dtype
        self.device = _Device()
        self.shape = (4,)
        self.ndim = 1

    def is_contiguous(self):
        return True


class _Work:
    def __init__(self, events, name):
        self.events, self.name = events, name

    def wait(self):
        self.events.append(("wait", self.name))


def _custom_all_reduce(bound, tensor, *, op="sum", async_op=False):
    bound.dist.events.append(("selected", bound.group, op))
    return bound.dist.all_reduce(tensor, op=op, group=bound.group, async_op=async_op)


register_communication_implementation(replace(get_communication_implementation("torch_all_reduce"),
    name="test.runtime.selected_all_reduce", coalescing_compatible=False), _custom_all_reduce)
register_communication_implementation(replace(get_communication_implementation("torch_all_reduce"),
    name="test.runtime.local_all_reduce", conditions=tuple(
        replace(condition, topologies=("same_node",))
        for condition in get_communication_implementation("torch_all_reduce").conditions),
    coalescing_compatible=False), _custom_all_reduce)
register_communication_implementation(replace(get_communication_implementation("torch_all_reduce"),
    name="test.runtime.synchronous_all_reduce", conditions=tuple(
        replace(condition, async_modes=(False,))
        for condition in get_communication_implementation("torch_all_reduce").conditions),
    coalescing_compatible=False), _custom_all_reduce)


class CommunicationRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.torch, self.dist = ModuleType("torch"), ModuleType("torch.distributed")
        self.torch.distributed = self.dist
        self.world = SimpleNamespace(ranks=(0, 1), backend="gloo")
        self.dist.group = SimpleNamespace(WORLD=self.world)
        self.dist.is_initialized = lambda: True
        self.dist.get_rank = lambda group=None: 0
        self.dist.get_world_size = lambda group=None: len((group or self.world).ranks)
        self.dist.all_gather_object = lambda outputs, packet, **kw: outputs.__setitem__(slice(None), [packet] * len(outputs))
        self.dist.get_backend = lambda group: group.backend
        self.dist.get_process_group_ranks = lambda group: list(group.ranks)
        self.dist.ReduceOp = SimpleNamespace(SUM="sum", MAX="max")
        self.dist.events = self.events
        self.dist.all_reduce = lambda tensor, **kw: self._submit("all_reduce", **kw)
        self.dist.reduce = lambda tensor, **kw: self._submit("reduce", **kw)
        self.dist.broadcast = lambda tensor, **kw: self._submit("broadcast", **kw)
        self.dist.barrier = lambda **kw: self._submit("barrier", **kw)
        self.dist.isend = object()
        self.dist.irecv = object()
        self.dist.P2POp = lambda operation, tensor, peer, group: (operation, tensor, peer, group)
        self.dist.batch_isend_irecv = lambda operations: [self._submit("p2p", operation=op) for op in operations]
        self.dist.new_group = self._create
        self.dist.destroy_process_group = lambda handle: self.events.append(("destroy", handle))
        change = patch.dict("sys.modules", {"torch": self.torch, "torch.distributed": self.dist})
        change.start()
        self.addCleanup(change.stop)
        self.topology = ParallelTopology(GroupRegistry(2, (
            GroupSpec("left", "module", (0, 1)), GroupSpec("right", "module", (0, 1)))))

    def _submit(self, name, **kwargs):
        self.events.append((name, kwargs))
        return _Work(self.events, name)

    def _create(self, *, ranks, backend, **kwargs):
        result = SimpleNamespace(ranks=tuple(ranks), backend=backend)
        self.events.append(("create", result))
        return result

    def groups(self):
        handles = {group.name: SimpleNamespace(ranks=group.ranks, backend="gloo") for group in self.topology.groups()}
        return ProcessGroups(self.topology, 0, handles, "gloo")

    def context(self, lane=Lane.COMM):
        return TaskContext("communication", {}, None, lane=lane, communication_order=0)

    def test_group_backend_overrides_are_explicit_and_lifecycle_stays_runtime_owned(self):
        with patch("tierweave.runtime.distributed.prepare_nccl_environment", return_value=CommunicationCapability(False, "test")):
            groups = ProcessGroups.create(self.topology, backend="gloo", warmup=False,
                group_backends={"world": "gloo", "right": "nccl"})
        self.assertEqual(groups.group_backends["world"], "gloo")
        self.assertEqual(groups.group_backends["left"], "gloo")
        self.assertEqual(groups.group_backends["right"], "nccl")
        self.assertEqual(groups.requested_backends, {"world": "gloo", "right": "nccl"})
        with self.assertRaises(TypeError):
            groups.group_backends["left"] = "nccl"
        groups.close()
        self.assertEqual(len([event for event in self.events if event[0] == "destroy"]), len(self.topology.groups()) - 1)
        self.assertFalse(any(event[1] is self.world for event in self.events if event[0] == "destroy"))

    def test_closing_metadata_routes_never_passes_none_as_native_world(self):
        groups = ProcessGroups(self.topology, 0, dict.fromkeys(group.name for group in self.topology.groups()), "gloo")
        groups.close()
        self.assertEqual(self.events, [])

    def test_registered_batch_is_explicit_and_its_contract_participates_in_agreement(self):
        info = get_communication_implementation("torch_nccl_coalesced")
        self.assertTrue(info.supports(backend="nccl", device="cuda", dtype="float32", reduction="sum", async_op=True))
        self.assertFalse(info.supports(backend="nccl", device="cuda", dtype="float32", reduction="sum", async_op=False))
        self.assertFalse(info.supports(backend="gloo", device="cpu", dtype="float32", reduction="sum", async_op=True))
        self.assertEqual(resolve_communication_implementation("collective_batch", "nccl", name=info.name).info, info)
        with self.assertRaisesRegex(ValueError, "No registered"):
            resolve_communication_implementation("collective_batch", "nccl")
        self.assertEqual(info.completion, "aggregate_work_and_failure")
        groups = self.groups()
        communicator = Communicator(groups)
        self.assertIn(info.signature, communicator.selection_signature[-1])
        peer = ProcessGroups(self.topology, 1, groups.handles, "gloo")
        self.assertEqual(communicator.selection_signature, Communicator(peer).selection_signature)
        self.assertEqual(communicator.selection_digest, Communicator(peer).selection_digest)
        self.assertEqual(len(communicator.selection_digest), 32)
        bound = bind_communication(SimpleNamespace(ranks=(0, 1), backend="nccl"),
                                   group_spec=groups.specs["world"], dist_module=self.dist, global_rank=0)
        self.assertNotIn("collective_batch", bound.implementations)
        self.assertTrue(bound.coalescing_compatible)

    def test_agreement_tracks_backend_defaults_without_guessing_implementation_names(self):
        groups = self.groups()
        original = Communicator(groups)
        custom = get_communication_implementation("test.runtime.selected_all_reduce")
        with patch.dict(catalog._defaults, {("all_reduce", "gloo"): custom.name}):
            selected = Communicator(groups)
            self.assertNotEqual(selected.selection_signature, original.selection_signature)
            self.assertNotEqual(selected.selection_digest, original.selection_digest)
            self.assertIn(custom.signature, selected.selection_signature[-1])
            selected.all_reduce(self.context(), _Tensor(), group="left")
            self.assertEqual(self.events[0][0], "selected")
        with patch.dict(catalog._defaults, {("all_reduce", "nccl"): custom.name}), \
             patch("tierweave.runtime.distributed.probe_coalescing_capability", side_effect=AssertionError):
            self.assertFalse(Communicator(groups).coalescing_capability("cuda:0").supported)

    def test_unbound_backend_metadata_does_not_change_native_agreement(self):
        groups = self.groups()
        original = Communicator(groups)
        info = get_communication_implementation("torch_all_reduce")
        backend = CommunicationBackend("metadata_only", "torch.distributed", ("cpu",))
        custom = replace(info, name="test.runtime.metadata_only",
                         conditions=(replace(info.conditions[0], backend=backend.name, devices=backend.devices),))
        with patch.dict(catalog._backends), patch.dict(catalog._implementations), patch.dict(catalog._defaults):
            register_communication_backend(backend)
            register_communication_implementation(custom, _custom_all_reduce, default=True)
            self.assertEqual(Communicator(groups).selection_digest, original.selection_digest)

    def test_declaring_compatibility_does_not_authorize_bypassing_a_custom_primitive(self):
        custom = replace(get_communication_implementation("torch_all_reduce"), name="test.runtime.compatible")
        self.assertTrue(custom.coalescing_compatible)
        with patch.dict(catalog._implementations):
            register_communication_implementation(custom, _custom_all_reduce)
            choices = {"all_reduce": custom.name}
            bound = bind_communication(SimpleNamespace(ranks=(0, 1), backend="nccl"), dist_module=self.dist,
                                       implementations=choices)
            self.assertFalse(bound.coalescing_compatible)
            selected = Communicator(self.groups(), implementations={"left": choices})
            native = Communicator(self.groups(), implementations={"left": {"all_reduce": "torch_all_reduce"}},
                                  cpu_implementations={"world": choices})
            with patch("tierweave.runtime.distributed.probe_coalescing_capability") as probe:
                self.assertFalse(selected.coalescing_capability("cuda:0").supported)
                probe.assert_not_called()
                self.assertIs(native.coalescing_capability("cuda:0"), probe.return_value)
            with self.assertRaisesRegex(ValueError, "bypass"):
                selected.collective_batch(self.context(), (), calls=())

    def test_unknown_group_and_explicit_world_mismatch_fail_before_group_creation(self):
        for selection in ({"unknown": "gloo"}, {"world": "nccl"}):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                ProcessGroups.create(self.topology, backend="gloo", warmup=False, group_backends=selection)
        self.assertEqual(self.events, [])

    def test_unsupported_or_unavailable_later_backend_prevents_every_creation(self):
        for backend in ("not_a_transport", "nccl"):
            with self.subTest(backend=backend), patch.object(self.dist, "is_nccl_available", return_value=False, create=True):
                with self.assertRaises((ValueError, RuntimeError)):
                    ProcessGroups.create(self.topology, backend="gloo", warmup=False,
                                         group_backends={"right": backend})
        self.assertEqual(self.events, [])

    def test_later_group_creation_failure_cleans_owned_handles_and_preserves_error(self):
        failure = RuntimeError("later create failed")
        calls = 0

        def create(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise failure
            return self._create(**kwargs)

        with patch.object(self.dist, "new_group", side_effect=create):
            with self.assertRaises(RuntimeError) as raised:
                ProcessGroups.create(self.topology, backend="gloo", warmup=False)
        self.assertIs(raised.exception, failure)
        created = [event[1] for event in self.events if event[0] == "create"]
        destroyed = [event[1] for event in self.events if event[0] == "destroy"]
        self.assertEqual(destroyed, list(reversed(created)))
        self.assertTrue(all(handle is not self.world for handle in destroyed))

    def test_warmup_failure_cleans_all_created_subgroups_even_if_one_destroy_fails(self):
        failure = RuntimeError("warmup failed")

        def destroy(handle):
            self.events.append(("destroy", handle))
            raise RuntimeError("destroy failed")

        with patch.object(self.dist, "barrier", side_effect=failure), \
             patch.object(self.dist, "destroy_process_group", side_effect=destroy):
            with self.assertRaises(RuntimeError) as raised:
                ProcessGroups.create(self.topology, backend="gloo", warmup=True)
        self.assertIs(raised.exception, failure)
        created = [event[1] for event in self.events if event[0] == "create"]
        destroyed = [event[1] for event in self.events if event[0] == "destroy"]
        self.assertEqual(destroyed, list(reversed(created)))
        self.assertTrue(all(handle is not self.world for handle in destroyed))

    def test_selected_implementation_reuses_binding_and_preserves_work_completion(self):
        groups = self.groups()
        selection = {"left": {"all_reduce": "test.runtime.selected_all_reduce"}}
        communicator = Communicator(groups, implementations=selection)
        selection["left"]["all_reduce"] = "torch_all_reduce"
        context = self.context()
        tensor = _Tensor()
        self.assertIs(communicator.all_reduce(context, tensor, group="left"), tensor)
        self.assertEqual([item[0] for item in self.events], ["selected", "all_reduce"])
        with patch("tierweave.runtime.distributed.bind_communication", side_effect=AssertionError("Warm selection rediscovered")):
            communicator.all_reduce(context, tensor, group="left", operation="max")
        self.assertEqual([item[0] for item in self.events], ["selected", "all_reduce", "wait", "selected", "all_reduce"])
        context.join_works()
        self.assertEqual(self.events[-1], ("wait", "all_reduce"))
        self.assertIn(tensor, context.retained)
        report = communicator.describe_communication()
        self.assertEqual(report["bound_routes"][0]["backend"], "gloo")
        self.assertEqual(report["bound_routes"][0]["implementations"]["all_reduce"]["name"], "test.runtime.selected_all_reduce")
        with self.assertRaises(AttributeError):
            communicator.implementations = {}

    def test_device_and_cpu_group_selections_do_not_alias(self):
        groups = self.groups()
        groups.cpu_specs = {"world": groups.specs["world"]}
        groups.cpu_handles = {"world": SimpleNamespace(ranks=(0, 1), backend="gloo")}
        groups._cpu_configured = True
        communicator = Communicator(groups, cpu_implementations={"world": {"all_reduce": "test.runtime.selected_all_reduce"}})
        communicator.all_reduce(self.context(), _Tensor())
        communicator.cpu_all_reduce(self.context(Lane.CPU_COMM), _Tensor())
        self.assertEqual(sum(event[0] == "selected" for event in self.events), 1)
        self.assertEqual(len(communicator.describe_communication()["bound_routes"]), 2)

    def test_explicit_topology_controls_applicability_without_inference(self):
        choices = {"left": {"all_reduce": "test.runtime.local_all_reduce"}}
        with self.assertRaises(ValueError):
            Communicator(self.groups(), implementations=choices).all_reduce(self.context(), _Tensor(), group="left")
        self.assertEqual(self.events, [])
        communicator = Communicator(self.groups(), implementations=choices, topologies={"left": "same_node"})
        communicator.all_reduce(self.context(), _Tensor(), group="left")
        self.assertEqual(self.events[0][0], "selected")
        self.assertEqual(communicator.describe_communication()["bound_routes"][0]["topology"], "same_node")

    def test_unknown_cpu_selection_and_topology_names_are_rejected(self):
        for kwargs in ({"cpu_implementations": {"typo": {"all_reduce": "torch_all_reduce"}}},
                       {"topologies": {"typo": "same_node"}}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "unknown"):
                Communicator(self.groups(), **kwargs)

    def test_setup_prepares_without_payload_and_warm_admission_does_not_rediscover(self):
        groups = self.groups()
        communicator = Communicator(groups)
        signature = communicator.prepare_communication()
        self.assertEqual(len(signature), len(groups.specs))
        self.assertEqual(self.events, [])
        with patch("tierweave.runtime.distributed.bind_communication", side_effect=AssertionError("Warm setup rebound")), \
             patch("tierweave.runtime.distributed.default_implementations", side_effect=AssertionError), \
             patch.object(self.dist, "get_backend", side_effect=AssertionError("Warm setup probed")):
            self.assertIs(communicator.prepare_communication(), signature)
            communicator.all_reduce(self.context(), _Tensor(), group="left")
        groups.cpu_specs = {"world": groups.specs["world"]}
        groups.cpu_handles = {"world": SimpleNamespace(ranks=(0, 1), backend="gloo")}
        updated = communicator.prepare_communication()
        self.assertEqual(len(updated), len(signature) + 1)
        self.assertIsNot(updated, signature)
        old = communicator._bindings[True, "world"][2]
        groups.cpu_handles["world"] = SimpleNamespace(ranks=(0, 1), backend="gloo")
        communicator.prepare_communication()
        self.assertIsNot(communicator._bindings[True, "world"][2], old)

    def test_unsupported_selection_is_rejected_at_admission_before_payload(self):
        for name in ("test.runtime.local_all_reduce", "test.runtime.synchronous_all_reduce"):
            with self.subTest(name=name):
                communicator = Communicator(self.groups(), implementations={"left": {"all_reduce": name}})
                with self.assertRaises(ValueError):
                    communicator.prepare_communication()
        self.assertEqual(self.events, [])

    def test_custom_collectives_cannot_be_silently_replaced_by_native_coalescing(self):
        communicator = Communicator(self.groups(), implementations={"left": {"all_reduce": "test.runtime.selected_all_reduce"}})
        with patch("tierweave.runtime.distributed.probe_coalescing_capability", side_effect=AssertionError("No native probe")):
            capability = communicator.coalescing_capability("cuda:0")
        self.assertFalse(capability.supported)
        with self.assertRaisesRegex(ValueError, "bypass"):
            communicator.collective_batch(self.context(), (), calls=())
        self.assertEqual(self.events, [])

    def test_route_replacement_rebinds_without_retaining_the_old_group(self):
        groups, tensor = self.groups(), _Tensor()
        communicator = Communicator(groups)
        communicator.all_reduce(self.context(), tensor, group="left")
        first = communicator._bindings[False, "left"][2]
        groups.handles["left"] = SimpleNamespace(ranks=(0, 1), backend="gloo")
        communicator.all_reduce(self.context(), tensor, group="left")
        self.assertIsNot(communicator._bindings[False, "left"][2], first)
        self.assertEqual(len(communicator._bindings), 1)

    def test_batched_p2p_preserves_independently_typed_messages(self):
        communicator = Communicator(self.groups())
        transfers = (P2PTransfer("send", _Tensor("float32"), 1), P2PTransfer("recv", _Tensor("int64"), 1))
        context = self.context()
        result = communicator.batch_p2p(context, transfers, group="left")
        self.assertEqual(result, tuple(item.tensor for item in transfers))
        context.join_works()
        self.assertEqual(sum(event[0] == "p2p" for event in self.events), 2)
        self.assertEqual(sum(event[0] == "wait" for event in self.events), 2)

    def test_p2p_requires_completion_for_the_batch_but_accepts_aggregate_work(self):
        communicator = Communicator(self.groups())
        transfers = (P2PTransfer("send", _Tensor(), 1), P2PTransfer("recv", _Tensor(), 1))
        context = self.context()
        self.dist.batch_isend_irecv = lambda operations: [self._submit("aggregate")]
        communicator.batch_p2p(context, transfers, group="left")
        context.join_works()
        self.assertEqual(self.events.count(("wait", "aggregate")), 1)

        self.dist.batch_isend_irecv = lambda operations: []
        with self.assertRaisesRegex(RuntimeError, "no completion"):
            communicator.batch_p2p(context, transfers, group="left")
        context.track_work(self._submit("cleanup"))
        with self.assertRaisesRegex(RuntimeError, "no completion"):
            context.join_works()
        self.assertEqual(self.events.count(("wait", "cleanup")), 1)
        self.assertIn(transfers[1].tensor, context.retained)

    def test_p2p_distinguishes_validation_from_a_partial_post(self):
        communicator = Communicator(self.groups())
        context = self.context()
        failure = RuntimeError("second post failed")

        def partial_post(operations):
            self._submit("first", operation=operations[0])
            raise failure

        self.dist.batch_isend_irecv = partial_post
        with self.assertRaises(ValueError):
            communicator.batch_p2p(context, (P2PTransfer("send", _Tensor("int16"), 1),), group="left")
        context.join_works()
        self.assertEqual(self.events, [])

        transfers = (P2PTransfer("send", _Tensor(), 1), P2PTransfer("recv", _Tensor(), 1))
        with self.assertRaises(RuntimeError) as launch:
            communicator.batch_p2p(context, transfers, group="left")
        self.assertIs(launch.exception, failure)
        self.assertEqual(self.events[0][0], "first")
        with self.assertRaises(RuntimeError) as drain:
            context.join_works()
        self.assertIs(drain.exception, failure)


if __name__ == "__main__":
    unittest.main()
