"""Shared-domain backend admission definitions; no tensor-runtime emulation."""
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import GroupSpec, MemoryDomain, ResourceTopology, TopologyLink
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning.buckets import plan_bucket_layout
from tierweave.runtime import PosixSharedMemoryBackend, Residency
from tierweave.runtime.host_memory import HostArena
from tierweave.training import ParameterSpec, ParameterStore


class InitialMetadata:
    shape = (2, 2)
    ndim = 2
    device = SimpleNamespace(type="cpu")

    def is_floating_point(self):
        return True


class SetupOnlyStore(ParameterStore):
    """Stop at the first provider allocation; never construct a real store."""

    last = None

    def __init__(self, device="cpu", rank=0, max_pinned_bytes=1024, *, optimizer_compile_options=None):
        type(self).last = self
        self.weights = SimpleNamespace(device=SimpleNamespace(type=device), rank=rank)
        self._host_arenas, self._gradient_arenas, self.arenas = {}, {}, {}
        self.closed = False

    def close(self):
        self.arenas.clear()
        self._gradient_arenas.clear()
        for arena in self._host_arenas.values():
            arena.close()
        self._host_arenas.clear()
        self.closed = True


class AllocationReached(RuntimeError):
    pass


def setup_metadata(backend="fabric", *, hosts=None, target=None, locality=None, gradient="cpu", accumulation_groups=()):
    domain = MemoryDomain("shared", (0, 1), backend=backend)
    topology = ResourceTopology({0: 0, 1: 1} if hosts is None else hosts, (domain,),
                                (TopologyLink("cpu", 0, 1, 100e9), TopologyLink("cpu", 1, 0, 100e9)),
                                accumulation_groups=accumulation_groups,
                                cpu_localities={} if locality is None else {0: locality})
    group = GroupSpec("replicas", "dense_dp", (0, 1))
    parameter = ParameterLayoutSpec("weight", (2, 2), 0, group.name,
                                    dtype="float32", residency="streamed", gradient_residency=gradient, owner_rank=0)
    plan = plan_bucket_layout((parameter,), (group,), rank_stages={0: 0, 1: 0},
                              topology=topology, bucket_target_bytes=16)
    if target is not None:
        plan = replace(plan, buffers=tuple(
            replace(buffer, cpu_locations=tuple(target for _ in buffer.ranks))
            if buffer.kind in {"backing", "gradient"} and buffer.location == "cpu" else buffer
            for buffer in plan.buffers
        ))
    events = []

    def exchange(value):
        events.append(("exchange", value))
        return [value, value]

    handle = object()
    local = None if gradient != "cpu" else plan.hierarchy(plan.buckets[0].id).local_group(0)
    groups = SimpleNamespace(rank=0, mesh=SimpleNamespace(rank_hosts=topology.rank_hosts),
                             configure_cpu=Mock(), exchange_cpu_metadata=Mock(side_effect=exchange),
                             cpu_local=Mock(return_value=(local, handle)))
    communicator = SimpleNamespace(groups=groups)
    torch = ModuleType("torch")
    torch.Tensor = InitialMetadata
    torch.no_grad = Mock(side_effect=nullcontext)
    spec = ParameterSpec("weight", dtype="float32", gradient_residency=gradient, residency=Residency.STREAMED)
    return plan, {"weight": spec}, {"weight": InitialMetadata()}, communicator, torch, events, handle


class SharedMemoryBackendTests(unittest.TestCase):
    def test_posix_domains_require_actual_single_host_membership(self):
        backend = PosixSharedMemoryBackend()
        domain = MemoryDomain("shared", (0, 1))
        backend.validate(domain, {0: 7, 1: 7})
        backend.validate(MemoryDomain("singleton", (3,)), {})
        with self.assertRaisesRegex(ValueError, "physical-host metadata"):
            backend.validate(domain, {0: 7})
        with self.assertRaisesRegex(ValueError, "cannot span physical hosts"):
            backend.validate(domain, {0: 7, 1: 8})
        with patch("tierweave.runtime.host_memory.os.name", "nt"):
            with self.assertRaisesRegex(RuntimeError, "POSIX shared memory"):
                backend.validate(domain, {0: 7, 1: 7})

    def test_posix_creation_delegates_to_the_existing_arena_and_checks_membership(self):
        backend = PosixSharedMemoryBackend()
        domain = MemoryDomain("shared", (0, 1, 2))
        group = object()
        with patch.object(HostArena, "create", return_value=object()) as create:
            arena = backend.create(4, "float32", domain=domain, rank=1, owner=1, group=group)
            self.assertIs(arena, create.return_value)
            create.assert_called_once_with(4, "float32", rank=1, owner=1, group=group, allocation_rank=1)
            with self.assertRaisesRegex(ValueError, "memory domain"):
                backend.create(4, "float32", domain=domain, rank=4, owner=1, group=group)
            self.assertEqual(create.call_count, 1)

    def test_posix_admits_rank_first_touch_but_rejects_strict_locality(self):
        backend = PosixSharedMemoryBackend()
        domain = MemoryDomain("shared", (0, 1))
        backend.validate_allocation(domain, {0: 7, 1: 7}, ranks=(0, 1), allocation_rank=1, locality=None)
        with self.assertRaisesRegex(ValueError, "strict CPU locality"):
            backend.validate_allocation(domain, {0: 7, 1: 7}, ranks=(0, 1), allocation_rank=1, locality="numa/2")
        with self.assertRaisesRegex(ValueError, "participants"):
            backend.validate_allocation(domain, {0: 7, 1: 7}, ranks=(0,), allocation_rank=1, locality=None)
        with patch.object(HostArena, "create") as create:
            backend.create(4, "float32", domain=domain, rank=0, owner=0, group=object(), allocation_rank=1)
            self.assertEqual(create.call_args.kwargs["owner"], 0)
            self.assertEqual(create.call_args.kwargs["allocation_rank"], 1)

    def test_missing_or_rejected_backend_is_exchanged_before_allocation(self):
        for providers in (None, {"fabric": SimpleNamespace(validate=Mock(side_effect=ValueError("unsupported fabric")),
                                                          create=Mock())}):
            plan, specs, values, communicator, torch, _, _ = setup_metadata()
            with self.subTest(providers=providers), patch.dict("sys.modules", {"torch": torch}):
                with self.assertRaisesRegex(ValueError, "CPU storage setup rejected"):
                    SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                             shared_memory_backends=providers)
            self.assertIsNotNone(communicator.groups.exchange_cpu_metadata.call_args.args[0])
            torch.no_grad.assert_not_called()
            if providers is not None:
                providers["fabric"].create.assert_not_called()

    def test_cross_host_domain_requires_custom_provider_even_with_fast_links(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata(backend="posix")
        with patch.dict("sys.modules", {"torch": torch}), patch.object(HostArena, "create") as create:
            with self.assertRaisesRegex(ValueError, "cannot span physical hosts"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator)
        create.assert_not_called()
        torch.no_grad.assert_not_called()

    def test_custom_provider_is_admitted_before_receiving_domain_and_subgroup(self):
        plan, specs, values, communicator, torch, events, handle = setup_metadata()

        def validate(domain, rank_hosts):
            events.append(("validate", domain.id))
            self.assertEqual(dict(rank_hosts), {0: 0, 1: 1})

        def create(numel, dtype, *, domain, rank, owner, group):
            events.append(("create", domain.id))
            self.assertEqual((numel, dtype, rank, owner), (4, "float32", 0, 0))
            self.assertIs(group, handle)
            self.assertIs(domain, plan.topology.cpu_domain(0))
            raise AllocationReached("Metadata test stops before a tensor exists")

        provider = SimpleNamespace(validate=validate, create=create)
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "AllocationReached"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(events[:3], [("validate", "shared"), ("exchange", None), ("create", "shared")])
        self.assertIn("AllocationReached", events[3][1])
        self.assertTrue(SetupOnlyStore.last.closed)

    def test_physical_metadata_disagreement_and_remote_rejection_do_not_allocate(self):
        for remote_error in (False, True):
            plan, specs, values, communicator, torch, _, _ = setup_metadata()
            provider = SimpleNamespace(validate=Mock(), create=Mock())
            if remote_error:
                communicator.groups.exchange_cpu_metadata.side_effect = lambda value: [value, "remote backend rejected"]
            else:
                communicator.groups.mesh.rank_hosts = {0: 9, 1: 1}
            with self.subTest(remote_error=remote_error), patch.dict("sys.modules", {"torch": torch}):
                with self.assertRaisesRegex(ValueError, "CPU storage setup rejected"):
                    SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                             shared_memory_backends={"fabric": provider})
            provider.create.assert_not_called()
            torch.no_grad.assert_not_called()

    def test_legacy_provider_rejects_nondefault_target_before_allocation(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata(target=1)
        provider = SimpleNamespace(validate=Mock(), create=Mock())
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "validate_allocation"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        provider.create.assert_not_called()
        torch.no_grad.assert_not_called()

    def test_placed_provider_receives_target_separate_from_creation_owner(self):
        plan, specs, values, communicator, torch, _, handle = setup_metadata(target=1)
        validate = Mock()
        create = Mock(side_effect=AllocationReached())
        provider = SimpleNamespace(validate=Mock(), validate_allocation=validate, create=create)
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "AllocationReached"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(validate.call_args.kwargs, {"ranks": (0, 1), "allocation_rank": 1, "locality": None})
        self.assertEqual(create.call_args.kwargs["allocation_rank"], 1)
        self.assertEqual(create.call_args.kwargs["owner"], 0)
        self.assertIs(create.call_args.kwargs["group"], handle)

    def test_private_placement_uses_singleton_provider_and_world_admission(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata(locality="numa/2", gradient="device")
        provider = SimpleNamespace(validate=Mock(), validate_allocation=Mock(),
                                   create=Mock(side_effect=AllocationReached()))
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "AllocationReached"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        communicator.groups.configure_cpu.assert_called_once_with(plan.cpu_communication_plan())
        self.assertEqual(communicator.groups.exchange_cpu_metadata.call_args_list[0].args, (None,))
        self.assertEqual(communicator.groups.exchange_cpu_metadata.call_count, 2)
        self.assertEqual(provider.validate_allocation.call_args.kwargs,
                         {"ranks": (0,), "allocation_rank": 0, "locality": "numa/2"})
        self.assertIsNone(provider.create.call_args.kwargs["group"])
        self.assertEqual(provider.create.call_args.kwargs["locality"], "numa/2")

    def test_private_placement_failure_is_collective_before_any_allocation(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata(locality="numa/2", gradient="device")
        provider = SimpleNamespace(validate=Mock(), validate_allocation=Mock(side_effect=ValueError("locality unavailable")),
                                   create=Mock())
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "locality unavailable"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        communicator.groups.exchange_cpu_metadata.assert_called_once()
        provider.create.assert_not_called()
        torch.no_grad.assert_not_called()

    def test_backend_admits_only_the_selected_accumulation_intersection(self):
        plan, specs, values, communicator, torch, _, handle = setup_metadata(accumulation_groups=((0,), (1,)))
        provider = SimpleNamespace(validate=Mock(), validate_allocation=Mock(),
                                   create=Mock(side_effect=AllocationReached()))
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "AllocationReached"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        domain = plan.topology.cpu_domain(0)
        self.assertEqual(domain.ranks, (0, 1))
        self.assertEqual(provider.validate_allocation.call_args.kwargs["ranks"], (0,))
        self.assertIs(provider.create.call_args.kwargs["domain"], domain)
        self.assertIs(provider.create.call_args.kwargs["group"], handle)

    def test_remote_allocation_failure_closes_local_arena_before_next_buffer(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata()
        arena = SimpleNamespace(tensor=object(), close=Mock())
        provider = SimpleNamespace(validate=Mock(), create=Mock(return_value=arena))
        communicator.groups.exchange_cpu_metadata.side_effect = ([None, None], [None, "remote allocation failed"])
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "remote allocation failed"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(provider.create.call_count, 1)
        arena.close.assert_called_once()
        self.assertTrue(SetupOnlyStore.last.closed)
        self.assertEqual(SetupOnlyStore.last.arenas, {})

    def test_later_local_allocation_failure_releases_preceding_arena(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata()
        arena = SimpleNamespace(tensor=object(), close=Mock())
        provider = SimpleNamespace(validate=Mock(), create=Mock(side_effect=(arena, AllocationReached("second arena"))))
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "second arena"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(provider.create.call_count, 2)
        self.assertEqual(communicator.groups.exchange_cpu_metadata.call_count, 3)
        arena.close.assert_called_once()

    def test_initial_copy_failure_is_exchanged_and_closes_all_mappings(self):
        plan, specs, values, communicator, torch, _, _ = setup_metadata()
        descriptor = SimpleNamespace(zero_=Mock(), copy_=Mock(side_effect=ValueError("initial copy failed")))
        descriptor.narrow = Mock(return_value=descriptor)
        descriptor.view = Mock(return_value=descriptor)
        arenas = [SimpleNamespace(tensor=descriptor, close=Mock()) for _ in range(2)]
        provider = SimpleNamespace(validate=Mock(), create=Mock(side_effect=arenas))
        torch.float32 = "float32"
        torch.empty = Mock(return_value=descriptor)
        with patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(ValueError, "initialization rejected.*initial copy failed"):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(communicator.groups.exchange_cpu_metadata.call_count, len(plan.buffers) + 2)
        for arena in arenas:
            arena.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
