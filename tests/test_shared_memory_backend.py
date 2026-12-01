"""Shared-domain backend admission definitions; no tensor-runtime emulation."""
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.core import GroupSpec, MemoryDomain, ParameterLayoutSpec, ResourceTopology, TopologyLink
from tierweave.planning import plan_bucket_layout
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

    def __init__(self, device="cpu", rank=0, max_pinned_bytes=1024):
        self.weights = SimpleNamespace(device=SimpleNamespace(type=device), rank=rank)


class AllocationReached(RuntimeError):
    pass


def setup_metadata(backend="fabric", *, hosts=None):
    domain = MemoryDomain("shared", (0, 1), backend=backend)
    topology = ResourceTopology({0: 0, 1: 1} if hosts is None else hosts, (domain,),
                                (TopologyLink("cpu", 0, 1, 100e9), TopologyLink("cpu", 1, 0, 100e9)))
    group = GroupSpec("replicas", "dense_dp", (0, 1))
    parameter = ParameterLayoutSpec("weight", (2, 2), 0, group.name,
                                    dtype="float32", residency="streamed", gradient_residency="cpu", owner_rank=0)
    plan = plan_bucket_layout((parameter,), (group,), rank_stages={0: 0, 1: 0},
                              topology=topology, bucket_target_bytes=16)
    events = []

    def exchange(value):
        events.append(("exchange", value))
        return [value, value]

    handle = object()
    groups = SimpleNamespace(rank=0, mesh=SimpleNamespace(rank_hosts=topology.rank_hosts),
                             configure_cpu=Mock(), exchange_cpu_metadata=Mock(side_effect=exchange),
                             cpu_local=Mock(return_value=(plan.hierarchy(plan.buckets[0].id).local_group(0), handle)))
    communicator = SimpleNamespace(groups=groups)
    torch = ModuleType("torch")
    torch.Tensor = InitialMetadata
    torch.no_grad = Mock(side_effect=nullcontext)
    spec = ParameterSpec("weight", dtype="float32", gradient_residency="cpu", residency=Residency.STREAMED)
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
            create.assert_called_once_with(4, "float32", rank=1, owner=1, group=group)
            with self.assertRaisesRegex(ValueError, "memory domain"):
                backend.create(4, "float32", domain=domain, rank=4, owner=1, group=group)
            self.assertEqual(create.call_count, 1)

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
            with self.assertRaises(AllocationReached):
                SetupOnlyStore.from_plan(plan, specs, values, device="cpu", communicator=communicator,
                                         shared_memory_backends={"fabric": provider})
        self.assertEqual(events, [("validate", "shared"), ("exchange", None), ("create", "shared")])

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


if __name__ == "__main__":
    unittest.main()
