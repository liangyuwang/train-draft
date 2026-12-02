"""Observe shared-CPU communication protocols without a training layout or torch.

The payload is metadata only. Spies replace transport calls, so these tests
verify participant selection, fencing and publication timing, not tensor math
or distributed backend liveness.
"""
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tierweave.core.collectives import CpuCommunicationPlan, SharedCollectiveRoute
from tierweave.core.communication import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.core.graph import Lane, TaskContext
from tierweave.runtime.distributed import Communicator, ProcessGroups


class PayloadMetadata:
    def __init__(self, dtype, *, numel=6, device="cpu", contiguous=True):
        self.dtype = dtype
        self.device = SimpleNamespace(type=device)
        self._numel = numel
        self._contiguous = contiguous

    def numel(self):
        return self._numel

    def is_contiguous(self):
        return self._contiguous


class TransportWork:
    def __init__(self, trace, operation):
        self.trace = trace
        self.operation = operation

    def wait(self):
        self.trace.append(("completed", self.operation))


def route_plan():
    participants = GroupSpec("payload", "shared", (0, 1, 2, 3))
    local_groups = (GroupSpec("local/a", "sharing", (0, 1)),
                    GroupSpec("local/b", "sharing", (2, 3)))
    representatives = GroupSpec("representatives", "representatives", (1, 3))
    route = SharedCollectiveRoute(
        "payload/route", participants, 6, 3, "float32", "bfloat16",
        local_groups, (1, 3), representatives,
    )
    return CpuCommunicationPlan((participants, *local_groups, representatives), (route,))


class SharedCpuCommunicationTests(unittest.TestCase):
    def communicator(self, rank, *, configured=True):
        topology = ParallelTopology(GroupRegistry(4))
        groups = ProcessGroups(topology, rank, {"world": None}, "gloo")
        if configured:
            groups.configure_cpu(route_plan(), create=False)
        return Communicator(groups)

    def invoke(self, operation, rank, payload, *, lane=Lane.CPU_COMM,
               route_id="payload/route", configured=True):
        communicator = self.communicator(rank, configured=configured)
        context = TaskContext("shared-payload", {}, None, lane=lane, communication_order=0)
        trace = []

        def barrier(ctx, group):
            self.assertIs(ctx, context)
            trace.append(("barrier", group))

        def transport(name):
            def launch(ctx, tensor, *, group, owner):
                self.assertIs(ctx, context)
                self.assertIs(tensor, payload)
                trace.append((name, group, owner))
                ctx.track_work(TransportWork(trace, name))
                return tensor
            return launch

        with patch.object(communicator, "_host_barrier", side_effect=barrier), \
                patch.object(communicator, "reduce_to_owner", side_effect=transport("reduce")), \
                patch.object(communicator, "broadcast", side_effect=transport("broadcast")):
            if operation == "reduce":
                result = communicator.host_reduce(context, route_id, payload)
            else:
                result = communicator.host_broadcast(
                    context, route_id, payload, prepare=lambda: trace.append(("prepare", rank)),
                )
        self.assertIs(result, payload)
        self.assertIn(payload, context.retained)
        return trace

    def test_reduce_sends_each_shared_partial_once_and_fences_its_completion(self):
        traces = {}
        for rank in range(4):
            with self.subTest(rank=rank):
                trace = self.invoke("reduce", rank, PayloadMetadata("torch.float32"))
                local = "local/a" if rank < 2 else "local/b"
                expected = [("barrier", local)]
                if rank in (1, 3):
                    expected += [("reduce", "representatives", 3), ("completed", "reduce")]
                expected += [("barrier", local)]
                self.assertEqual(trace, expected)
                traces[rank] = trace
        self.assertEqual(sum(event[0] == "reduce" for trace in traces.values() for event in trace), 2)

    def test_broadcast_prepares_only_root_after_readers_and_before_transport(self):
        traces = {}
        for rank in range(4):
            with self.subTest(rank=rank):
                trace = self.invoke("broadcast", rank, PayloadMetadata("torch.bfloat16"))
                local = "local/a" if rank < 2 else "local/b"
                expected = [("barrier", local)]
                if rank == 3:
                    expected += [("prepare", 3)]
                if rank in (1, 3):
                    expected += [("broadcast", "representatives", 3), ("completed", "broadcast")]
                expected += [("barrier", local)]
                self.assertEqual(trace, expected)
                traces[rank] = trace
        events = [event for trace in traces.values() for event in trace]
        self.assertEqual(sum(event[0] == "prepare" for event in events), 1)
        self.assertEqual(sum(event[0] == "broadcast" for event in events), 2)

    def test_invalid_payload_or_route_is_rejected_before_communication_or_prepare(self):
        for operation, dtype in (("reduce", "float32"), ("broadcast", "bfloat16")):
            cases = (
                (PayloadMetadata("float16"), {}),
                (PayloadMetadata(dtype, numel=5), {}),
                (PayloadMetadata(dtype, device="cuda"), {}),
                (PayloadMetadata(dtype, contiguous=False), {}),
                (PayloadMetadata(dtype), {"lane": Lane.CPU}),
                (PayloadMetadata(dtype), {"lane": Lane.COMM}),
                (PayloadMetadata(dtype), {"route_id": "missing"}),
                (PayloadMetadata(dtype), {"configured": False}),
            )
            for payload, options in cases:
                with self.subTest(operation=operation, payload=vars(payload), options=options):
                    communicator = self.communicator(3, configured=options.get("configured", True))
                    context = TaskContext("invalid-payload", {}, None,
                                          lane=options.get("lane", Lane.CPU_COMM), communication_order=0)
                    with patch.object(communicator, "_host_barrier") as barrier, \
                            patch.object(communicator, "reduce_to_owner") as reduce, \
                            patch.object(communicator, "broadcast") as broadcast:
                        with self.assertRaises(ValueError):
                            if operation == "reduce":
                                communicator.host_reduce(context, options.get("route_id", "payload/route"), payload)
                            else:
                                communicator.host_broadcast(
                                    context, options.get("route_id", "payload/route"), payload,
                                    prepare=lambda: self.fail("Invalid payload reached publication preparation"),
                                )
                        barrier.assert_not_called()
                        reduce.assert_not_called()
                        broadcast.assert_not_called()
                        self.assertEqual(context.retained, [])

    def test_neutral_routes_execute_with_training_and_torch_imports_blocked(self):
        code = """
            import sys
            import unittest

            class BlockDependencies:
                def find_spec(self, fullname, path=None, target=None):
                    if (fullname == 'tierweave.training' or fullname.startswith('tierweave.training.')
                            or fullname == 'torch' or fullname.startswith('torch.')):
                        raise AssertionError('Unexpected dependency: ' + fullname)

            sys.meta_path.insert(0, BlockDependencies())
            sys.path.insert(0, 'tests')
            names = [
                'test_shared_communication_routes.SharedCpuCommunicationTests.' + name
                for name in (
                    'test_reduce_sends_each_shared_partial_once_and_fences_its_completion',
                    'test_broadcast_prepares_only_root_after_readers_and_before_transport',
                    'test_invalid_payload_or_route_is_rejected_before_communication_or_prepare',
                )
            ]
            result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(names))
            assert result.wasSuccessful()
            assert not any(name.startswith('tierweave.training') for name in sys.modules)
            assert 'torch' not in sys.modules
        """
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
