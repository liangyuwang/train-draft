"""Exercise per-route admission and asynchronous lifetime without CUDA hardware."""
from dataclasses import replace
import math
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave.communication import catalog
from tierweave.communication.registry import get_communication_implementation, register_communication_implementation
from tierweave.core.communication import CommunicationCall, GroupRegistry, GroupSpec, ParallelTopology
from tierweave.core.graph import Lane, TaskContext
from tierweave.runtime.distributed import Communicator, ProcessGroups


_AG = "all_gather_into_tensor"
_RS = "reduce_scatter"
_NATIVE = {_AG: "torch_all_gather_into_tensor", _RS: "torch_reduce_scatter"}
_REFERENCES = {_AG: "torch_all_gather_concat", _RS: "torch_all_reduce_slice"}
_GATHER = CommunicationCall(0, "shards", _AG, (2, 3), "float32", output_shape=(4, 3), rank_order=(0, 2))
_SCATTER = CommunicationCall(1, "shards", _RS, (4, 3), "float32", output_shape=(2, 3),
                            rank_order=(0, 2), reduction="sum")


class _Tensor:
    def __init__(self, address, shape, *, device="cuda", dtype="float32", contiguous=True):
        self.device = SimpleNamespace(type=device, index=0 if device == "cuda" else None)
        self.dtype, self.address, self.contiguous = "torch." + dtype, address, contiguous
        self.shape, self.ndim = shape, len(shape)
        self.nbytes = self.numel() * 4

    def is_contiguous(self):
        return self.contiguous

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return self.address


def _context(lane=Lane.COMM, queue=None):
    return TaskContext("transfer", {}, None, lane=lane, communication_order=0, communication_queue=queue)


class ShardCollectiveRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch, self.dist = ModuleType("torch"), ModuleType("torch.distributed")
        torch.distributed = self.dist
        torch.float32, torch.float64 = SimpleNamespace(itemsize=4), SimpleNamespace(itemsize=8)
        self.dist.ReduceOp = SimpleNamespace(SUM="sum")
        self.dist.get_rank = lambda group: group.ranks.index(2)
        self.dist.get_backend = lambda group: group.backend
        self.dist.get_process_group_ranks = lambda group: group.ranks
        self.dist.all_gather_into_tensor = Mock()
        self.dist.reduce_scatter_tensor = Mock()
        self.dist.all_reduce = Mock()
        change = patch.dict("sys.modules", {"torch": torch, "torch.distributed": self.dist})
        change.start()
        self.addCleanup(change.stop)
        self.shard = _Tensor(100, (2, 3))
        self.full = _Tensor(124, (4, 3))

    def groups(self, backend):
        layout = ParallelTopology(GroupRegistry(3, (
            GroupSpec("shards", "replica", (0, 2)), GroupSpec("other", "replica", (1, 2)))))
        handles = {g.name: SimpleNamespace(backend=backend, ranks=g.ranks) for g in layout.groups()}
        return ProcessGroups(layout, 2, handles, backend)

    def test_column_sum_route_is_checked_before_submission(self):
        groups = self.groups("gloo")
        communicator = Communicator(groups)
        column = groups.specs["shards"]
        cpu = _Tensor(100, (2,), device="cpu").device
        for _ in range(2):
            communicator.validate_all_reduce(column, execution_device=cpu, dtype="float32", reduction="sum")
        for group, device in ((replace(column, ranks=(1, 2)), cpu), (column, self.shard.device)):
            with self.assertRaises(ValueError):
                communicator.validate_all_reduce(group, execution_device=device, dtype="float32", reduction="sum")
        self.dist.all_reduce.assert_not_called()

    def test_only_selected_operations_extend_the_original_routes(self):
        groups = self.groups("gloo")
        plain = Communicator(groups)
        original = plain.prepare_communication()
        selected = Communicator(groups, implementations={"shards": _REFERENCES, "other": {_AG: _REFERENCES[_AG]}})
        selected.prepare_communication()
        self.assertNotEqual(plain.selection_digest, selected.selection_digest)
        self.assertEqual(dict((key, sig) for _, key, sig in original)["world"],
                         dict((key, sig) for _, key, sig in selected.prepare_communication())["world"])
        bound = selected.describe_communication()["bound_routes"]
        self.assertEqual({route["group"]["name"]: _REFERENCES.keys() & route["implementations"].keys()
                          for route in bound}, {"world": set(), "other": {_AG}, "shards": {_AG, _RS}})
        with self.assertRaisesRegex(ValueError, "select"):
            plain.validate_shard_collectives([_GATHER])
        with self.assertRaisesRegex(ValueError, "select"):
            selected.validate_shard_collectives([replace(_SCATTER, group="other", rank_order=(1, 2))])
        with patch("tierweave.runtime.distributed.bind_communication", side_effect=AssertionError("rebound")):
            selected.validate_shard_collectives([_GATHER, replace(_SCATTER, temporary_bytes=48)])

    def test_gloo_clone_budget_and_route_validated_before_allocation_or_submission(self):
        communicator = Communicator(self.groups("gloo"), implementations={"shards": _REFERENCES})
        for invalid in (replace(_SCATTER, temporary_bytes=47), replace(_SCATTER, dtype="float64", temporary_bytes=48),
                        replace(_GATHER, rank_order=(2, 0)), replace(_GATHER, dtype="unsupported")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                communicator.validate_shard_collectives([invalid])
        full = _Tensor(100, (4, 3), device="cpu")
        full.clone = Mock(side_effect=AssertionError("unbudgeted allocation"))
        for amount in (-1, True, 0, 47):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                communicator.reduce_scatter(_context(), _Tensor(200, (2, 3), device="cpu"), full,
                                            group="shards", temporary_bytes=amount)
        full.clone.assert_not_called()
        self.dist.all_reduce.assert_not_called()

    def test_cpu_data_route_is_separate_from_device_route(self):
        groups = self.groups("nccl")
        groups.cpu_specs = {"shards": groups.specs["shards"]}
        groups.cpu_handles = {"shards": SimpleNamespace(backend="gloo", ranks=(0, 2))}
        groups._cpu_configured = True
        communicator = Communicator(groups, implementations={"shards": _NATIVE},
                                    cpu_implementations={"shards": _REFERENCES})
        communicator.validate_shard_collectives([_SCATTER])
        with self.assertRaisesRegex(ValueError, "48 temporary bytes"):
            communicator.validate_shard_collectives([replace(_SCATTER, domain="cpu")])
        full, shard = _Tensor(100, (4, 3), device="cpu"), _Tensor(200, (2, 3), device="cpu")
        full.clone, shard.copy_ = Mock(), Mock()
        context = _context(Lane.CPU_COMM)
        context.backend = SimpleNamespace(device=self.full.device)
        context.resources = {"communication_temporary_bytes": 48}
        communicator.reduce_scatter(context, shard, full, group="shards", temporary_bytes=48)
        reduced = full.clone.return_value
        self.dist.all_reduce.assert_called_once_with(reduced, op="sum", group=groups.cpu_handles["shards"])
        reduced.narrow.assert_called_once_with(0, 2, 2)
        shard.copy_.assert_called_once_with(reduced.narrow.return_value)
        self.assertEqual(context.works, [])
        self.assertEqual(context.retained, [shard, full])

    def test_declared_scratch_does_not_replace_the_task_reservation(self):
        comm = Communicator(self.groups("gloo"), implementations={"shards": _REFERENCES})
        rs = replace(_SCATTER, order=0, temporary_bytes=48)
        full, shard = _Tensor(100, (4, 3), device="cpu"), _Tensor(200, (2, 3), device="cpu")
        full.clone = Mock()
        for amount in (0, 47):
            context = _context()
            context.resources = {"communication_temporary_bytes": amount} if amount else {}
            with self.assertRaisesRegex(ValueError, "reserve"):
                comm.shard_collective(context, rs, shard, full)
        full.clone.assert_not_called()
        self.dist.all_reduce.assert_not_called()

    def test_device_lane_requires_the_executor_and_transport_device(self):
        groups = self.groups("nccl")
        native = Communicator(groups, implementations={"shards": _NATIVE})
        host = Communicator(self.groups("gloo"), implementations={"shards": _REFERENCES})
        full, shard = _Tensor(100, (4, 3), device="cpu"), _Tensor(200, (2, 3), device="cpu")
        other = SimpleNamespace(type="cuda", index=1)
        for comm, output, source, device in ((host, full, shard, self.full.device),
                                              (native, self.full, self.shard, full.device),
                                              (native, self.full, self.shard, other)):
            context = _context()
            context.backend = SimpleNamespace(device=device)
            with self.assertRaisesRegex(ValueError, "execution device"):
                comm.shard_collective(context, _GATHER, output, source)
        with self.assertRaisesRegex(ValueError, "execution device"):
            host.validate_shard_collectives([_GATHER], execution_device=self.full.device)
        groups.handles["shards"].bound_device_id = other
        with self.assertRaisesRegex(ValueError, "bound device"):
            native.validate_shard_collectives([_GATHER], execution_device=self.full.device)
        with self.assertRaisesRegex(ValueError, "bound device"):
            native.shard_collective(_context(), _GATHER, self.full, self.shard)
        self.dist.all_gather_into_tensor.assert_not_called()

    def test_no_synchronous_substitute_on_native_routes_or_for_unapproved_names(self):
        for operation, name in _REFERENCES.items():
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "async"):
                Communicator(self.groups("nccl"), implementations={"shards": {operation: name}}).prepare_communication()
        custom = replace(get_communication_implementation(_REFERENCES[_RS]), name="test.sync.reduce_scatter")
        with patch.dict(catalog._implementations):
            register_communication_implementation(custom, Mock())
            communicator = Communicator(self.groups("gloo"), implementations={"shards": {_RS: custom.name}})
            with self.assertRaisesRegex(ValueError, "async"):
                communicator.prepare_communication()

    def test_native_retains_both_views_and_orders_work_without_a_host_join_at_post(self):
        groups = self.groups("nccl")
        communicator = Communicator(groups, implementations={"shards": _NATIVE})
        context, group = _context(queue="shards"), groups.handles["shards"]
        gather, scatter = self.dist.all_gather_into_tensor, self.dist.reduce_scatter_tensor
        self.assertIs(communicator.all_gather_into_tensor(context, self.full, self.shard, group="shards"), self.full)
        gather.assert_called_once_with(self.full, self.shard, group=group, async_op=True)
        gather.return_value.wait.assert_not_called()
        self.assertIs(communicator.reduce_scatter(context, self.shard, self.full, group="shards"), self.shard)
        gather.return_value.wait.assert_called_once_with()
        scatter.assert_called_once_with(self.shard, self.full, group=group, op="sum", async_op=True)
        scatter.return_value.wait.assert_not_called()
        self.assertEqual(context.retained, [self.full, self.shard, self.shard, self.full])
        context.join_works()
        context.join_works()
        gather.return_value.wait.assert_called_once_with()
        scatter.return_value.wait.assert_called_once_with()

    def test_action_matches_the_declared_shape_route_and_ordinal_before_post(self):
        communicator = Communicator(self.groups("nccl"), implementations={"shards": _NATIVE})
        for change in ({"shape": (3, 2), "output_shape": (6, 2)}, {"order": 1},
                       {"domain": "cpu"}, {"communication_queue": "shards"}, {"dtype": "float16"},
                       {"rank_order": (2, 0)}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "shards"):
                communicator.shard_collective(_context(), replace(_GATHER, **change), self.full, self.shard)
        self.dist.all_gather_into_tensor.assert_not_called()

    def test_bad_payload_rejected_locally_and_does_not_poison_completion(self):
        communicator = Communicator(self.groups("nccl"), implementations={"shards": _NATIVE})
        context = _context()
        for invalid in (_Tensor(80, (4, 3)), _Tensor(200, (2, 6)), _Tensor(200, (4, 3), contiguous=False),
                        _Tensor(200, (4, 3), dtype="float16"), _Tensor(200, (0, 3))):
            with self.subTest(output=invalid), self.assertRaises(ValueError):
                communicator.all_gather_into_tensor(context, invalid, self.shard, group="shards")
        with self.assertRaisesRegex(ValueError, "queue"):
            communicator.all_gather_into_tensor(_context(queue="other"), self.full, self.shard, group="shards")
        with self.assertRaisesRegex(ValueError, "sum"):
            communicator.reduce_scatter(context, self.shard, self.full, group="shards", operation="max")
        self.dist.all_gather_into_tensor.assert_not_called()
        self.dist.reduce_scatter_tensor.assert_not_called()
        context.join_works()

    def test_missing_failed_and_unconfirmed_async_posts_keep_the_completion_failure(self):
        communicator = Communicator(self.groups("nccl"), implementations={"shards": _NATIVE})
        for operation in (_AG, _RS):
            launch = getattr(communicator, operation)
            submit = self.dist.all_gather_into_tensor if operation == _AG else self.dist.reduce_scatter_tensor
            tensors = (self.full, self.shard) if operation == _AG else (self.shard, self.full)
            for cause in ("no completion", "post failed", "returned False"):
                context = _context()
                submit.side_effect = RuntimeError(cause) if cause == "post failed" else None
                submit.return_value = None if cause == "no completion" else Mock(wait=Mock(return_value=False))
                with self.subTest(operation=operation, cause=cause), self.assertRaisesRegex(RuntimeError, cause):
                    launch(context, *tensors, group="shards")
                    context.join_works()
                with self.assertRaisesRegex(RuntimeError, cause):
                    context.join_works()
                self.assertEqual(context.retained, list(tensors))
