"""End-to-end coverage of registered group comparisons and completed transport operations."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from datetime import timedelta
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tierweave import communication
from tierweave.benchmarking import (
    BenchmarkRegistry, GroupBenchmark, get_benchmark, list_benchmarks, register_benchmarks, run_benchmark, run_manifest,
)
from tierweave.communication import catalog
from tierweave.communication.backends.coalescing import coalescing_manager
from tierweave.communication.collectives.coalesced import CoalescedSubmission, _complete_submission


def _item(name):
    return get_benchmark(communication, "communication." + name)


class CommunicationDeclarationTests(unittest.TestCase):
    def test_discovery_uses_operation_recipes_and_live_implementations(self):
        original = communication.resolve_communication_implementation("all_reduce", "gloo")
        with patch.dict(catalog._implementations):
            info = replace(original.info, name="extra.all_reduce")
            before = _item("all_reduce")
            communication.register_communication_implementation(info, original.execute)
            registry = BenchmarkRegistry()
            items = register_benchmarks(registry, communication)
            self.assertNotIn(info.name, before.candidates)
            self.assertIn(info.name, _item("all_reduce").candidates)
            entries = [item.default_experiment() for item in items]
            document = {"schema_version": 1, "benchmarks": entries}
            self.assertEqual(len(registry.resolve(document)), len(items))
            for item in items:
                self.assertIsInstance(item, GroupBenchmark)
                registered = communication.list_communication_implementations(operation=item.declaration.name)
                self.assertEqual(item.candidates, tuple(record.name for record in registered))
                self.assertEqual(item.reference, "functional")
                with self.assertRaises(TypeError):
                    item.declaration.defaults["rows"] = 1

    def test_new_names_cannot_change_the_protocol_or_shadow_the_accuracy_reference(self):
        original = communication.resolve_communication_implementation("all_reduce", "gloo")
        with patch.dict(catalog._implementations):
            altered = replace(original.info, name="another.protocol", differentiable=True)
            communication.register_communication_implementation(altered, original.execute)
            item = _item("all_reduce")
            self.assertNotIn(altered.name, item.candidates)
            self.assertNotIn("backward", item.case(dtype="int32").timing_scope)
            for name in ("Vendor.Fast-Reduce", "functional", "functional.float32", "functional.float64"):
                communication.register_communication_implementation(replace(original.info, name=name), original.execute)
                self.assertEqual(communication.get_communication_implementation(name).name, name)
            self.assertEqual(_item("all_reduce").candidates, item.candidates)
            self.assertTrue(_item("p2p").candidates)
            register_benchmarks(BenchmarkRegistry(), communication)

    def test_invalid_settings_are_rejected_without_allocating_or_entering_a_group(self):
        for name, settings in (
            ("reduce", {"root": False}), ("broadcast", {"root": -1}), ("all_reduce", {"reduction": "average"}),
            ("all_to_all", {"split_mode": "invalid"}), ("barrier", {"async_op": 1}), ("p2p", {"rows": 0}),
            ("all_gather", {"columns": True}), ("differentiable_all_gather", {"dtype": "int32"}),
            ("collective_batch", {"batch_size": 1}), ("collective_batch", {"kind": "unknown"}),
            ("combine", {"top_k": -3}), ("dispatch", {"buffer": object(), "experts_per_rank": 0}),
            ("reduce_scatter", {"reference_dtype": "float16"}), ("all_reduce", {"seed": -1}),
            ("barrier", {"performance_baseline": "unknown"}), ("all_gather", {"buffer": object()}),
        ):
            with self.subTest(name=name, settings=settings), self.assertRaises((ValueError, TypeError)):
                _item(name).case(**settings)

    def test_manager_lookup_handles_missing_api_and_preserves_identity(self):
        dist = SimpleNamespace()
        self.assertIsNone(coalescing_manager(dist))
        dist.distributed_c10d = SimpleNamespace()
        self.assertIsNone(coalescing_manager(dist))
        manager = dist.distributed_c10d._coalescing_manager = Mock()
        self.assertIs(coalescing_manager(dist), manager)
        manager.assert_not_called()

    def test_native_manager_joins_all_aggregate_handles_after_an_unconfirmed_wait(self):
        class Manager:
            def wait(self):
                raise AssertionError("Native manager.wait() discards individual completion results")

        manager = Manager()
        manager.works = [Mock(), Mock()]
        manager.works[0].wait.return_value = False
        dist = SimpleNamespace(distributed_c10d=SimpleNamespace(
            _coalescing_manager=Mock(return_value=nullcontext(manager)), _CoalescingManager=Manager),
            broadcast=Mock())
        batch = communication.resolve_communication_implementation(
            "collective_batch", "nccl", name="torch_nccl_coalesced")
        device, handle = object(), object()
        tensors = tuple(SimpleNamespace(device=device) for _ in range(2))
        calls = tuple(SimpleNamespace(operation="broadcast", root=i) for i in range(2))
        submission = batch.execute(tensors, calls, handle=handle, dist=dist)
        coalescing_manager(dist).assert_called_once_with(group=handle, device=device, async_ops=True)
        with self.assertRaisesRegex(RuntimeError, "False"):
            _complete_submission(submission)
        for work in manager.works:
            work.wait.assert_called_once_with()

    def test_partial_batch_waits_before_propagating_and_keeps_the_launch_error(self):
        wait = Mock()
        failure = RuntimeError("launch")
        with self.assertRaisesRegex(RuntimeError, "launch") as caught:
            wait.wait.side_effect = RuntimeError("wait")
            _complete_submission(CoalescedSubmission(wait, failure))
        self.assertIs(caught.exception, failure)
        self.assertEqual(str(caught.exception.__cause__), "wait")
        wait.wait.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "no aggregate"):
            _complete_submission(CoalescedSubmission(None, None))


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from scripts.benchmark import main

    test = unittest.TestCase()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=60))
    try:
        state = torch.get_rng_state()
        # The CLI borrows an existing world and prints just one aggregate report.
        with redirect_stdout(io.StringIO()) as output, patch("scripts.benchmark.source_metadata", return_value={}):
            status = main(["run", "--builtin", "--distributed", "--warmup", "0", "--repeats", "1"])
        test.assertEqual(status, 0)
        test.assertTrue(dist.is_initialized())
        if rank == 0:
            reports = json.loads(output.getvalue())["reports"]
            test.assertEqual({r["conditions"]["operation"] for r in reports},
                             {b.declaration.name for b in list_benchmarks(communication)
                              if "gloo" in b.declaration.backends})
            for report in reports:
                test.assertEqual(report["conditions"]["ranks"], [0, 1, 2])
                test.assertEqual(report["results"][0]["seconds"], [])
                test.assertEqual(report["results"][1]["status"], "passed")
                test.assertTrue(any(r["status"] == "passed" for r in report["results"][2:]))
        else:
            test.assertEqual(output.getvalue(), "")

        registry = BenchmarkRegistry()
        register_benchmarks(registry, communication)
        manifest = {"schema_version": 1, "benchmarks": [_item("barrier").default_experiment()]}
        with test.assertRaisesRegex(ValueError, "disagree"):
            run_manifest(manifest, registry=registry, seeds=(0, 1) if rank else (0,))

        def compare(name, group=None, **options):
            item = _item(name)
            case = item.case(process_group=group, performance_baseline="functional", **options)
            report = run_benchmark(case, ["functional", *item.candidates], warmup=1, repeats=2, verify_timed=True)
            reference, baseline, *candidates = report.results
            test.assertEqual((reference.status, baseline.status), ("reference", "passed"), report)
            test.assertTrue(all(c.status in ("passed", "not_applicable") for c in candidates), report)
            return report

        with torch.inference_mode(), torch.autocast("cpu"):
            for name in ("all_to_all", "differentiable_all_to_all"):
                for split in ("variable", "skewed", "empty_source", "empty_destination"):
                    options = {"async_op": True} if name == "all_to_all" else {}
                    report = compare(name, split_mode=split, rows=1, columns=5, dtype="bfloat16", **options)
                    test.assertEqual(report.results[-1].status, "passed")
            for kind in ("reduce", "broadcast", "all_reduce_sum", "all_reduce_max"):
                report = compare("collective_batch", kind=kind, root=1 if kind in ("reduce", "broadcast") else 0)
                test.assertEqual(report.results[-1].status, "not_applicable")
            for name in ("dispatch", "combine", "differentiable_all_gather"):
                report = compare(name)
                test.assertEqual(report.results[-1].status, "not_applicable")
            for name in ("reduce_scatter", "all_gather_into_tensor"):
                report = compare(name, async_op=True)
                test.assertTrue(all(item.status == "not_applicable" for item in report.results[2:]))

        # Alternative providers inherit the operation protocol, including
        # aggregate completion, without inheriting another library's hooks.
        def submit(tensors, calls, *, handle, dist):
            test.assertTrue(all(call.operation == "all_reduce_sum" for call in calls))
            values = torch.stack(tensors)
            work = dist.all_reduce(values, group=handle, async_op=True)

            class Completion:
                def wait(self):
                    work.wait()
                    for tensor, value in zip(tensors, values, strict=True):
                        tensor.copy_(value)

            return CoalescedSubmission(Completion(), None)

        with patch.dict(catalog._implementations):
            batch = communication.get_communication_implementation("torch_nccl_coalesced")
            condition = communication.CommunicationConditions("gloo", ("cpu",), ("float32",), reductions=("sum",),
                                                               async_modes=(True,))
            info = replace(batch, name="test.batch", provider="test", conditions=(condition,), constraints=(),
                           dependencies=())
            communication.register_communication_implementation(info, submit)
            barrier = communication.resolve_communication_implementation("barrier", "gloo")
            condition = communication.CommunicationConditions("gloo", ("cpu",), ("bool",))
            info = replace(barrier.info, name="test.barrier", conditions=(condition,))
            communication.register_communication_implementation(info, barrier.execute)
            for operation, candidate in (("collective_batch", "test.batch"), ("barrier", "test.barrier")):
                results = {item.candidate: item.status for item in compare(operation).results}
                test.assertEqual(results[candidate], "passed")

        subgroup = dist.new_group(ranks=[0, 2], backend="gloo", timeout=timedelta(seconds=30))
        if rank in (0, 2):
            try:
                for name, options in (
                    ("p2p", dict(dtype="int64")), ("broadcast", dict(root=1, async_op=True)),
                    ("reduce", dict(root=1, reduction="max", async_op=True)),
                    ("all_reduce", dict(reduction="max", async_op=True)),
                    ("all_gather", dict(async_op=True)), ("all_to_all", dict(split_mode="variable", async_op=True)),
                    ("reduce_scatter", dict(reduction="max")), ("barrier", dict(async_op=True)),
                ):
                    report = compare(name, subgroup, **options)
                    test.assertEqual(report.conditions["ranks"], [0, 2])
                    measured = [r for r in report.results[2:] if r.status == "passed"]
                    test.assertTrue(measured)
                    if name == "reduce":
                        test.assertEqual(measured[0].metadata["checked_rank"], 2)
                        test.assertEqual(measured[0].checks[0].name, "output")
                dist.barrier(group=subgroup)
            finally:
                dist.destroy_process_group(subgroup)
        dist.barrier()
        test.assertTrue(torch.equal(state, torch.get_rng_state()))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class CommunicationComparisonTests(unittest.TestCase):
    def test_unsupported_bf16_excludes_trial_before_payload_preparation(self):
        import torch
        from tierweave.benchmarking import BenchmarkNotApplicable
        from tierweave.benchmarking import groups

        target = torch.device("cuda:2")
        with (patch.object(groups, "_Participants") as participants,
              patch.object(torch.cuda, "device", return_value=nullcontext()) as scope,
              patch.object(torch.cuda, "is_bf16_supported", return_value=False) as probe,
              patch("tierweave.communication.group_inputs._prepare", side_effect=AssertionError("payload access"))):
            participants.return_value.measurement_target.return_value = target
            case = _item("all_reduce").case(device="cuda:2", dtype="bfloat16")
            probe.assert_not_called()
            with self.assertRaisesRegex(BenchmarkNotApplicable, "does not support BF16"), case.prepare("functional"):
                self.fail()
            scope.assert_called_once_with(target)
            probe.assert_called_once_with()

    def test_fixed_payload_without_a_dtype_option_still_requires_matching_conditions(self):
        import torch
        import torch.distributed as dist
        from tierweave.communication.comparisons import Plan
        from tierweave.communication.group_inputs import _prepare

        original = communication.resolve_communication_implementation("all_reduce", "gloo")
        conditions = tuple(replace(item, dtypes=("int32",)) for item in original.info.conditions)
        info = replace(original.info, name="integer_only", conditions=conditions)
        plan = Plan(self.fail, self.fail, self.fail, bind_group=False, reduction="sum")
        with (patch.dict(catalog._implementations), patch.object(dist, "get_backend", return_value="gloo"),
              patch.object(dist, "get_process_group_ranks", return_value=[0, 1])):
            communication.register_communication_implementation(info, original.execute)
            result = _prepare("all_reduce", plan, {}, None, info.name, object(), torch.device("cpu"), 0, 2, None, 42)
        self.assertIn("does not admit", result)

    def test_root_placement_ring_and_rank_slices_against_complete_operands(self):
        import torch

        for dtype in ("float32", "bfloat16", "int32", "bool"):
            options = dict(rows=2, columns=3, dtype=dtype, size=3, seed=0)
            parts = _item("all_gather").reference_outputs(**options)["output"].chunk(3)
            for rank in range(3):
                with self.subTest(dtype=dtype, rank=rank):
                    options.update(rank=rank)
                    expected = torch.stack(parts).amax(0)
                    reduced = _item("reduce").reference_outputs(root=2, reduction="max", **options)
                    delivery = _item("broadcast").reference_outputs(root=2, **options)
                    ring = _item("p2p").reference_outputs(**options)
                    torch.testing.assert_close(reduced, {"output": expected} if rank == 2 else {})
                    torch.testing.assert_close(delivery["output"], parts[2])
                    torch.testing.assert_close(ring["output"], parts[rank - 1])
                    full = _item("all_reduce").reference_outputs(**dict(options, rows=6))
                    piece = _item("reduce_scatter").reference_outputs(**options)
                    torch.testing.assert_close(piece["output"], full["output"].chunk(3)[rank])
        with self.assertRaises(ValueError):
            _item("reduce").reference_outputs(size=3, root=3)

    def test_completed_group_operations_and_noncontiguous_subgroup(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "rendezvous").as_uri(),), nprocs=3)
