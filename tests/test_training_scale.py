"""Structural controls for the training-scale experiment, independent of timings."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from examples.benchmarking.experiments import training_scale
from tierweave.core import GroupSpec


def report(case, dp, *args):
    output = io.StringIO()
    with redirect_stdout(output):
        training_scale.main(["--case", case, "--dp", str(dp), *args])
    return json.loads(output.getvalue())


class TrainingScaleTests(unittest.TestCase):
    def test_dense_preview_counts_fields_once_per_owner(self):
        result = report("dense", 2, "--blocks", "3")
        self.assertEqual(result["joint_graphs"], "passed")
        self.assertEqual((result["tasks"], result["effective_edges"], result["manifest_calls"]), (124, 413, 16))
        self.assertEqual(result["p2p_peers"], 0)
        self.assertEqual(result["manifest_index"], {"call_list_visits": 16, "p2p_entries": 0})
        self.assertEqual(result["baseline_pair_scan"], {"group_pairs": 3, "call_list_visits": 48})
        self.assertGreater(result["plan_json_bytes"], 0)
        fields = result["fields_by_rank"]
        self.assertEqual(sorted(r["device_owner_master_bytes"] for r in fields), [1 << 30, 2 << 30])
        for rank in fields:
            self.assertEqual(rank["cpu_backing_bytes"], 3 << 30)
            self.assertEqual(rank["resident_compute_weight_bytes"], 3 << 30)
            self.assertEqual(rank["compute_gradient_bytes"], 3 << 30)
            self.assertEqual(rank["device_owner_optimizer_state_bytes"], rank["adamw_elements"] * 8)
            self.assertIsNone(rank["optimizer_seconds"])

    def test_unequal_blocks_separate_placement_views_and_exposed_wait(self):
        args = ("--blocks", "3", "--gather-ms", "4")
        result = report("uneven", 2, *args)
        self.assertIsNone(result["exposed_wait_lower_bound_ms"])
        self.assertEqual(result["first_two_view_bytes"], 1152 << 20)
        masters = [r["device_owner_master_bytes"] for r in result["fields_by_rank"]]
        self.assertEqual(sorted(masters), [384 << 20, 1024 << 20])
        for compute, wait in (("1", 3), ("8", 0)):
            other = report("uneven", 2, *args, "--compute-ms", compute)
            self.assertEqual(other["plan_id"], result["plan_id"])
            self.assertEqual(other["exposed_wait_lower_bound_ms"], wait)
        large = report("uneven", 64, "--blocks", "3")
        self.assertEqual(large["sharded_master_estimates"][-1]["bytes_per_rank"], 22 << 20)
        self.assertEqual(large["first_two_view_bytes"], result["first_two_view_bytes"])

    def test_sparse_pipeline_with_private_experts(self):
        result = report("pipeline", 4, "--blocks", "5")
        self.assertEqual(result["joint_graphs"], "passed")
        self.assertEqual((result["world_size"], result["p2p_peers"]), (8, 4))
        self.assertEqual(result["manifest_index"], {"call_list_visits": result["manifest_calls"], "p2p_entries": 16})
        self.assertEqual(result["baseline_pair_scan"], {"group_pairs": 52, "call_list_visits": 1456})
        fields = result["fields_by_rank"]
        # Each lane sees its local expert. Each stage owns two experts per block.
        self.assertEqual({r["resident_compute_weight_bytes"] for r in fields}, {2 * (1088 << 20), 3 * (1088 << 20)})
        self.assertEqual(sum(r["device_owner_master_bytes"] for r in fields), 5 * (1152 << 20))

    def test_whole_owner_layout_and_hypothetical_cuts_at_1024_ranks(self):
        result = report("capacity", 1024)
        self.assertEqual((result["buckets"], result["idle_ranks"]), (32, 992))
        self.assertEqual((result["max_master_bytes"], result["mean_master_bytes"]), (1 << 30, 32 << 20))
        estimates = {row["shard_degree"]: row for row in result["sharded_master_estimates"]}
        for degree, mib in ((1, 32768), (8, 4096), (32, 1024), (128, 256), (1024, 32)):
            self.assertEqual(estimates[degree]["copies"] * degree, 1024)
            self.assertEqual(estimates[degree]["bytes_per_rank"], mib << 20)
            self.assertEqual(estimates[degree]["padding_bytes_per_copy"], 0)
        odd = report("capacity", 3, "--blocks", "2")
        self.assertEqual(odd["sharded_master_estimates"][-1]["padding_bytes_per_copy"], 16)

    def test_preview_and_manifest_cli_do_not_need_site_packages(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
        command = [sys.executable, "-B", "-S", str(script), "training-scale"]
        preview = json.loads(subprocess.check_output([*command, "--dp", "1", "--blocks", "1"]))
        self.assertEqual(preview["joint_graphs"], "passed")
        result = json.loads(subprocess.check_output([*command, "--case", "manifest", "--dp", "8"]))
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["baseline_pair_scan"], {"group_pairs": 28, "call_list_visits": 5600})
        self.assertEqual(result["manifest_index"], {"call_list_visits": 800, "p2p_entries": 0})
        group = GroupSpec("world", "world", tuple(range(1024)))
        self.assertEqual(training_scale._pair_scan((group,), dict.fromkeys(group.ranks, 100)),
                         {"group_pairs": 523776, "call_list_visits": 104755200})

    def test_budgets_and_invalid_cases_stop_before_compilation(self):
        with patch.object(training_scale, "_description", side_effect=AssertionError):
            for case, dp, blocks in (("dense", 1024, "32"), ("pipeline", 64, "2"), ("uneven", 64, "80")):
                result = report(case, dp, "--blocks", blocks)
                self.assertEqual(result["status"], "skipped")
                self.assertIn("budget", result["reason"])
                self.assertNotIn("plan_id", result)
            for args in (("manifest", 1025), ("manifest", 8, "--blocks", "2"), ("pipeline", 3),
                         ("uneven", 2, "--gather-ms", "nan"), ("dense", 1, "--blocks", "0")):
                with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    report(*args)
