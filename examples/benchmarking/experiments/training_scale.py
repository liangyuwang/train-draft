"""Measure one training preview, bucket layout or manifest validation without tensors."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from time import perf_counter

from tierweave.core import CommunicationCall, GroupSpec, ParallelMesh, TensorSpec, validate_manifests
from tierweave.training import (
    InvocationDescription, OptimizerConfig, ParameterDescription, ParameterLayoutSpec,
    RankDescription, TrainingDescription, compile_training_preview,
)
from tierweave.training.planning import plan_bucket_layout


def _matrix(key: str, rows: int, columns: int, stage: int, group: str) -> ParameterLayoutSpec:
    return ParameterLayoutSpec(
        key, (rows, columns), stage, group, dtype="float32", state_names=("first_moment", "second_moment"),
        master_weight_residency="device", optimizer_state_residency="device",
    )


def _description(dp: int, blocks: int, case: str) -> TrainingDescription:
    """One FP32 AdamW bucket per matrix. The pipeline case adds one expert per lane."""
    stages = lanes = 2 if case == "pipeline" else 1
    mesh = ParallelMesh.from_logical_shape(expert_dp_degree=dp // lanes, ep_degree=lanes, pp_degree=stages)
    specs = []
    calls = {(stage, lane): [] for stage in range(stages) for lane in range(lanes)}
    for i in range(blocks):
        stage = i * stages // blocks
        key = f"block{i}"
        rows = (2048, 16384, 4096)[i % 3] if case == "uneven" else 16384
        specs.append(_matrix(key, rows, 16384, stage, f"dense_dp/{stage}"))
        for lane in range(lanes):
            keys = (key,)
            if case == "pipeline":
                expert = f"{key}.expert{lane}"
                specs.append(_matrix(expert, 4096, 4096, stage, f"expert_dp/{stage}/{lane}"))
                keys += (expert,)
            calls[stage, lane].append(InvocationDescription(key, keys))
    ranks = range(mesh.world_size)
    layout = plan_bucket_layout(specs, mesh.groups(), bucket_target_bytes=1,
                                rank_stages={r: mesh.stage_of(r) for r in ranks})
    parameters = tuple(
        ParameterDescription(p, optimizer=OptimizerConfig(kind="adamw"),
                             master_weight_residency="device", optimizer_state_residency="device")
        for p in layout.placements
    )
    return TrainingDescription(
        mesh, parameters, tuple(RankDescription(r, tuple(calls[mesh.coordinates(r)[1:]])) for r in ranks),
        (TensorSpec((1, 16384), "float32"),) * (stages - 1), layout_plan=layout, device_type="cpu",
    )


def _shard_estimates(dp: int, parameters) -> list[dict]:
    """Capacity only. Pad each FP32 matrix to equal cuts within each shard group."""
    sizes = [p.numel for p in parameters]
    total = sum(sizes) * 4
    estimates = []
    for degree in range(1, dp + 1):
        if dp % degree:
            continue
        payload = sum((n + degree - 1) // degree for n in sizes) * 4
        estimates.append({"shard_degree": degree, "copies": dp // degree, "bytes_per_rank": payload,
                          "padding_bytes_per_copy": degree * payload - total})
    return estimates


def _capacity(dp: int, blocks: int) -> dict:
    # A single replica group keeps the whole-bucket control independent of
    # the cost of expanding a full execution graph on every rank.
    group = GroupSpec("dense", "dense_dp", tuple(range(dp)))
    specs = [_matrix(f"block{i}", 16384, 16384, 0, group.name) for i in range(blocks)]
    start = perf_counter()
    layout = plan_bucket_layout(specs, (group,), bucket_target_bytes=1, rank_stages=dict.fromkeys(group.ranks, 0))
    elapsed = perf_counter() - start
    masters = [0] * dp
    for bucket in layout.buckets:
        for rank in bucket.owner_ranks:
            masters[rank] += bucket.numel * 4
    return {
        "status": "planned", "layout_seconds": elapsed, "buckets": len(layout.buckets),
        "master_bytes_by_rank": masters, "idle_ranks": masters.count(0),
        "max_master_bytes": max(masters), "mean_master_bytes": sum(masters) / dp,
        "sharded_master_estimates": _shard_estimates(dp, specs),
    }


def _pair_scan(groups, lengths: dict[int, int]) -> dict:
    """Exact work of the original peer loop for one pass over these call lists."""
    pairs = visits = 0
    for group in groups:
        size = len(group.ranks)
        pairs += size * (size - 1) // 2
        visits += (size - 1) * sum(lengths[r] for r in group.ranks)
    return {"group_pairs": pairs, "call_list_visits": visits}


def _manifest(dp: int) -> dict:
    # Isolate the cost of validating a single collective-only group. Immutable
    # declarations can be shared while the validator still visits every rank.
    group = GroupSpec("world", "world", tuple(range(dp)))
    calls = tuple(CommunicationCall(i, group.name, "all_reduce_sum", (1,), "float32") for i in range(100))
    manifests = dict.fromkeys(group.ranks, calls)
    start = perf_counter()
    validate_manifests((group,), manifests)
    return {"status": "validated", "validation_seconds": perf_counter() - start,
            "calls_per_rank": len(calls), "p2p_peers": 0,
            "manifest_index": {"call_list_visits": dp * len(calls), "p2p_entries": 0},
            "baseline_pair_scan": _pair_scan((group,), {r: len(calls) for r in group.ranks})}


def _preview(args, blocks: int) -> dict:
    world = args.dp * (2 if args.case == "pipeline" else 1)
    limits = {"world_size": world, "max_preview_ranks": args.max_preview_ranks, "max_rank_blocks": args.max_rank_blocks}
    if world > args.max_preview_ranks:
        return {**limits, "status": "skipped", "reason": "preview rank budget exceeded"}
    if args.dp * blocks > args.max_rank_blocks:
        return {**limits, "status": "skipped", "reason": "rank-block budget exceeded"}
    start = perf_counter()
    model = _description(args.dp, blocks, args.case)
    preview = compile_training_preview(model)
    elapsed = perf_counter() - start
    plan_bytes = len(preview.to_json(indent=None).encode("utf-8"))
    plan = preview.to_dict()
    groups = model.mesh.groups()
    lengths, peers = {}, set()
    p2p_entries = 0
    for rank in plan["ranks"]:
        source = rank["rank"]
        lengths[source] = len(rank["manifest"])
        for call in rank["manifest"]:
            peer = call["transfers"][0]["peer"] if call.get("transfers") else call["peer"]
            if call["operation"] in {"send", "recv", "batch_p2p"}:
                p2p_entries += 1
                peers.add((call["group"], min(source, peer), max(source, peer)))
    fields = ("rank", "cpu_backing_bytes", "resident_compute_weight_bytes", "compute_gradient_bytes",
              "device_owner_master_bytes", "device_owner_optimizer_state_bytes")
    resources = []
    for rank in plan["metadata"]["resources"]:
        row = {key: rank[key] for key in fields}
        row["adamw_elements"] = row["device_owner_master_bytes"] // 4
        row["optimizer_seconds"] = model.layout_plan.seconds_by_rank[row["rank"]]
        resources.append(row)
    result = {
        **limits, "status": "compiled", "planning_seconds": elapsed, "plan_id": preview.plan_id,
        "plan_json_bytes": plan_bytes, "joint_graphs": plan["validation"]["joint_graphs"],
        "groups": len(groups), "membership_entries": sum(len(g.ranks) for g in groups),
        "tasks": plan["summary"]["tasks"], "effective_edges": plan["summary"]["effective_edges"],
        "manifest_calls": sum(lengths.values()), "p2p_peers": len(peers),
        "manifest_index": {"call_list_visits": sum(lengths.values()), "p2p_entries": p2p_entries},
        "baseline_pair_scan": _pair_scan(groups, lengths), "fields_by_rank": resources,
    }
    if args.case == "uneven":
        parameters = model.layout_plan.parameters
        result["sharded_master_estimates"] = _shard_estimates(args.dp, parameters)
        first_two = {key for call in model.ranks[0].invocations[:2] for key in call.parameter_keys}
        result["first_two_view_bytes"] = sum(p.numel * 4 for p in parameters if p.key in first_two)
        wait = None
        if args.gather_ms is not None and args.compute_ms is not None:
            wait = max(0.0, args.gather_ms - args.compute_ms)
        result.update(assumed_gather_ms=args.gather_ms, assumed_compute_ms=args.compute_ms,
                      exposed_wait_lower_bound_ms=wait)
    return result


def _peak_rss_bytes() -> int | None:
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="benchmark.py training-scale", description=__doc__)
    parser.add_argument("--case", choices=("dense", "uneven", "pipeline", "capacity", "manifest"), default="dense")
    parser.add_argument("--dp", type=int, default=8, help="Dense replicas per stage, 1 to 1024")
    parser.add_argument("--blocks", type=int, help="Total model blocks, 1 to 128 (default 32)")
    parser.add_argument("--max-preview-ranks", type=int, default=64, help="Full preview budget including PP stages")
    parser.add_argument("--max-rank-blocks", type=int, default=2048, help="Preview budget in DP × blocks")
    parser.add_argument("--compute-ms", type=float, help="Assumed compute time of uneven block A")
    parser.add_argument("--gather-ms", type=float, help="Assumed gather time of uneven block B, starting with A")
    args = parser.parse_args(argv)
    if not 1 <= args.dp <= 1024 or min(args.max_rank_blocks, args.max_preview_ranks) < 1:
        parser.error("require 1 <= dp <= 1024 and positive preview budgets")
    for value in (args.compute_ms, args.gather_ms):
        if value is not None and (args.case != "uneven" or not math.isfinite(value) or value < 0):
            parser.error("timing assumptions require the uneven case and finite, nonnegative milliseconds")
    if args.case == "manifest":
        if args.blocks is not None:
            parser.error("manifest validates 100 calls per rank without a model")
        result = _manifest(args.dp)
    else:
        blocks = 32 if args.blocks is None else args.blocks
        if not 1 <= blocks <= 128 or (args.case in ("pipeline", "uneven") and blocks < 2):
            parser.error("require 1 <= blocks <= 128, pipeline and uneven require at least two blocks")
        if args.case == "pipeline" and args.dp % 2:
            parser.error("pipeline requires even DP")
        result = _capacity(args.dp, blocks) if args.case == "capacity" else _preview(args, blocks)
        result["blocks"] = blocks
    result.update(case=args.case, dp=args.dp, python=platform.python_version(), platform=sys.platform,
                  peak_process_rss_bytes=_peak_rss_bytes())
    print(json.dumps(result, allow_nan=False, sort_keys=True))
