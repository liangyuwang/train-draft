"""Immutable execution-plan descriptions built only from graph metadata.

Actions, tensors and process-group handles are neither inspected nor serialized.
The identifier describes the declared plan, not numerical kernel equivalence.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any

from ..core.communication import CommunicationCall, ParallelLayout, ParallelMesh, ParallelTopology
from ..core.graph import Lane, TaskGraph
from ..core.task_values import TaskValue
from .validation import describe_rank_graph, validate_joint_graphs


_SCHEMA_VERSION = 1


def _freeze(value: Any, path: str = "document", active: set[int] | None = None) -> Any:
    """Copy JSON values into immutable containers, without stringifying objects."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return 0.0 if value == 0 else value
    if not isinstance(value, (Mapping, list, tuple)):
        raise TypeError(f"{path} contains unsupported JSON value type {type(value).__name__}")
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError(f"{path} contains a circular container")
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            if any(type(key) is not str for key in value):
                raise TypeError(f"{path} mapping keys must be strings")
            return MappingProxyType({
                key: _freeze(value[key], f"{path}.{key}", active) for key in sorted(value)
            })
        return tuple(_freeze(item, f"{path}[{index}]", active) for index, item in enumerate(value))
    finally:
        active.remove(identity)


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":") if indent is None else None, indent=indent)


@dataclass(frozen=True, init=False, repr=False, slots=True)
class ExecutionPlanPreview:
    """A versioned, defensive snapshot with a canonical SHA256 identifier.

    Use :func:`describe_execution_plan` to construct a validated plan. The
    identifier includes graph descriptors, manifests and supplied JSON metadata,
    but excludes actions and the identifier field itself. Returned dictionaries
    are independent copies; mutating them cannot alter this snapshot.
    """

    _document: Mapping[str, Any]

    def __init__(self, document: Mapping[str, Any]) -> None:
        if not isinstance(document, Mapping):
            raise TypeError("Preview document must be a mapping")
        if document.get("schema_version") != _SCHEMA_VERSION or type(document.get("schema_version")) is not int:
            raise ValueError("Unsupported execution-plan preview schema version")
        if document.get("schema") != "tierweave.execution_plan" or "plan_id" in document:
            raise ValueError("Preview requires an execution-plan document without an assigned plan_id")
        snapshot = _freeze(document)
        digest = hashlib.sha256(_json(_thaw(snapshot)).encode("utf-8")).hexdigest()
        object.__setattr__(self, "_document", MappingProxyType({**snapshot, "plan_id": digest}))

    @property
    def schema_version(self) -> int:
        return self._document["schema_version"]

    @property
    def plan_id(self) -> str:
        return self._document["plan_id"]

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-compatible document, including plan_id."""
        return _thaw(self._document)

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize deterministically; formatting does not change plan_id."""
        if indent is not None and (type(indent) is not int or indent < 0):
            raise ValueError("JSON indent must be a nonnegative integer or None")
        return _json(self.to_dict(), indent=indent)


def _rank(rank: Any) -> None:
    if type(rank) is not int or rank < 0:
        raise ValueError("Graph and manifest ranks must be nonnegative integers")


def _manifest(call: CommunicationCall) -> dict[str, Any]:
    result = {
        "order": call.order,
        "group": call.group,
        "operation": call.operation,
        "domain": call.domain,
        "communication_queue": call.communication_queue,
        "shape": call.shape,
        "dtype": call.dtype,
        "root": call.root,
        "peer": call.peer,
        "input_splits": call.input_splits,
        "output_splits": call.output_splits,
    }
    if call.output_shape is not None:
        result.update(output_shape=call.output_shape, rank_order=call.rank_order,
                      reduction=call.reduction, temporary_bytes=call.temporary_bytes)
    if call.transfers:
        result["transfers"] = [
            {"direction": message.direction, "peer": message.peer,
             "shape": message.shape, "dtype": message.dtype}
            for message in call.transfers
        ]
    if call.fused is not None:
        result["fused"] = asdict(call.fused)
    if call.coalesced:
        result["coalesced"] = [_manifest(member) for member in call.coalesced]
    return result


def _rank_preview(
    rank: int, graph: TaskGraph, manifest: tuple[CommunicationCall, ...] | None,
) -> dict[str, Any]:
    plan = graph.execution_plan()
    effective = plan.dependencies
    launches = plan.launch_dependencies
    topological = plan.order
    critical_paths = plan.critical_paths
    if any(not math.isfinite(value) for value in critical_paths.values()):
        raise ValueError("Aggregate duration estimates must remain finite")
    unspecified = sorted(key for key, task in graph.tasks.items() if task.estimated_seconds == 0)
    lane_counts = {lane.value: sum(task.lane is lane for task in graph.tasks.values()) for lane in Lane}
    tasks = []
    for key in sorted(graph.tasks):
        task = graph.execution_tasks[key]
        tasks.append({
            "id": key,
            "lane": task.lane.value,
            "dependencies": tuple(sorted(task.dependencies)),
            "effective_dependencies": tuple(sorted(effective[key])),
            "communication_order": task.communication_order,
            "communication_domain": task.communication_domain if task.communication_order is not None else None,
            "communication_queue": task.communication_queue,
            "launch_dependencies": tuple(sorted(launches[key])),
            "fused": None if task.fused is None else asdict(task.fused),
            "priority": task.priority,
            "resources": dict(task.resources),
            "estimated_seconds": float(task.estimated_seconds),
            "duration_status": "unspecified_or_zero" if task.estimated_seconds == 0 else "estimated",
            "remaining_critical_path_estimated_seconds": float(critical_paths[key]),
        })
        if task.coalesced:
            tasks[-1]["coalesced"] = task.coalesced
        if type(task.action) is TaskValue:
            tasks[-1]["value"] = asdict(task.action)
            tasks[-1]["inline_candidate"] = key in plan.task_values
    return {
        "rank": rank,
        "tasks": tasks,
        "topological_order": topological,
        "communication_sequence": plan.communication_sequence,
        "communication_sequences": dict(plan.communication_sequences),
        "communication_concurrency": graph.communication_concurrency,
        "communication_queues": tuple(sorted({task.communication_queue for task in graph.tasks.values()
                                               if task.communication_queue is not None})),
        "scheduling": None if graph.scheduling is None else {
            "capacities": dict(graph.scheduling.capacities),
            "max_in_flight": graph.scheduling.max_in_flight,
            "admission": "deterministic_whole_task_waves_and_lane_fifo",
            "fifo_lanes": tuple(lane.value for lane in Lane if lane is not Lane.CPU),
            "comm_fifo": "per_queue" if graph.communication_concurrency else "single_queue",
            "cpu_execution": "bounded_worker_pool_with_explicit_dependencies",
        },
        "manifest": None if manifest is None else [_manifest(call) for call in manifest],
        "counts": {
            "tasks": len(tasks),
            "tasks_by_lane": lane_counts,
            "explicit_edges": sum(len(task.dependencies) for task in graph.tasks.values()),
            "effective_edges": sum(len(dependencies) for dependencies in effective.values()),
            "communication_tasks": len(plan.communication_sequence),
            "positive_duration_estimates": len(tasks) - len(unspecified),
            "unspecified_or_zero_durations": len(unspecified),
        },
        "critical_path_estimate": {
            "seconds": float(max(critical_paths.values(), default=0.0)),
            "basis": "effective_dependencies",
            "status": "empty" if not tasks else "incomplete" if unspecified else "estimated",
            "unspecified_or_zero_tasks": unspecified,
        },
    }


def describe_execution_plan(
    graphs: Mapping[int, TaskGraph], *,
    manifests: Mapping[int, Sequence[CommunicationCall]] | None = None,
    mesh: ParallelLayout | None = None,
    configuration: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ExecutionPlanPreview:
    """Describe validated graphs without calling or retaining their actions.

    Rank IDs, task IDs, dependency sets, resource names and communication calls
    are ordered deterministically. IDs retain their original spelling; distinct
    task names are never merged. Manifests, when supplied, must cover exactly the
    provided graphs and match their local communication ordinals and fused
    contracts. Supplying both mesh and manifests additionally requires and
    validates every world rank.

    Configuration and metadata accept string-keyed mappings, lists/tuples and
    built-in JSON scalar values. Unsupported objects, cycles and nonfinite
    numbers are rejected rather than converted to object representations.

    Task durations have no built-in measurement provenance. In particular, the
    default zero is not evidence of measured zero cost. Critical-path estimates
    use effective dependencies and supplied durations, including any declared
    scheduling policy's CUDA/CPU_COMM lane FIFO and admission barriers. They do
    not model CPU worker queueing, additional dynamic contention, host issue
    costs or cross-rank wait times, and are not measured step times or throughput
    claims.
    """
    if not isinstance(graphs, Mapping) or not graphs:
        raise ValueError("An execution-plan preview requires at least one rank graph")
    for rank in graphs:
        _rank(rank)
    if mesh is not None and not isinstance(mesh, (ParallelMesh, ParallelTopology)):
        raise TypeError("mesh must be a ParallelTopology or ParallelMesh")
    snapshots = {}
    for rank in sorted(graphs):
        if mesh is not None:
            mesh.stage_of(rank)
        if not isinstance(graphs[rank], TaskGraph):
            raise TypeError("Graph values must be TaskGraph instances")
        graph = graphs[rank].copy()
        graph.validate()
        snapshots[rank] = graph
    for name, values in (("configuration", configuration), ("metadata", metadata)):
        if values is not None and not isinstance(values, Mapping):
            raise TypeError(f"{name} must be a string-keyed mapping")
    frozen_configuration = _freeze({} if configuration is None else configuration, "configuration")
    frozen_metadata = _freeze({} if metadata is None else metadata, "metadata")

    ordered_manifests = None
    if manifests is not None:
        if not isinstance(manifests, Mapping):
            raise TypeError("manifests must be a rank mapping")
        for rank in manifests:
            _rank(rank)
        if set(manifests) != set(snapshots):
            raise ValueError("Manifests must cover exactly the provided rank graphs")
        ordered_manifests = {}
        for rank, calls in manifests.items():
            if isinstance(calls, (str, bytes)) or not isinstance(calls, Sequence):
                raise TypeError("Each manifest must be a sequence of CommunicationCall values")
            if any(not isinstance(call, CommunicationCall) for call in calls):
                raise TypeError("Each manifest must contain CommunicationCall values")
            calls = tuple(sorted(calls, key=lambda call: call.order))
            orders = [call.order for call in calls]
            ordered_tasks = [snapshots[rank].tasks[key]
                             for key in snapshots[rank].communication_sequence()]
            graph_orders = [task.communication_order for task in ordered_tasks]
            if orders != graph_orders:
                raise ValueError("Graph communication tasks differ from its declared manifest")
            if any(task.fused != call.fused for task, call in zip(ordered_tasks, calls)):
                raise ValueError("Graph fused contract differs from its declared manifest")
            if any(task.communication_domain != call.domain for task, call in zip(ordered_tasks, calls)):
                raise ValueError("Graph communication domain differs from its declared manifest")
            if any(task.communication_queue != call.communication_queue for task, call in zip(ordered_tasks, calls)):
                raise ValueError("Graph communication queue differs from its declared manifest")
            if any(task.resources.get("communication_temporary_bytes", 0) < call.temporary_bytes
                   for task, call in zip(ordered_tasks, calls)):
                raise ValueError("Graph communication_temporary_bytes fall short of the declared manifest")
            ordered_manifests[rank] = calls
        if mesh is not None:
            validate_joint_graphs(mesh, {rank: describe_rank_graph(graph) for rank, graph in snapshots.items()},
                                  ordered_manifests)

    ranks = [_rank_preview(rank, graph, None if ordered_manifests is None else ordered_manifests[rank])
             for rank, graph in snapshots.items()]
    mesh_description = None if mesh is None else {
        "pp_degree": mesh.pp_degree,
        "pipeline_width": mesh.pipeline_width,
        "pipeline_paths": [{"ranks": path.ranks, "group": path.group}
                           for path in mesh.pipeline_paths],
        "topology": None if mesh.topology is None else mesh.topology.to_dict(),
        "world_size": mesh.world_size,
        "groups": [{"name": group.name, "kind": group.kind, "ranks": group.ranks}
                   for group in sorted(mesh.groups(), key=lambda group: group.name)],
    }
    if isinstance(mesh, ParallelMesh):
        # Preserve compatibility metadata only for the legacy constructor.
        # Explicit paths do not imply expert axes or physical machine geometry.
        mesh_description.update({
            "nodes": mesh.nodes, "gpus_per_node": mesh.gpus_per_node,
            "ep_degree": mesh.ep_degree, "expert_dp_degree": mesh.expert_dp_degree,
            "logical_shape": mesh.shape, "rank_order": mesh.rank_order,
        })
    return ExecutionPlanPreview({
        "schema": "tierweave.execution_plan",
        "schema_version": _SCHEMA_VERSION,
        "configuration": frozen_configuration,
        "metadata": frozen_metadata,
        "mesh": mesh_description,
        "validation": {
            "local_graphs": "passed",
            "manifest_task_orders": "not_provided" if manifests is None else "passed",
            "joint_graphs": "passed" if mesh is not None and manifests is not None else "not_checked",
            "joint_graphs_requires": "complete_mesh_and_manifests",
            "fused_kernel_semantics": "declared_not_verified",
            "fused_backend_support": "not_probed",
        },
        "ranks": ranks,
        "summary": {
            "ranks": len(ranks),
            "tasks": sum(rank["counts"]["tasks"] for rank in ranks),
            "effective_edges": sum(rank["counts"]["effective_edges"] for rank in ranks),
            "communication_task_endpoints": sum(rank["counts"]["communication_tasks"] for rank in ranks),
            "tasks_by_lane": {lane.value: sum(rank["counts"]["tasks_by_lane"][lane.value] for rank in ranks)
                              for lane in Lane},
            "unspecified_or_zero_durations": sum(rank["counts"]["unspecified_or_zero_durations"] for rank in ranks),
            "max_rank_critical_path_estimated_seconds": max(rank["critical_path_estimate"]["seconds"] for rank in ranks),
        },
        "estimate_policy": {
            "source": "Task.estimated_seconds",
            "provenance": "caller_supplied_unverified",
            "zero_duration": "unspecified_or_zero_not_measured_zero",
            "unknown_costs": "contribute_zero_to_structural_estimates",
            "critical_path_includes": ("effective_completion_dependencies", "declared_lane_fifo",
                                       "declared_admission_barriers"),
            "critical_path_excludes": ("unmodeled_lane_serialization", "dynamic_resource_contention",
                                       "cpu_worker_queueing", "host_issue_costs", "cross_rank_wait_times"),
            "performance_claim": False,
            "plan_id_covers_action_semantics": False,
        },
    })
