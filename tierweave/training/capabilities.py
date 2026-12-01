"""Declared training capabilities; querying does not probe devices or packages."""
from __future__ import annotations

from ..configuration import CapabilityCatalog, CapabilitySpec, ValidationEvidence


def _tests(path: str) -> tuple[ValidationEvidence, ...]:
    return (ValidationEvidence(
        "runtime_tests", "not_run",
        "Test definitions are provided; numerical, device and distributed behavior require an existing environment.",
        path,
    ),)


_CAPABILITIES = CapabilityCatalog((
    CapabilitySpec(
        "training.residency", "implemented",
        "Resident, streamed and per-parameter mixed compute-weight policies share one update path.",
        conditions=("Every old-version reader completes before update and publication.",),
        limitations=("Compute-weight placement is independent of gradient placement; streamed weights require CPU master weights.",
                     "Pinned staging excludes inputs, activations and optimizer kernel workspace."),
        evidence=_tests("tests/test_weight_store.py"),
    ),
    CapabilitySpec(
        "training.offload_policy", "implemented",
        "Per-block component lists resolve complete placement choices before bucket planning and allocation.",
        conditions=("Components are master_weight, weight, grad and optim_state; master_grad is a compatibility alias for grad.",
                    "The frozen offload registry supplies the policy's defaults, validation and declared effects.",
                    "Offloaded weight requires master_weight; an explicit master_grad alias must agree with grad.",
                    "Every shared-parameter use resolves to the same complete policy."),
        limitations=("Master weights and optimizer state independently select owner CPU/device storage; CPU compute-weight backing remains.",
                     "CPU gradients use FP32 storage; device gradients use FP32 or BF16 storage with per-contribution rounding.",
                     "BF16 gradient reduction uses BF16 wire storage and does not claim FP32 collective arithmetic.",
                     "Omitted blocks default to master_weight/optim_state; explicit lists never gain implicit components.",
                     "Activation recompute/retain is configured separately."),
        evidence=(_tests("tests/test_cpu_grad_lowering.py") + _tests("tests/test_offload_configuration.py")
                  + _tests("tests/test_component_state.py")),
    ),
    CapabilitySpec(
        "training.pipeline", "implemented",
        "Synchronous 1F1B pipeline scheduling composes with offload and owner-sharded updates.",
        conditions=("All ranks use compatible boundary/registry metadata and a certified communication plan.",),
        limitations=("Boundary payloads have explicit fixed shapes and dtypes.",
                     "The functional adapter has one Tensor input/output per block.",
                     "Cross-stage shared parameter replicas are not synthesized.",
                     "The next step starts after the global version fence."),
        evidence=_tests("tests/test_pipeline_offload.py"),
    ),
    CapabilitySpec(
        "training.schedule_cache", "implemented",
        "Bounded graph templates and explicit phases reuse action-free analysis with incremental ready queues.",
        conditions=("Phases register on a healthy drained engine and preserve store keys and retained streamed keys.",
                    "Required host/device slot families, dtypes and counts fit the original reservation.",
                    "Mesh participants agree on each selection and share a common certification generation."),
        limitations=("Each execution binds fresh batches, loss, version and stream event; runtime values are not cached.",
                     "Incompatible storage changes require rebuilding; legacy communicators without a mesh keep a fixed plan.",
                     "Static validation does not establish runtime speedup or distributed liveness."),
        evidence=(_tests("tests/test_graph_plan_cache.py") + _tests("tests/test_executor_ready_queue.py")
                  + _tests("tests/test_step_bindings.py") + _tests("tests/test_training_plan_cache.py")),
    ),
    CapabilitySpec(
        "training.optimizer_offload", "implemented",
        "Whole-parameter buckets use owner-only CPU/device master and optimizer-state shards.",
        conditions=("Replica groups and global owners match each parameter's placement.",),
        limitations=("Muon and AdamW are implemented with the documented formulas.",
                     "Muon requires complete matrices, including batched matrices.",
                     "Bucket reduce/broadcast is implemented; reduce-scatter/all-gather is not."),
        evidence=_tests("tests/test_bucket_store.py") + _tests("tests/test_component_updates.py"),
    ),
    CapabilitySpec(
        "training.cpu_gradients", "implemented",
        "CPU FP32 accumulation shares storage within selected accumulation groups and reduces through representatives.",
        conditions=("Distributed CPU placement uses a common bucket layout, resource topology and communicator setup.",
                    "Each sharing domain has a supported backend; CPU collectives use configured Gloo groups."),
        limitations=("D2H receive slots and H2D weight staging remain bounded private pinned buffers.",
                     "CPU DP has an independent execution domain; hardware contention can limit overlap.",
                     "With CPU master/state, AdamW runs on CPU and Muon uses device orthogonalization.",
                     "Device master/state paths stage the reduced CPU gradient for device optimizer computation."),
        evidence=_tests("tests/test_cpu_hierarchy.py") + _tests("tests/test_cpu_updates.py"),
    ),
    CapabilitySpec(
        "planning.resource_topology", "implemented",
        "Logical ranks, coherent domains, accumulation partitions and CPU allocation targets have independent contracts.",
        conditions=("CPU sharing requires a backend implementing coherent allocations for the declared domain.",
                    "Topology changes require rebuilding and collective agreement on the layout and mesh."),
        limitations=("The bundled POSIX backend supports physical-host-local sharing; cross-host sharing needs a custom backend.",
                     "Domain capacity bounds persistent tensor payload, excluding staging, workspace and backend overhead.",
                     "Complete declared link costs guide shared placement and balanced owner/representative tie-breaks; unknown costs retain deterministic defaults.",
                     "POSIX placement is rank-process first-touch, not NUMA binding; strict locality labels need a capable custom backend.",
                     "Automatic network routing, hardware discovery and remote CPU task migration are not implemented."),
        evidence=(_tests("tests/test_resource_topology.py") + _tests("tests/test_topology_mesh.py")
                  + _tests("tests/test_topology_layout.py") + _tests("tests/test_shared_memory_backend.py")),
    ),
    CapabilitySpec(
        "training.topology_resources", "implemented",
        "Declared path resources join existing task admission and graph certification for communication and CPU memory accesses.",
        conditions=("Resource claims have an explicit SchedulingPolicy and matching executor capacities.",
                    "Caller-declared envelopes cover backend traffic; automatic collective claims require complete path declarations."),
        limitations=("Admission is per rank executor, not a distributed bandwidth lease or system-wide contention controller.",
                     "CPU memory claims conservatively cover all local persistent buffers and may restrict lightweight CPU tasks.",
                     "Pinned staging and backend routes retain their existing implementations; transport labels do not force NVLink or IB."),
        evidence=_tests("tests/test_topology_resources.py"),
    ),
    CapabilitySpec(
        "training.bucket_layout", "implemented",
        "A preallocation plan assigns bucket owners, contiguous replica arenas and compact owner state arenas.",
        conditions=("Initialize through ParameterStore.from_plan for shared arenas.",),
        limitations=("Legacy registration uses singleton buckets.",
                     "Transfer slots are conservatively reserved; numerical kernels still allocate workspace.",
                     "Owner-capacity failure rejects the plan; automatic bucket repartitioning is not implemented."),
        evidence=_tests("tests/test_bucket_training.py"),
    ),
    CapabilitySpec(
        "modeling.functional_blocks", "implemented",
        "Blocks select recompute or retain; repeated invocations share same-version parameter identities.",
        conditions=("Modules are pure and buffer-free; no hidden collectives or external RNG generators.",),
        limitations=("Automatic model tracing and arbitrary Python control-flow lowering are not implemented.",
                     "Autograd produces gradients in compute precision; accumulation uses FP32 arithmetic with the declared FP32/BF16 storage."),
        evidence=_tests("tests/test_torch_state.py"),
    ),
    CapabilitySpec(
        "training.activation_policy", "implemented",
        "Per-block recompute/retain policies compose with resident and streamed weights.",
        conditions=("Saved graphs hold their weight readers through backward retirement.",),
        limitations=("Streamed keys used by retain blocks occupy a deduplicated device cache for the step.",
                     "Activation admission uses declared per-invocation byte bounds; unknown sizes cannot satisfy a configured budget.",
                     "Saved activations remain on the compute device; activation offload and selective operator recomputation are not implemented."),
        evidence=_tests("tests/test_activation_schedule.py"),
    ),
    CapabilitySpec(
        "training.block_communication", "implemented",
        "Declared whole-block forward/backward communication joins PP and bucket-update planning.",
        conditions=("Every rank supplies the same complete BlockPlan registry and an explicit SchedulingPolicy.",
                    "Registered adapters accept TaskContext and honor the declared participant, progress and completion protocol."),
        limitations=("Each atomic phase has one participant group; recompute backward declarations include the replay protocol.",
                     "Arbitrary hidden collectives and kernel semantics cannot be inferred from Python modules.",
                     "TP/CP/SP and other module-parallel algorithms are not implemented."),
        evidence=_tests("tests/test_block_training_engine.py"),
    ),
    CapabilitySpec(
        "inspection.training_plan", "implemented",
        "Explicit metadata can compile and inspect the same PP/offload dependency graph without tensor allocation.",
        limitations=("A validated description is not numerical, hardware-availability or throughput validation.",
                     "Input/activation memory and kernel workspace may remain unknown.",
                     "Preview returns immutable descriptions, never executable actions."),
        evidence=_tests("tests/test_training_preview.py"),
    ),
    CapabilitySpec(
        "planning.placement", "implemented",
        "Contiguous stage partitioning and whole-parameter owner balancing consume caller-supplied profiles.",
        conditions=("The schedule factory and cost inputs describe the same training workload.",),
        limitations=("Search ranks caller-supplied candidates; the framework does not propose or run experiments.",
                     "An optimum of the cost model is not a measured throughput guarantee."),
        evidence=_tests("tests/test_planning.py"),
    ),
    CapabilitySpec("inference", "unsupported", "Inference request scheduling and prefill/decode orchestration are not implemented."),
    CapabilitySpec("distillation", "unsupported", "Teacher/student distillation workflows are not implemented."),
    CapabilitySpec("parallel.cp", "unsupported", "Context-parallel attention algorithms are not implemented."),
    CapabilitySpec("parallel.sp", "unsupported", "Sequence-parallel operator/layout adapters are not implemented."),
    CapabilitySpec("parallel.tp", "unsupported", "Tensor-parallel operator adapters are not implemented."),
    CapabilitySpec("tuning.automatic", "unsupported", "Automatic calibration, experiment selection and tuning loops are not implemented."),
), name="tierweave.training").freeze()


def get_training_capabilities() -> CapabilityCatalog:
    """Return declared code support; installed runtime/device availability is unknown."""
    return _CAPABILITIES
