"""Compare completed single-rank training steps across TierWeave source checkouts.

Both workloads use FP32, resident weights, CPU master and optimizer state,
two microbatches, and clipping. Data and starting weights
are seeded. Timing includes admission, math, transfers and weight publication.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import threading
import time

from profile_python_overhead import source_metadata, summarize


@contextmanager
def dense(device, matrix_batch_bytes, compile_optimizer=False):
    import torch
    from examples.nanogpt.model import NanoGPTConfig
    from examples.nanogpt.training.config import TrainConfig
    from examples.nanogpt.training.session import make_session, causal_loss_sum
    from tierweave.training import Microbatch

    model = NanoGPTConfig(vocab_size=512, block_size=32, n_layer=4, n_head=4, n_embd=128)
    batch_options = {"optimizer_matrix_batch_bytes": matrix_batch_bytes} if matrix_batch_bytes else {}
    training = TrainConfig(optimizer="muon", activation_policy="retain", batch_size=2,
                           microbatches=2, grad_clip=1.0, lr_schedule="constant",
                           compile_optimizer=compile_optimizer, **batch_options)
    generator = torch.Generator().manual_seed(513)
    batches = []
    for _ in range(training.microbatches):
        ids = torch.randint(model.vocab_size, (training.batch_size, model.block_size + 1), generator=generator)
        batches.append(Microbatch(ids[:, :-1].contiguous(), ids[:, 1:].contiguous()))
    with make_session(model, training, device=device) as session:
        engine = session.engine
        scale = 1 / (training.microbatches * training.batch_size * model.block_size)
        yield engine, lambda: engine.train_step(batches, causal_loss_sum, loss_scale=scale,
                                                 controls={"optimizer.lr": training.learning_rate})


@contextmanager
def matrices(device, bucket_matrices, matrix_batch_bytes, compile_optimizer=False, cpu_workers=2,
             optimizer="muon", gradient_residency="device", width=32, gradient_reduction_device=None):
    import torch
    from tierweave.core import GroupSpec
    from tierweave.runtime import Executor, TorchBackend
    from tierweave.training import (EngineConfig, Microbatch, OptimizerConfig, ParameterLayoutSpec,
                                    ParameterSpec, ParameterStore, TrainingEngine)
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    class MatrixBank(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList(torch.nn.Parameter(torch.randn(width, width) / math.sqrt(width))
                                                  for _ in range(64))

        def forward(self, inputs):
            return (inputs @ torch.stack(tuple(self.weights))).tanh().mean(0)

    torch.manual_seed(791)
    model = MatrixBank()
    initial = {key: value.detach() for key, value in model.named_parameters()}
    block = FunctionalBlock(model, {key: key for key in initial}, activation_policy="retain")
    kinds = ("adamw", "muon") if optimizer == "mixed" else (optimizer,)
    configs = {kind: OptimizerConfig(kind=kind, lr=.001) for kind in kinds}
    reduction = {"gradient_reduction_device": gradient_reduction_device} if gradient_reduction_device else {}
    specs = {key: ParameterSpec(key, optimizer=configs[kinds[i % len(kinds)]],
                                dtype="float32", gradient_residency=gradient_residency, **reduction)
             for i, key in enumerate(initial)}
    group = GroupSpec("world", "dp", (0,))
    state_names = {kind: get_optimizer(config).plan((width, width), config).state_names
                   for kind, config in configs.items()}
    descriptions = [ParameterLayoutSpec(key, tuple(value.shape), 0, group.name,
                                        dtype="float32", gradient_residency=gradient_residency,
                                        state_names=state_names[specs[key].optimizer.kind], **reduction)
                    for key, value in initial.items()]
    plan = plan_bucket_layout(descriptions, (group,), rank_stages={0: 0},
                              bucket_target_bytes=bucket_matrices * width * width * 4)
    batch_options = {"optimizer_matrix_batch_bytes": matrix_batch_bytes} if matrix_batch_bytes else {}
    if compile_optimizer:
        batch_options["optimizer_compile_options"] = {"backend": "inductor"}
    store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=0,
                                     max_pinned_bytes=64 << 20, **batch_options)
    try:
        model.to("meta")
        del initial
        batches = tuple(Microbatch(torch.randn(8, width), torch.randn(8, width)) for _ in range(2))
        with TorchBackend(device, cpu_workers=cpu_workers) as backend:
            engine = TrainingEngine(store, (Invocation("bank", block),), Executor(backend),
                                    config=EngineConfig(max_grad_norm=1.0))
            def loss(value, target):
                return (value - target).square().sum()
            yield engine, lambda: engine.train_step(batches, loss, loss_scale=1 / (len(batches) * 8 * width))
    finally:
        store.close()


def state_digest(store, snapshot=None):
    """Compare complete published weights, gradients and optimizer states after timing."""
    import torch

    digest = hashlib.sha256()
    tensors = {}

    def add(key, tensor):
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode() + b"\0")
        digest.update(value.numpy().tobytes())
        if snapshot is not None:
            tensors[key] = value.clone()

    for key, entry in sorted(store.entries.items()):
        if entry.gpu_version != entry.version or not torch.equal(entry.gpu_weight.cpu(), entry.backing):
            raise RuntimeError(f"Resident publication disagrees with its CPU backing for {key}")
        add(key + "/backing", entry.backing)
        if entry.master is not None:
            add(key + "/master", entry.master)
            gradient = store.optimizer_gradient(key) if getattr(entry.spec, "host_gradient_reduction", False) else entry.gradient
            add(key + "/gradient", gradient)
        for field, tensor in sorted(entry.optimizer_state.items()):
            add(key + "/" + field, tensor)
    for key, state in sorted(store.optimizer_unit_states.items()):
        for field, tensor in sorted(state.states.items()):
            add(key + "/" + field, tensor)
    if snapshot is not None:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensors, snapshot)
    return digest.hexdigest()


def verify_dispatch(make_workload, compile_optimizer=False):
    """Observe eager operands or warmed Inductor external matmul calls outside timed samples."""
    from tierweave.runtime import Communicator, TorchBackend
    from tierweave.training.optimizers.compiled import CompiledOptimizerMath
    from tierweave.training.optimizers.muon import MuonOptimizer
    import torch

    submission = TorchBackend._submit.__code__
    exchange = Communicator.all_to_all.__code__
    phase = MuonOptimizer.execute_phase.__code__
    matrix_functions = (torch.mm, torch.addmm, torch.bmm, torch.baddbmm)
    submissions, matrices = Counter(), Counter()
    exchanges = []
    compiled_calls = {CompiledOptimizerMath.__call__.__code__}
    admitted = getattr(CompiledOptimizerMath, "run_admitted", None)
    if admitted is not None:
        compiled_calls.add(admitted.__code__)
    products = Counter()
    scopes = threading.local()
    lock = threading.Lock()
    active = False

    def observe(frame, event, arg):
        if active and event == "c_call" and getattr(arg, "__name__", None) == "_fused_adamw_":
            with lock:
                products["cpu_fused_adamw"] += 1
        if active and compile_optimizer:
            depth = getattr(scopes, "optimizer", 0)
            if frame.f_code in compiled_calls:
                if event == "call":
                    scopes.optimizer = depth + 1
                elif event == "return":
                    scopes.optimizer = depth - 1
            elif event == "c_call" and depth and arg in matrix_functions:
                with lock:
                    products[arg.__name__] += 1
        if event == "call" and active:
            if frame.f_code is submission:
                with lock:
                    submissions[frame.f_locals["task"].lane.value] += 1
            elif frame.f_code is phase and frame.f_locals["name"] == "orthogonalize":
                shape = tuple(frame.f_locals["value"].shape)
                with lock:
                    matrices[shape] += 1
            elif frame.f_code is exchange:
                with lock:
                    exchanges.append(frame.f_locals["context"].task_id)

    # Install before worker creation. CPU runs math on pool threads, CUDA
    # submits device work from the executor. Keep timing free of both hooks.
    caller, workers = sys.getprofile(), threading.getprofile()
    try:
        threading.setprofile(observe)
        sys.setprofile(observe)
        with make_workload() as (engine, step):
            engine.executor.trace = False
            if compile_optimizer:
                step()  # Exclude compiler tracing and example executions from native call counts.
            active = True
            step()
            active = False
    finally:
        sys.setprofile(caller)
        threading.setprofile(workers)
    return {"submissions_by_lane": dict(submissions), "all_to_all": exchanges,
            "cpu_fused_adamw_calls": products.pop("cpu_fused_adamw", 0),
            "compiled_external_matmuls": dict(products), "muon_orthogonalize": [
        {"shape": list(shape), "calls": count} for shape, count in sorted(matrices.items())]}


def compiled_graph_count():
    from torch._dynamo.utils import counters

    return counters.get("stats", {}).get("unique_graphs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workload", choices=("dense", "matrices"), required=True)
    parser.add_argument("--bucket-matrices", type=int, default=4, help="Matrices per matrix-bank bucket")
    parser.add_argument("--matrix-width", type=int, default=32, help="Side length of each square matrix")
    parser.add_argument("--optimizer", choices=("muon", "adamw", "mixed"), default="muon",
                        help="Matrix-bank optimizer; mixed alternates AdamW and Muon")
    parser.add_argument("--gradient-residency", choices=("cpu", "device"), default="device",
                        help="Matrix-bank gradient accumulation placement")
    parser.add_argument("--gradient-reduction-device", choices=("cpu", "device"),
                        help="Matrix-bank DP reduction placement (defaults to the accumulator)")
    parser.add_argument("--matrix-batch-mib", type=int, default=0, help="Opt-in optimizer matrix batching budget")
    parser.add_argument("--compile-optimizer", action="store_true", help="Run optimizer math with TorchInductor")
    parser.add_argument("--cpu-workers", type=int, default=2, help="Ordinary runtime workers for the matrix-bank workload")
    parser.add_argument("--save-state", type=Path, help="Save final tensors for tolerance-based comparisons")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--verify-dispatch", action="store_true",
                        help="Record actual submissions and matrix shapes in a separate, untimed step")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.samples, args.warmup, args.bucket_matrices, args.cpu_workers, args.matrix_width) < 1:
        parser.error("samples, warmup, bucket-matrices and cpu-workers must be positive")
    if args.workload == "dense" and args.cpu_workers != 2:
        parser.error("The dense training example uses two CPU workers")
    if args.workload == "dense" and (args.matrix_width, args.optimizer, args.gradient_residency,
                                     args.gradient_reduction_device) != (32, "muon", "device", None):
        parser.error("matrix-width, optimizer and gradient placement apply to the matrix-bank workload")
    if args.matrix_batch_mib < 0:
        parser.error("matrix-batch-mib must be nonnegative")
    root = args.source_root.resolve()
    sys.path.insert(0, str(root))
    import tierweave
    import torch
    if Path(tierweave.__file__).resolve().parents[1] != root:
        parser.error("The requested source checkout was not imported")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    batch_bytes = args.matrix_batch_mib << 20

    def make_workload():
        return dense(args.device, batch_bytes, args.compile_optimizer) if args.workload == "dense" else matrices(
            args.device, args.bucket_matrices, batch_bytes, args.compile_optimizer, args.cpu_workers,
            args.optimizer, args.gradient_residency, args.matrix_width, args.gradient_reduction_device)

    elapsed, warm_graphs = [], None
    with make_workload() as (engine, step):
        engine.executor.trace = False
        for index in range(args.warmup + args.samples):
            sync()
            start = time.perf_counter_ns()
            result = step()
            sync()
            stop = time.perf_counter_ns()
            if result.version != index + 1 or not math.isfinite(result.local_loss):
                raise RuntimeError("Nonfinite loss or incomplete optimizer update")
            if args.compile_optimizer and index + 1 == args.warmup:
                warm_graphs = compiled_graph_count()
            if index >= args.warmup:
                elapsed.append((stop - start) / 1e6)
        graph = next(reversed(engine._plan_cache.values())).template.graph
        optimizer_tasks = Counter(task.lane.value for key, task in graph.tasks.items()
                                  if any(part in key for part in ("/optimizer/", "/optimizer_task/", "/optimizer_work/")))
        record = {"source": source_metadata(root), "workload": args.workload, "device": args.device,
                  "platform": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__),
                  "cuda_version": torch.version.cuda,
                  "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
                  "cpu_threads": torch.get_num_threads(), "cpu_workers": args.cpu_workers,
                  "warmup": args.warmup, "matrix_batch_bytes": batch_bytes,
                  "optimizer_compile_backend": "inductor" if args.compile_optimizer else None,
                  "compiled_graphs_after_warmup": warm_graphs,
                  "compiled_graphs_at_end": compiled_graph_count() if args.compile_optimizer else None,
                  "host_slot_bytes": engine.required_staging_bytes(),
                  "state_sha256": state_digest(engine.store, args.save_state),
                  "parameters": len(engine.store.entries),
                  "parameter_elements": sum(e.backing.numel() for e in engine.store.entries.values()),
                  "buckets": len(engine.store.buckets), "logical_tasks": len(graph.tasks),
                  "optimizer_tasks_by_lane": dict(optimizer_tasks), "step_ms": summarize(elapsed),
                  "loss": result.local_loss, "version": result.version}
        if args.workload == "matrices":
            record["bucket_matrices"] = args.bucket_matrices
            record.update(matrix_width=args.matrix_width, optimizer=args.optimizer,
                          gradient_residency=args.gradient_residency,
                          gradient_reduction_device=args.gradient_reduction_device or args.gradient_residency)
    if args.verify_dispatch:
        record["diagnostic_dispatch"] = verify_dispatch(make_workload, args.compile_optimizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{args.workload} {record['step_ms']['median']:.3f} ms/step, {sum(optimizer_tasks.values())} optimizer tasks")


if __name__ == "__main__":
    main()
