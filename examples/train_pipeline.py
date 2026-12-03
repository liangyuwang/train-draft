"""Small, executable synchronous PP example in an EXISTING PyTorch environment.

CPU/Gloo: torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline --device cpu --verify
CUDA/NCCL: torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline --device cuda --verify

One rank owns one stage. For this demo each rank is a logical one-GPU node;
physical co-location is allowed. No model/download/dataset dependency is used.
"""
from __future__ import annotations

import argparse
import os
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--verify", action="store_true", help="Compare the first update against a serial CPU reference")
    args = parser.parse_args()
    if min(args.microbatches, args.steps, args.batch_size, args.width) <= 0 or args.learning_rate <= 0:
        parser.error("Sizes, steps, and learning rate must be positive")

    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups, prepare_nccl_environment
    from tierweave.core import ParallelMesh, SchedulingPolicy
    from tierweave.core import Lane, Task
    from tierweave.runtime import Executor
    from tierweave.training import PipelineGraphBuilder, StageCallbacks
    from tierweave.core import TensorSpec
    from tierweave.runtime import TorchBackend
    from tierweave.compiler import certify_rank_graph, describe_rank_graph

    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    else:
        device = torch.device("cpu")
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank, stages = dist.get_rank(), dist.get_world_size()
    mesh = ParallelMesh(nodes=stages, gpus_per_node=1, pp_degree=stages)
    groups = None
    control = None
    backend = None

    def make_stage(index):
        # Initialization takes place on CPU so the reference gets exactly the
        # same initial values. Adjacent boundaries deliberately differ in width.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000 + index)
            return torch.nn.Sequential(
                torch.nn.Linear(args.width + 4 * index, args.width + 4 * (index + 1)),
                torch.nn.Tanh(),
            )

    generator = torch.Generator().manual_seed(2026)
    cpu_inputs = [torch.randn(args.batch_size, args.width, generator=generator)
                  for _ in range(args.microbatches)]
    if device.type == "cuda":
        cpu_inputs = [value.pin_memory() for value in cpu_inputs]

    try:
        groups = ProcessGroups.create(mesh, backend="nccl" if device.type == "cuda" else "gloo")
        control = (dist.new_group(ranks=list(range(stages)), backend="gloo")
                   if device.type == "cuda" else dist.group.WORLD)
        module = make_stage(rank).to(device)
        optimizer = torch.optim.SGD(module.parameters(), lr=args.learning_rate)
        backend = TorchBackend(device)
        if device.type == "cuda":
            initialized = torch.cuda.Event()
            initialized.record(torch.cuda.current_stream(device))
            for lane in Lane:
                if lane not in {Lane.CPU, Lane.CPU_COMM}:
                    backend.stream(lane).wait_event(initialized)
        executor = Executor(backend)
        communicator = Communicator(groups)
        boundaries = tuple(TensorSpec((args.batch_size, args.width + 4 * (stage + 1)), "float32")
                           for stage in range(stages - 1))
        builder = PipelineGraphBuilder(mesh, rank, boundaries, communicator)
        saved = {}
        losses = []
        parameter_version = 0

        def forward(ctx, microbatch, value):
            if microbatch in saved:
                raise RuntimeError("Forward record was not released by the previous step")
            leaf = value.detach().requires_grad_(True)
            output = module(leaf)
            saved[microbatch] = (parameter_version, leaf, output)
            return output.detach()

        def backward(ctx, microbatch, gradient):
            version, leaf, output = saved.pop(microbatch)
            if version != parameter_version:
                raise RuntimeError("Parameters changed while a microbatch was in flight")
            output.backward(gradient)
            return leaf.grad.detach()

        def loss_gradient(ctx, microbatch, output):
            losses.append(output.square().mean().detach())
            # Average the loss over ALL local microbatches. There is one model
            # replica in this example, so no additional data-parallel divisor.
            return output * (2.0 / (output.numel() * args.microbatches))

        plan = builder.build(
            args.microbatches, StageCallbacks(forward, backward),
            input_fn=lambda mb: cpu_inputs[mb].to(device, non_blocking=device.type == "cuda"),
            loss_grad_fn=loss_gradient,
        )
        capabilities = [None] * stages
        dist.all_gather_object(capabilities, backend.communication_capability(groups), group=control)
        concurrent = all(capability.supported for capability in capabilities)
        backend.configure_communication(groups, concurrent=concurrent)
        plan.graph.communication_concurrency = concurrent
        plan.graph.scheduling = SchedulingPolicy(executor.capacities, executor.max_in_flight)
        descriptions = [None] * stages
        dist.all_gather_object(descriptions, describe_rank_graph(plan.graph), group=control)
        graph = certify_rank_graph(mesh, rank, plan.graph, dict(enumerate(descriptions)), plan.manifests)

        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            losses.clear()
            started = time.monotonic()
            result = executor.run(graph, outputs=(plan.completion_id,))
            if saved:
                raise RuntimeError("Pipeline completed with live forward records")
            # The completion task follows the world fence, so every old-version
            # forward/backward has finished. No optimizer runs within a stage
            # callback. Waiting this small step-level handle orders next-step
            # compute after the update; no global CUDA synchronize is needed.
            update = backend.submit(Task(f"step{step}.optimizer", Lane.AUX_COMPUTE,
                                         lambda ctx: optimizer.step()), {})
            update.wait()
            update.discard_value()
            parameter_version += 1
            elapsed = time.monotonic() - started
            if rank == stages - 1:
                print(f"step={step} version={parameter_version} loss={torch.stack(losses).mean().item():.6f} seconds={elapsed:.4f}", flush=True)
            if args.verify and step == 0:
                # An explicit diagnostic boundary, excluded from training timing.
                state = {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}
                collected = [None] * stages
                dist.all_gather_object(collected, state, group=control)
                verification_error = [None]
                if rank == 0:
                    try:
                        reference = torch.nn.Sequential(*(make_stage(index) for index in range(stages)))
                        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=args.learning_rate)
                        for value in cpu_inputs:
                            (reference(value.cpu()).square().mean() / args.microbatches).backward()
                        reference_optimizer.step()
                        for index, stage in enumerate(reference):
                            for name, expected in stage.state_dict().items():
                                torch.testing.assert_close(collected[index][name], expected, rtol=1e-4, atol=1e-5)
                        print("First PP update matches the serial reference", flush=True)
                    except Exception as exc:
                        verification_error[0] = f"{type(exc).__name__}: {exc}"
                dist.broadcast_object_list(verification_error, src=0, group=control)
                if verification_error[0] is not None:
                    raise RuntimeError(f"Serial reference verification failed: {verification_error[0]}")
    finally:
        if backend is not None:
            backend.close()
        if control is not None and control is not dist.group.WORLD:
            dist.destroy_process_group(control)
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
