"""Compare a TP4 × CP2 training session with full-sequence eager autograd."""
from collections import defaultdict
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def _assemble(name, parts):
    """Rebuild the global tensor. Check replicated regions before overwriting them."""
    import torch

    shape = parts[0][0].global_shape
    result, filled = torch.empty(shape), torch.zeros(shape, dtype=torch.bool)
    for desc, value in parts:
        if desc.axis is None:
            regions = [(result, filled, value)]
        else:
            regions = []
            start = 0
            for lo, hi in desc.ranges:
                n = hi - lo
                regions.append((result.narrow(desc.axis, lo, n), filled.narrow(desc.axis, lo, n),
                                value.narrow(desc.axis, start, n)))
                start += n
            assert start == value.size(desc.axis), name
        for region, mask, actual in regions:
            torch.testing.assert_close(region[mask], actual[mask], rtol=0, atol=0, msg=name)
            region.copy_(actual)
            mask.fill_(True)
    assert filled.all(), f"Missing global elements for {name}"
    return result


def _worker(rank, rendezvous, device_type):
    import torch
    import torch.distributed as dist
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from examples.training.distribution import training_topology
    from examples.training.session import causal_loss_sum, make_session
    from examples.training.train import parse_args
    from tierweave.runtime import Communicator, ProcessGroups, prepare_nccl_environment
    from tierweave.training import Microbatch

    torch.set_num_threads(1)
    _, options, config = parse_args([
        "--tp", "4", "--cp", "2", "--n-head", "4", "--n-embd", "16", "--n-layer", "1", "--block-size", "6",
        "--vocab-size", "17", "--bias", "--tie-weights", "--steps", "2", "--microbatches", "2", "--batch-size", "2",
        "--beta1", "0", "--grad-clip", "0", "--offload", "weight", "master_weight", "optim_state", "grad",
    ])
    model = NanoGPTConfig(**options)
    tp, cp = config.parallel.tp, config.parallel.cp
    world = tp * cp
    device = torch.device("cpu" if device_type == "cpu" else f"cuda:{rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        prepare_nccl_environment()
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous, timeout=timedelta(seconds=90))
    groups = data_group = None
    try:
        if device.type == "cuda":
            data_group = dist.new_group(backend="nccl")
        groups = ProcessGroups.create(training_topology(config.parallel), backend="nccl" if data_group else "gloo",
                                      parent_group=data_group)
        # The default Gloo world carries setup metadata even with a separate NCCL parent.
        with make_session(model, config, device=device, rank=rank, world_size=world,
                          communicator=Communicator(groups)) as session:
            if rank == 0:
                torch.manual_seed(config.seed)
                dense = build_model(model).to(device)
                dense.tie_weights()
                assert dense.embedding.token.weight is dense.head.projection.weight
                parameters = dict(dense.named_parameters())
                optimizer = torch.optim.AdamW([
                    {"params": [p], "weight_decay": config.weight_decay if p.ndim >= 2 else 0}
                    for p in parameters.values()], lr=config.learning_rate, betas=(config.beta1, config.beta2))
            rng = torch.Generator().manual_seed(314)
            scale = 1 / (config.batch_size * model.block_size * config.microbatches)
            for step in range(config.steps):
                batches = []
                if rank == 0:
                    optimizer.zero_grad(set_to_none=True)
                    full_loss = torch.zeros((), device=device)
                for _ in range(config.microbatches):
                    x, y = torch.randint(model.vocab_size, (2, config.batch_size, model.block_size), generator=rng)
                    if rank == 0:
                        loss = scale * causal_loss_sum(dense(x.to(device)), y.to(device))
                        loss.backward()
                        full_loss += loss.detach()
                    local_x, local_y = session.local_batch(x, y)
                    torch.testing.assert_close(local_x, x.chunk(cp, dim=1)[rank // tp])
                    torch.testing.assert_close(local_y, y.chunk(cp, dim=1)[rank // tp])
                    batches.append(Microbatch(local_x.to(device), local_y.to(device)))
                if rank == 0:
                    optimizer.step()
                state = session.engine.train_step(batches, session.loss_fn, loss_scale=scale, control_group=dist.group.WORLD)
                assert state.version == step + 1 and session.loss_replication == tp
                loss = torch.tensor(state.local_loss / tp)
                dist.all_reduce(loss)
                session.store.weights.materialize_backing()
                local = []
                for key, entry in session.store.entries.items():
                    desc = session.parameter_shards[key]
                    # With beta1=0 the owner's committed first moment is exactly
                    # the gradient AdamW consumed after reduction and accumulation.
                    grad = entry.optimizer_state.get("first_moment")
                    if grad is not None:
                        assert entry.optimizer_step == step + 1
                    local.append((desc, entry.backing.detach().cpu(), None if grad is None else grad.detach().cpu()))
                    if ".attention.qkv." in desc.key:
                        assert desc.axis == 0 and len(desc.ranges) == 3, desc
                    elif desc.key.endswith((".attention.projection.weight", ".mlp.down.weight")):
                        assert desc.axis == 1 and len(desc.ranges) == 1, desc
                    elif ".mlp.up." in desc.key:
                        assert desc.axis == 0 and len(desc.ranges) == 1, desc
                    else:
                        assert desc.axis is None, desc
                packets = [None] * world if rank == 0 else None
                dist.gather_object(local, packets, dst=0)
                if rank == 0:
                    full_loss = full_loss.cpu()
                    torch.testing.assert_close(loss, full_loss, rtol=1e-6, atol=1e-6)
                    max_grad_error = max_weight_error = 0.
                    weights, grads = defaultdict(list), defaultdict(list)
                    for packet in packets:
                        for desc, weight, grad in packet:
                            weights[desc.key].append((desc, weight))
                            if grad is not None:
                                grads[desc.key].append((desc, grad))
                    assert weights.keys() == grads.keys() == parameters.keys()
                    for name, param in parameters.items():
                        grad, weight = _assemble(name, grads[name]), _assemble(name, weights[name])
                        ref_grad, ref_weight = param.grad.detach().cpu(), param.detach().cpu()
                        torch.testing.assert_close(grad, ref_grad, rtol=2e-4, atol=2e-7,
                                                   msg=lambda m: f"step {step + 1}, gradient {name}: {m}")
                        torch.testing.assert_close(weight, ref_weight, rtol=2e-4, atol=3e-6,
                                                   msg=lambda m: f"step {step + 1}, weight {name}: {m}")
                        max_grad_error = max(max_grad_error, (grad - ref_grad).abs().max().item())
                        max_weight_error = max(max_weight_error, (weight - ref_weight).abs().max().item())
                    if os.environ.get("TIERWEAVE_REPORT_NUMERICS"):
                        print(f"device={device_type} step={step + 1} max_abs_gradient={max_grad_error:.9g} "
                              f"max_abs_weight={max_weight_error:.9g} abs_loss={abs(loss - full_loss).item():.9g}",
                              flush=True)
    finally:
        if groups is not None:
            groups.close()
        if data_group is not None:
            dist.destroy_process_group(data_group)
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required")
class JointTensorContextTrainingTests(unittest.TestCase):
    def run_mesh(self, device_type):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_gloo_available():
            self.skipTest("Gloo is required")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "group").as_uri(), device_type), nprocs=8)

    def test_reconstructed_optimizer_gradients_and_weights_match_dense(self):
        self.run_mesh("cpu")

    def test_eight_gpus_match_single_gpu(self):
        import torch
        import torch.distributed as dist

        if not dist.is_nccl_available() or torch.cuda.device_count() < 8:
            self.skipTest("Eight visible CUDA devices and NCCL are required")
        self.run_mesh("cuda")
