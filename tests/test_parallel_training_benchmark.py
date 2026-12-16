"""Check the same global nanoGPT update through the manifest and group runner."""
from contextlib import closing
from datetime import timedelta
import importlib.util
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import parallel_training
from examples.model.nanogpt import NanoGPTConfig
from examples.parallel import ParallelConfig
from examples.training.config import TrainConfig
from examples.training.distribution import training_topology
from examples.training.session import causal_loss_sum, make_session
from tierweave.benchmarking import BenchmarkRegistry, run_benchmark, run_manifest


_MANIFEST = Path(__file__).resolve().parents[1] / "examples/benchmarking/parallel_training.json"


def _registry():
    registry = BenchmarkRegistry()
    parallel_training.register_parallel_training(registry)
    return registry


def _check_dp_placement(test, rank, shard_size, offload):
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import Microbatch

    parallel = ParallelConfig(dp=2)
    model = NanoGPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=8)
    config = TrainConfig(parallel=parallel, optimizer_shard_size=shard_size,
                         batch_size=1, microbatches=1, offload=offload)
    tokens = torch.arange(8).reshape(1, 8) + rank
    decayed = {"embedding.token.weight", "embedding.position.weight",
               "blocks.0.attention.qkv.weight", "blocks.0.attention.projection.weight",
               "blocks.0.mlp.up.weight", "blocks.0.mlp.down.weight"}
    # Two embeddings, QKV and projection, two MLP matrices and three norm scales.
    payload = 4 * ((17 + 8) * 8 + (4 + 8) * 8 * 8 + 3 * 8)
    # One bucket fits this model. Singleton groups replicate all AdamW fields.
    owns = rank == 0 or shard_size == 1
    inherited = offload is None
    with closing(ProcessGroups.create(training_topology(parallel), backend="gloo", warmup=False)) as groups:
        with make_session(model, config, rank=rank, world_size=2, communicator=Communicator(groups),
                          control_group=dist.group.WORLD) as session:
            store = session.store
            step = session.engine.train_step((Microbatch(tokens, tokens + 1),), causal_loss_sum,
                                             loss_scale=1 / 16, control_group=dist.group.WORLD)
            # CPU simulates both tiers. Count actual arenas once, then
            # distinguish host placement from physical CPU allocation.
            host_arenas = sum(store.arenas[b.id].nbytes for b in store.layout_plan.buffers_for_rank(rank)
                              if b.location == "cpu")
            cpu_arenas = sum(t.nbytes for t in store.arenas.values() if t.device.type == "cpu")
            test.assertEqual(cpu_arenas, payload * (6 if owns else 3))
            test.assertEqual(host_arenas, payload * (4 if owns and inherited else 1))
            test.assertEqual(store.entries.keys(), decayed | {"head.norm.weight", "blocks.0.attention_norm.weight",
                                                              "blocks.0.mlp_norm.weight"})
            for key, entry in store.entries.items():
                recipe = entry.spec.optimizer
                test.assertEqual((recipe.kind, recipe.weight_decay), ("adamw", .1 if key in decayed else 0.), key)
                test.assertEqual(entry.master is not None, owns)
                test.assertEqual(set(entry.optimizer_state), {"first_moment", "second_moment"} if owns else set())
                test.assertEqual(entry.gpu_version, 1)
                test.assertEqual(entry.weight.backing_version, 1 if inherited else 0)
            tasks = [span.task_id for span in step.execution.spans if "/publish/" in span.task_id]
            test.assertEqual(any(t.endswith("/device") for t in tasks), not inherited)
            test.assertEqual(any(t.endswith("/load") for t in tasks), inherited)
            test.assertEqual(any(t.endswith("/broadcast") for t in tasks), shard_size is None)
            test.assertEqual(store.pool.peak_bytes, payload if inherited else 0)
            test.assertEqual(store.pool.used_bytes, 0)
            # A device publication can leave the CPU backing one version behind.
            return {key: (entry.gpu_weight.clone(), entry.master.clone() if owns else None,
                          {name: value.clone() for name, value in entry.optimizer_state.items()})
                    for key, entry in store.entries.items()}


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    test = unittest.TestCase()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        with torch.inference_mode(), torch.autocast("cpu"):
            suite = run_manifest(_MANIFEST, registry=_registry(), warmup=0, repeats=2, verify_timed=True)
        for report in suite.reports:
            test.assertEqual([r.status for r in report.results], ["reference", "passed", "passed"],
                             [(r.candidate, r.reason) for r in report.results])
            test.assertEqual(report.conditions["sample_duration"], "maximum across group ranks")
            test.assertEqual(report.performance_baseline, "torch_adamw")
            test.assertEqual(len(report.results[-1].seconds), 2)
            test.assertEqual({check.name for check in report.results[-1].checks},
                             {"loss", "weight", "master", "first_moment", "second_moment"})
        test.assertTrue(suite.passed)
        test.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        test.assertEqual(python_rng, random.getstate())
        for shard_size in (None, 1):
            inherited = _check_dp_placement(test, rank, shard_size, None)
            device = _check_dp_placement(test, rank, shard_size, [])
            torch.testing.assert_close(device, inherited)
        published = parallel_training._published

        def corrupt(*args):
            values = published(*args)
            if rank:
                values["second_moment"][0] += 1
            return values

        with patch.object(parallel_training, "_published", corrupt):
            case = parallel_training.parallel_training_case(optimizer_shard_size=1)
            report = run_benchmark(case, ["torch_adamw", "tierweave"], warmup=0, repeats=1)
        result = report.results[-1]
        test.assertEqual(result.status, "mismatch")
        test.assertEqual(result.metadata["failed_ranks"], [1])
        test.assertEqual([c.name for c in result.checks if not c.passed], ["second_moment"])
        case = parallel_training.parallel_training_case(dp=4)
        report = run_benchmark(case, ["torch_adamw", "tierweave"], warmup=0, repeats=1)
        test.assertEqual([r.status for r in report.results], ["not_applicable", "not_run", "not_run"])
        dist.barrier()
    finally:
        dist.destroy_process_group()


class ParallelTrainingBenchmarkTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_session_assignments_are_independent_of_the_dense_reference(self):
        import torch

        # Both sides of the numerical comparison use optimizer_configs. Check
        # the installed recipes against explicit names, including the router.
        model = NanoGPTConfig(vocab_size=17, block_size=8, n_layer=1, n_head=2, n_embd=8,
                              num_experts=2, bias=True)
        matrices = ("blocks.0.attention.qkv.weight", "blocks.0.attention.projection.weight",
                    "blocks.0.mlp.router.weight", "blocks.0.mlp.experts.0.up.weight",
                    "blocks.0.mlp.experts.0.down.weight", "blocks.0.mlp.experts.1.up.weight",
                    "blocks.0.mlp.experts.1.down.weight")
        scales = ("head.norm.weight", "blocks.0.attention_norm.weight", "blocks.0.mlp_norm.weight")
        biases = tuple(key.removesuffix("weight") + "bias" for key in matrices if key != "blocks.0.mlp.router.weight")
        self.addCleanup(random.setstate, random.getstate())
        for kind in ("adamw", "muon"):
            config = TrainConfig(optimizer=kind, weight_decay=.03)
            expected = {**dict.fromkeys(("embedding.token.weight", "embedding.position.weight"), ("adamw", .03)),
                        **dict.fromkeys(matrices, (kind, .03)), **dict.fromkeys(scales + biases, ("adamw", 0.))}
            with self.subTest(kind=kind), torch.random.fork_rng(devices=[]), make_session(model, config) as session:
                store = session.store
                recipes = {key: entry.spec.optimizer for key, entry in store.entries.items()}
                self.assertEqual({k: (v.kind, v.weight_decay) for k, v in recipes.items()}, expected)
                for recipe in recipes.values():
                    self.assertEqual(dict(recipe.bindings), {"lr": "optimizer.lr"})
                if kind == "adamw":
                    self.assertIsNone(store.optimizer_plan)
                    continue
                tasks = store.optimizer_plan.tasks
                self.assertEqual(len(tasks), 2)
                self.assertEqual({t.unit_key: (t.unit_layout.signature, t.math_plan.parameter_shape) for t in tasks},
                                 {"blocks.0.attention.qkv.weight": ((0, 4), (6, 4, 8)),
                                  "blocks.0.attention.projection.weight": ((1, 4), (2, 8, 4))})
                managed = {task.unit_key for task in tasks}
                for key in matrices:
                    self.assertEqual(set(store.entries[key].optimizer_state), set() if key in managed else {"momentum"})
                for task in tasks:
                    self.assertEqual(task.optimizer, recipes[task.unit_key])
                    self.assertEqual(set(store.optimizer_unit_states[task.id].states), {"momentum"})

    def test_manifest_validation_needs_no_runtime(self):
        registry = _registry()
        self.assertEqual(registry.distributed_workloads, {"training.nanogpt.parallel"})
        with patch.object(parallel_training, "make_session", side_effect=AssertionError):
            self.assertTrue(registry.resolve(_MANIFEST, name="training_tp_sp",
                                            overrides={"parameters": {"cp": 2, "num_layers": 2}}))
            for bad in ({"global_batch_size": 3}, {"microbatches": 0}, {"tp": True}, {"dp": 0},
                        {"sequence_parallel": True}, {"ep": 2}, {"optimizer_shard_size": 3},
                        {"tp": 2, "ep": 2, "num_experts": 4}, {"cp": 3}, {"tp": 3, "num_heads": 2}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    registry.resolve(_MANIFEST, name="training_dp", overrides={"parameters": bad})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_parallel_steps_reset_ownership_and_failure_reporting(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "group").as_uri(),), nprocs=2)
