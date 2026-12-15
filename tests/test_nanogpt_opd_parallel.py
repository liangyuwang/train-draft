"""Compare two on-policy OPD updates across role layouts with the dense eager objective."""
from datetime import timedelta
from functools import partial
import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.model.nanogpt import NanoGPTConfig
from tests.test_nanogpt_opd import DenseUpdateReference


def _check_student_export(rank, root):
    from examples.opd import train

    # Identical relative arguments can refer to different files on each rank.
    os.chdir(root / "teacher" if rank else root)
    output = root / "teacher" / "teacher.pt"
    initialize = partial(train.dist.init_process_group, rank=rank, world_size=2,
                         init_method=(root / "group").as_uri(), timeout=timedelta(seconds=20))
    with patch.dict(os.environ, WORLD_SIZE="2"), patch.object(train.dist, "init_process_group", initialize), \
            patch.object(train, "load_teacher", side_effect=AssertionError("Teacher load must not start")):
        args = train.parse_args(["--teacher-checkpoint", "teacher.pt", "--save-weights", str(output)])
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "save-weights"):
            train.run(args)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class ParallelOPDTests(DenseUpdateReference, unittest.TestCase):
    def setUp(self):
        import torch.distributed as dist
        if not dist.is_gloo_available():
            self.skipTest("requires Gloo")

    def test_export_protects_teacher_file_relative_to_the_teacher_rank(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "teacher" / "teacher.pt"
            source.parent.mkdir()
            source.write_bytes(b"teacher")
            mp.spawn(_check_student_export, args=(root,), nprocs=2)
            self.assertEqual(source.read_bytes(), b"teacher")

    def test_student_sampling_precision_tracks_training(self):
        from examples.opd.train import parse_args

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "roles.json"
            settings = {"training": {"dtype": "bfloat16"}, "opd": {"teacher_dtype": "float32"}}
            path.write_text(json.dumps(settings))
            argv = ["--config", str(path), "--teacher-checkpoint", "teacher.pt"]
            args = parse_args(argv)
            self.assertEqual((args.rollout_dtype, args.teacher_dtype), ("bfloat16", "float32"))
            settings["inference"] = {"dtype": "float32"}
            path.write_text(json.dumps(settings))
            with contextlib.redirect_stderr(io.StringIO()) as message, self.assertRaises(SystemExit):
                parse_args(argv)
            self.assertIn("inference.dtype to match training.dtype", message.getvalue())

    def test_colocated_tp_cp_offload_to_pipeline_rollout(self):
        ranks = list(range(4))
        student = NanoGPTConfig(n_layer=4, n_head=4, n_embd=8, vocab_size=17, block_size=6)
        self.compare_updates(world=4, student_config=student, prompt_length=5, response_length=2,
            roles={
                "training": {"parallel": {"tp": 2, "cp": 2}, "microbatches": 2,
                             "offload": ["weight", "grad", "master_weight", "optim_state"]},
                "inference": {"parallel": {"pp": 4}},
                "opd": {"placement": {"trainer_ranks": ranks, "rollout_ranks": ranks, "teacher_ranks": ranks},
                        "teacher_parallel": {"dp": 2, "tp": 2}},
            })

    def test_disjoint_pipeline_training_with_remote_rollout(self):
        student = NanoGPTConfig(n_layer=4, n_head=2, n_embd=8, vocab_size=17, block_size=6, tie_weights=False)
        self.compare_updates(world=3, student_config=student, batch_size=4, roles={
            "training": {"parallel": {"pp": 2, "virtual_chunks": 2}, "microbatches": 2},
            "inference": {"parallel": {}},
            "opd": {"placement": {"trainer_ranks": [0, 1], "rollout_ranks": [2], "teacher_ranks": [1, 2]},
                    "teacher_parallel": {"pp": 2}},
        })

    def test_moe_dp_sp_ep_and_replicated_sampling(self):
        ranks = list(range(4))
        model = NanoGPTConfig(n_layer=1, n_head=2, n_embd=8, vocab_size=17, block_size=6, num_experts=4, top_k=2)
        self.compare_updates(world=4, student_config=model, teacher_config=model, batch_size=5,
            prompt_length=3, response_length=4, roles={
                "training": {"parallel": {"dp": 2, "tp": 2, "ep": 2, "sequence_parallel": True},
                             "microbatches": 2, "block_offload": {"blocks.0": ["weight", "master_weight", "optim_state"]}},
                "inference": {"parallel": {"dp": 2, "tp": 2, "ep": 2}},
                "opd": {"placement": {"trainer_ranks": ranks, "rollout_ranks": ranks, "teacher_ranks": ranks},
                        "teacher_parallel": {"dp": 2, "ep": 2}},
            })

    def test_disjoint_sampling_with_spare_replica_and_nonzero_trainer(self):
        self.compare_updates(world=3, batch_size=1, roles={
            "training": {"offload": ["weight", "master_weight", "optim_state"]},
            "inference": {"parallel": {"dp": 2}},
            "opd": {"placement": {"trainer_ranks": [2], "rollout_ranks": [0, 1], "teacher_ranks": [0, 2]},
                    "teacher_parallel": {"tp": 2}},
        })
