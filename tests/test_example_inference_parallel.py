"""Verify example replica layouts, checkpoint binding and process-routed CLI generation."""
from dataclasses import asdict, replace
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from examples.model.nanogpt import NanoGPTConfig
from examples.parallel import ParallelConfig


def _worker(rank, directory):
    import torch
    import torch.distributed as dist
    from examples.inference.parallel import replica_adapter, replica_target
    from examples.model.nanogpt import build_model
    from tierweave.inference import InferenceEngine, WeightSource

    torch.set_num_threads(1)
    config = NanoGPTConfig(vocab_size=9, block_size=8, n_layer=2, n_head=2, n_embd=8)
    dist.init_process_group("gloo", rank=rank, world_size=3, init_method=(Path(directory) / "group").as_uri(),
                            timeout=timedelta(seconds=30))
    try:
        ranks = (1, 2)
        handle = dist.new_group(list(ranks))
        if rank == 0:
            return
        for layout, model_config in (
                (ParallelConfig(tp=2), config), (ParallelConfig(pp=2), config),
                (ParallelConfig(ep=2), replace(config, num_experts=4, top_k=2)),
                (ParallelConfig(tp=2, ep=2), replace(config, num_experts=4, top_k=2))):
            torch.manual_seed(17)
            reference = build_model(model_config).eval()
            adapter = replica_adapter(model_config, layout, ranks=ranks, process_group=handle)
            target = replica_target(adapter, model_config, device="cpu")
            source = WeightSource.from_full(dict(reference.named_parameters()))
            with InferenceEngine(adapter, weight_values=source, target_layout=target.layout,
                                 num_pages=4, page_size=2) as engine:
                inputs = torch.tensor([[1, 3, 2]])
                with torch.no_grad():
                    expected = reference(inputs)
                engine.create("request")
                torch.testing.assert_close(engine.prefill(("request",), inputs[:, :2]), expected[:, :2])
                torch.testing.assert_close(engine.decode(("request",), inputs[:, 2:]), expected[:, 2:])
                if layout.tp == 2:
                    assert adapter.cache_specs[0].num_heads == 1
                if layout.pp == 2:
                    assert len(adapter.cache_specs) == 1 and adapter.parallel.pipeline.stage == rank - 1
                if layout.ep == 2:
                    assert len(adapter.module.blocks[0].mlp.experts) == 2
    finally:
        dist.destroy_process_group()


def _http_smoke(directory):
    from http.client import HTTPConnection
    from threading import Thread
    from unittest.mock import patch
    from examples.inference import serve
    from tierweave.inference import InferenceServing

    path = Path(directory)
    original_submit, original_server = InferenceServing.submit, serve.make_server

    def submit(self, *args, **kwargs):
        (path / f"served-{os.environ['RANK']}").touch()
        return original_submit(self, *args, **kwargs)

    def server(*args, **kwargs):
        http = original_server(*args, **kwargs)
        serve_forever = http.serve_forever

        def exercise():
            thread = Thread(target=serve_forever)
            thread.start()
            try:
                for prompt in ("ab", "cd"):
                    client = HTTPConnection("127.0.0.1", http.server_port, timeout=15)
                    try:
                        body = dict(model="nanogpt", messages=[dict(role="user", content=prompt)], max_tokens=2)
                        client.request("POST", "/v1/chat/completions", json.dumps(body))
                        response = client.getresponse()
                        result = json.loads(response.read())
                        assert response.status == 200 and result["usage"]["completion_tokens"] == 2, result
                    finally:
                        client.close()
            finally:
                http.shutdown()
                thread.join()

        http.serve_forever = exercise
        return http

    with patch.object(InferenceServing, "submit", submit), patch.object(serve, "make_server", server):
        serve.main(["--port", "0", "--checkpoint", str(path / "model.pt"), "--model-config", str(path / "model.json"),
                    "--tokenizer", "character", "--meta", str(path / "meta.json"), "--config", str(path / "settings.json")])


def _bad_input(directory):
    from examples.inference.generate import main

    path = Path(directory)
    # One rank's local filesystem is missing its checkpoint. Both ranks must leave startup together.
    checkpoint = "missing.pt" if os.environ["RANK"] == "0" else "model.pt"
    try:
        main(["--config", str(path / "settings.json"), "--model-config", str(path / "model.json"),
              "--tokenizer", "character", "--meta", str(path / "meta.json"), "--checkpoint", str(path / checkpoint)])
    except ValueError as exc:
        assert "rank 0: FileNotFoundError" in str(exc), str(exc)
    else:
        raise AssertionError("A rank-local checkpoint failure was ignored")


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class ExampleInferenceParallelTests(unittest.TestCase):
    def test_tp_ep_joint_tp_ep_and_pp_on_nonzero_subgroup_match_dense(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, args=(directory,), nprocs=3, join=True)

    def test_invalid_inference_layouts(self):
        from examples.inference.parallel import validate_inference_parallel
        config = NanoGPTConfig(vocab_size=9, n_layer=2, n_head=2, n_embd=8)
        for fields in ({"cp": 2}, {"tp": 2, "sequence_parallel": True}, {"virtual_chunks": 2},
                       {"pp": 2, "tp": 2}, {"ep": 2}, {"tp": 3}, {"pp": 3}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_inference_parallel(ParallelConfig(**fields), config)

    def test_cli_overrides_only_its_inference_role(self):
        import argparse
        from examples.inference.launch import parse_runtime

        with TemporaryDirectory() as directory:
            path = Path(directory, "config.json")
            path.write_text(json.dumps({"training": {"parallel": {"dp": 8}},
                                       "inference": {"parallel": {"dp": 2}, "num_pages": 24, "dtype": "bfloat16"}}))
            args = parse_runtime(argparse.ArgumentParser(), ["--config", str(path), "--num-pages", "8"])
            self.assertEqual((args.parallel.dp, args.num_pages, args.dtype), (2, 8, "bfloat16"))

    def test_generate_routes_two_sessions_to_independent_dp_replicas(self):
        import torch
        import torch.distributed as dist
        from examples.model.nanogpt import build_model
        if not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config = NanoGPTConfig(vocab_size=8, block_size=12, n_layer=2, n_head=2, n_embd=8)
            torch.manual_seed(34)
            model = build_model(config).eval()
            torch.save({k: v.detach() for k, v in model.named_parameters()}, path / "model.pt")
            (path / "model.json").write_text(json.dumps(asdict(config)))
            (path / "meta.json").write_text(json.dumps(dict(tokenizer="character", chars=list("abcdef"), vocab_size=6)))
            shared = ["--checkpoint", str(path / "model.pt"), "--model-config", str(path / "model.json"),
                      "--tokenizer", "character", "--meta", str(path / "meta.json"), "--prompt", "ab",
                      "--prompt", "cd", "--append", "e", "--temperature", "0", "--max-new-tokens", "2"]
            (path / "settings.json").write_text(json.dumps({"inference": {"parallel": {"dp": 2}}}))
            env = dict(os.environ, OMP_NUM_THREADS="1")
            for parallel in (False, True):
                prefix = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"] if parallel else []
                tail = ["--config", str(path / "settings.json")] if parallel else []
                run = subprocess.run([sys.executable, "-B", *prefix, "-m", "examples.inference.generate", *shared, *tail],
                                     capture_output=True, text=True, timeout=75, env=env)
                self.assertEqual(run.returncode, 0, run.stderr)
                rows = [json.loads(x) for x in run.stdout.splitlines() if x.startswith("{")]
                tokens = [(r["turn"], r["prompt_index"], r["completion"]) for r in rows]
                if parallel:
                    self.assertEqual(tokens, baseline)
                else:
                    self.assertEqual(len(tokens), 4)
                    baseline = tokens
            # Exercise the same rank-zero HTTP entry point and verify *both* remote/local workers actually ran.
            root = Path(__file__).resolve().parents[1]
            http = subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                                   "--nproc-per-node=2", __file__, "--http", directory], timeout=75,
                                  env=dict(env, PYTHONPATH=str(root)), capture_output=True, text=True)
            self.assertEqual(http.returncode, 0, http.stderr)
            self.assertEqual(sorted(p.name for p in path.glob("served-*")), ["served-0", "served-1"])
            admission = subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                                        "--nproc-per-node=2", __file__, "--bad-input", directory], timeout=30,
                                       env=dict(env, PYTHONPATH=str(root)), capture_output=True, text=True)
            self.assertEqual(admission.returncode, 0, admission.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--http"]:
        _http_smoke(sys.argv[2])
    elif sys.argv[1:2] == ["--bad-input"]:
        _bad_input(sys.argv[2])
    else:
        unittest.main()
