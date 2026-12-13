"""Native EP cached inference, replicated-token TP composition and serving."""
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def _reference_moe(config, *, num_experts=4, top_k=2):
    import torch
    from torch import nn
    from tierweave.modeling.gpt.components.ffn.dense import gelu_mlp

    class ReferenceMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): gelu_mlp(config) for index in range(num_experts)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            selected, indices = self.router(flat).float().topk(top_k, dim=-1)
            gates = selected.softmax(dim=-1).to(flat.dtype)
            output = torch.zeros_like(flat)
            for index, expert in self.experts.items():
                weight = ((indices == int(index)).to(gates.dtype) * gates).sum(dim=-1)
                output += expert(flat) * weight[:, None]
            return output.reshape(hidden.shape)

    return ReferenceMoE()


def _models(group, handle, *, tp=False, num_experts=4):
    import torch
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.modeling.gpt import GPTConfig, GPTComponents, build_gpt
    from tierweave.modeling.gpt.components.attention.softmax import build_tensor_parallel_attention
    from tierweave.modeling.gpt.components.ffn.moe import build_replicated_expert_parallel_moe

    config = GPTConfig(vocab_size=23, max_seq_len=48, hidden_size=8, num_heads=4,
                       num_layers=2, intermediate_size=16, bias=True)
    torch.manual_seed(77)
    reference = build_gpt(config, GPTComponents(mlp=partial(_reference_moe, num_experts=num_experts))).eval()
    attention = (partial(build_tensor_parallel_attention, group=group, process_group=handle,
                         sequence_parallel=False) if tp else "sdpa")
    model = build_gpt(config, GPTComponents(attention=attention, mlp=partial(
        build_replicated_expert_parallel_moe, group=group, process_group=handle,
        num_experts=num_experts))).eval()
    source = dict(reference.named_parameters())
    declarations = collect_parameter_sharding(model)
    values = {}
    for name, value in model.named_parameters():
        original = source[name].detach()
        if name in declarations and declarations[name][1].axis is not None:
            shard = declarations[name][1]
            original = torch.cat([original.narrow(shard.axis, start, stop - start)
                                  for start, stop in shard.ranges], dim=shard.axis)
        assert original.shape == value.shape
        values[name] = original.clone()
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    return reference, model, values


def _equivalence(group, handle, rank):
    import torch
    import torch.distributed as dist
    from tierweave.inference import WeightSource, InferenceEngine, gpt_adapter
    from tests.test_inference_tp import _expect_rejected, _reference

    for tp in (False, True):
        reference, model, values = _models(group, handle, tp=tp)
        routed = []
        for block in model.blocks:
            block.mlp.router.register_forward_pre_hook(lambda module, args: routed.append(args[0].shape[0]))
        adapter = gpt_adapter(model)
        assert adapter.parallel.schema is not None
        assert sum(p.numel() for p in model.parameters()) < sum(p.numel() for p in reference.parameters())
        if tp:
            values = WeightSource.from_full(dict(reference.named_parameters()))
        with InferenceEngine(adapter, weight_values=values, num_pages=32, page_size=2,
                             max_batch_size=3) as engine:
            histories = {"one": [], "two": []}
            for key in histories:
                engine.create(key)

            def append(ids, rows, *, decode=False):
                routed.clear()
                tokens = torch.tensor(rows, dtype=torch.long)
                actual = (engine.decode if decode else engine.prefill)(ids, tokens)
                expected = []
                for key, row in zip(ids, rows):
                    histories[key].extend(row)
                    expected.append(_reference(reference, histories[key], len(row)))
                torch.testing.assert_close(actual, torch.cat(expected), rtol=4e-5, atol=4e-6)
                count = tokens.numel()
                capacity = (count + group.size - 1) // group.size
                expected_rows = max(0, min(capacity, count - rank * capacity))
                assert routed == [expected_rows] * model.config.num_layers, (rank, routed, expected_rows)
                assert all(entry.active_leases == 0 for entry in engine.weights.entries.values())

            append(("one",), [[1, 2, 3]])
            append(("one",), [[4, 5]])
            # One token leaves rank one with zero owned rows. Both ranks still
            # serve their local experts; token dispatch must not be duplicated.
            append(("one",), [[6]], decode=True)
            append(("two",), [[7]])
            append(("one", "two"), [[8], [9]], decode=True)
            append(("one", "two"), [[10, 11], [12, 13]])
            with ExitStack() as stack:
                for name in ("named_modules", "named_parameters"):
                    stack.enter_context(patch.object(model, name, side_effect=AssertionError("Warm discovery")))
                stack.enter_context(patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm groups")))
                append(("one",), [[14]], decode=True)

            pages, length = engine.cache.used_pages, engine.cache.length("one")
            expert = model.blocks[0].mlp
            saved = expert.parallel_expert_paths
            if rank == 0:
                expert.parallel_expert_paths = ()
            try:
                _expect_rejected(lambda: engine.decode(("one",), torch.tensor([[15]])))
            finally:
                expert.parallel_expert_paths = saved
            assert engine.cache.used_pages == pages and engine.cache.length("one") == length
            append(("one",), [[15]], decode=True)
            for key in histories:
                engine.release(key)
            assert engine.cache.used_pages == 0
        assert all(torch.count_nonzero(value).item() == 0 for value in model.parameters())

    # Unequal expert counts cannot bypass setup agreement through local schema
    # normalization; each local checkpoint itself is otherwise valid.
    _, model, values = _models(group, handle, num_experts=4 if rank == 0 else 6)
    _expect_rejected(lambda: InferenceEngine(gpt_adapter(model), weight_values=values))

    from tierweave.modeling.gpt import GPTComponents, build_gpt
    from tierweave.modeling.gpt.components.ffn.moe import build_expert_parallel_moe

    independent = build_gpt(model.config, GPTComponents(mlp=partial(
        build_expert_parallel_moe, group=group, process_group=handle, num_experts=4))).eval()
    try:
        gpt_adapter(independent)
    except ValueError as error:
        assert "replicated tokens" in str(error)
    else:
        raise AssertionError("Independent-token EP was admitted for replicated-token cached inference")
    for training in (False, True):
        model.blocks[0].mlp.train(training)
        with torch.set_grad_enabled(not training):
            try:
                model.blocks[0].mlp(torch.zeros(1, 1, model.config.hidden_size))
            except ValueError as error:
                assert "eval and disabled gradients" in str(error)
            else:
                raise AssertionError("Forward-only EP accepted a training/gradient invocation")


def _serving(group, handle, store, rank):
    import torch
    from tierweave.inference import InferenceEngine, InferenceServing, SamplingParams, gpt_adapter, run_serving_worker

    reference, model, values = _models(group, handle, tp=True)
    engine = InferenceEngine(gpt_adapter(model), weight_values=values, num_pages=64, page_size=2,
                             max_batch_size=3)
    if rank:
        run_serving_worker(engine, control_store=store)
    else:
        history = []

        def expected(prompt, count):
            history.extend(prompt)
            generated = []
            with torch.inference_mode():
                for _ in range(count):
                    token = int(reference(torch.tensor([history]))[0, -1].argmax())
                    generated.append(token)
                    history.append(token)
            return tuple(generated)

        with InferenceServing(engine, control_store=store, prefill_chunk_size=2, token_budget=6) as service:
            session = service.create_session("agent")
            params = SamplingParams(max_new_tokens=3)
            first = service.submit([1, 2, 3], params, session_id=session)
            actual = tuple(event.token_id for event in first.stream(timeout=10))
            assert actual == expected([1, 2, 3], 3)
            first.retired.result(10)
            continued = service.generate([4, 5], params, session_id=session, timeout=10)
            assert continued.token_ids == expected([4, 5], 3)
            pending = [service.submit(prompt, SamplingParams(max_new_tokens=2))
                       for prompt in ([6, 7], [8])]
            for job in pending:
                assert len(job.result(10).token_ids) == 2
                job.retired.result(10)
            job = service.submit([1], SamplingParams(max_new_tokens=20))
            job.cancel()
            job.retired.result(10)
            service.release_session(session, timeout=10)
    assert engine.cache.used_pages == 0
    engine.close()


def _worker(rank, path, mode):
    import torch
    import torch.distributed as dist
    from tierweave.core.communication import GroupSpec

    torch.set_num_threads(1)
    store = dist.FileStore(path, 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = GroupSpec("replica", "module", (0, 1))
        if mode == "serving":
            _serving(group, dist.group.WORLD, store, rank)
        else:
            _equivalence(group, dist.group.WORLD, rank)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class InferenceExpertParallelTests(unittest.TestCase):
    def test_parallel_admission_requires_declared_communication_for_both_phases(self):
        from dataclasses import replace
        from tierweave.core.communication import GroupSpec
        from tierweave.core.parameter_sharding import (
            ParameterShard, ParameterShardingContract, declare_parameter_sharding,
        )
        from tierweave.inference import gpt_adapter
        from tierweave.modeling.gpt import (
            ComponentCommunication, GPTConfig, GPTComponents, bind_component_contract,
            build_gpt, get_component_info, register_component,
        )
        from tierweave.modeling.gpt.components.ffn.dense import gelu_mlp

        config = GPTConfig(vocab_size=23, max_seq_len=16, hidden_size=8, num_heads=2,
                           num_layers=1, intermediate_size=16)
        group, handle = GroupSpec("test-admission", "module", (0,)), object()

        def factory(config):
            module = gelu_mlp(config)
            module.parallel_group, module.parallel_process_group = group, handle
            module.parallel_signature, module.parallel_token_layout = "custom.v1", "replicated"
            return declare_parameter_sharding(module, ParameterShardingContract(group, 0,
                tuple(ParameterShard(name, tuple(value.shape)) for name, value in module.named_parameters())))

        undeclared = build_gpt(config, GPTComponents(mlp=factory)).eval()
        with self.assertRaisesRegex(ValueError, "registered communication contracts"):
            gpt_adapter(undeclared)
        # Pure local custom computation still follows its author's contract.
        self.assertIsNone(gpt_adapter(build_gpt(config, GPTComponents(mlp=_reference_moe)).eval()).parallel)

        base = get_component_info("mlp", "gelu").find_contracts(
            mode="prefill", inputs={"activation": "float32", "weight": "float32"})[0]
        local = replace(base, name="local", modes=("prefill", "decode"), backward=None)
        native = replace(local, name="native", communication=(ComponentCommunication(
            group="tp", adapter="native", forward_protocol="tierweave.parallel.forward.v1"),))
        cases = (
            ("local", (local,), "prefill"),
            ("missing_decode", (replace(native, modes=("prefill",)),
                                replace(local, modes=("decode",))), "decode"),
            ("selected", (local, native), None),
        )
        for name, contracts, rejected_phase in cases:
            with self.subTest(name=name):
                def registered(config):
                    return factory(config)
                register_component("mlp", f"test_inference_parallel_{name}",
                                   modes=("prefill", "decode"), contracts=contracts)(registered)
                model = build_gpt(config, GPTComponents(mlp=registered)).eval()
                if rejected_phase:
                    with self.assertRaisesRegex(ValueError, f"cached {rejected_phase}"):
                        gpt_adapter(model)
                else:
                    with self.assertRaisesRegex(ValueError, "cached prefill"):
                        gpt_adapter(model)
                    with self.assertRaisesRegex(ValueError, "local contract cannot hide"):
                        bind_component_contract(model.blocks[0].mlp, "local", mode="prefill")
                    bind_component_contract(model.blocks[0].mlp, "native", mode="prefill", groups={"tp": group})
                    self.assertEqual(gpt_adapter(model).parallel.group, group)

    def test_ep_and_same_group_tp_ep_cached_math_and_unique_token_ownership(self):
        self._run_workers("equivalence")

    def test_tp_ep_serving_multi_request_session_continuation_and_retirement(self):
        self._run_workers("serving")

    def test_replicated_factory_declares_only_forward_modes(self):
        from tierweave.modeling.gpt import get_component_info

        info = get_component_info("mlp", "replicated_expert_parallel")
        self.assertEqual(info.modes, ("prefill", "decode"))
        self.assertTrue(all(contract.backward is None for contract in info.contracts))
        self.assertEqual(get_component_info("mlp", "expert_parallel").modes,
                         ("training", "prefill", "decode"))

    def _run_workers(self, mode):
        with tempfile.TemporaryDirectory(prefix="tierweave-inference-ep-") as directory:
            path = str(Path(directory) / "rendezvous")
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_inference_ep", "worker", str(rank), path, mode],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                logs = [worker.communicate(timeout=90)[0] for worker in workers]
                self.assertEqual([worker.returncode for worker in workers], [0, 0], "\n".join(logs))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()
