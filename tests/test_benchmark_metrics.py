"""Metric declarations describe logical work independently of hardware and backend availability."""
from dataclasses import replace
import importlib.util
import json
from types import SimpleNamespace
import unittest

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.benchmarking.metrics import Metric, metric_values, rank_metrics
from tierweave.core.comparison import token_rate
from tierweave.modeling import gpt
from tierweave.training import optimizers


def _amounts(case):
    return {metric.name: metric.amount for metric in case.metrics}


class MetricTests(unittest.TestCase):
    def test_rates_use_median_duration_and_publication_intervals_use_their_own_samples(self):
        ttft = Metric("ttft", "s", "First publication", source="times", direction="lower", kind="measured")
        latency, work, observed = metric_values((token_rate(20), ttft), seconds=(1, 3),
                                                metadata={"times": [.4, .1, .2]})
        self.assertEqual((latency["value"], latency["p95"], latency["unit"]), (2000, 3000, "ms"))
        self.assertEqual((work["value"], work["p95"]), (10, 20))
        self.assertEqual((observed["value"], observed["p95"]), (.2, .4))
        self.assertEqual(metric_values((ttft,), seconds=(), metadata={"times": [.1]}), [])
        self.assertEqual(len(metric_values((ttft, token_rate(1)), seconds=(0,), metadata={})), 1)

    def test_invalid_or_ambiguous_metrics_are_rejected(self):
        base = token_rate(4)
        for changes in (dict(amount=True), dict(amount=float("nan")), dict(amount=None), dict(kind="measured"),
                        dict(amount=-1), dict(direction="unknown"), dict(source="times"), dict(name="latency")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(base, **changes)
        with self.assertRaisesRegex(ValueError, "distinct"):
            metric_values((base, base), seconds=(1,), metadata={})
        with self.assertRaisesRegex(ValueError, "samples"):
            metric_values((replace(base, amount=None, source="x"),), seconds=(1,), metadata={"x": [float("inf")]})

    def test_ranking_uses_union_semantics_direction_and_status_without_zero_fill(self):
        def row(name, duration, *metrics, status="passed"):
            return {"candidate": name, "status": status,
                    "metrics": metric_values(metrics, seconds=(duration,), metadata={})}

        rate = token_rate(12)
        rows = [row("slow", 3, rate), row("fast", 1, rate), row("tied", 1, rate),
                row("missing", 2), row("bad", .1, rate, status="mismatch"),
                row("failed", .2, rate, status="measurement_failed"),
                row("other", 4, replace(rate, definition="Generated tokens"))]
        latency, comparable, other = rank_metrics(rows)
        with self.assertRaisesRegex(ValueError, "unique candidate"):
            rank_metrics([*rows, row("slow", .1, rate, status="mismatch")])
        self.assertEqual(latency["ranks"], {"fast": 1, "tied": 1, "missing": 3, "slow": 4, "other": 5})
        self.assertEqual(comparable["ranks"], {"fast": 1, "tied": 1, "slow": 3})
        self.assertNotIn("missing", comparable["values"])
        self.assertEqual(other["ranks"], {"other": 1})
        measured = [row("x", 2, token_rate(8), status="measured"), row("y", 1, rate, status="measured")]
        self.assertEqual(rank_metrics(measured)[1]["ranks"], {"y": 1, "x": 2})

    def test_attention_counts_visible_pairs_new_queries_and_global_work_once(self):
        shape = dict(batch_size=2, sequence_length=3, hidden_size=8, num_heads=2)
        # 6 new tokens, 6 visible pairs per sequence in prefill.
        macs = 6 * 4 * 8**2 + 2 * 6 * 2 * 8
        local = get_benchmark(gpt, "attention.causal.training").case(shape=(2, 3, 8), num_heads=2)
        parallel = get_benchmark(gpt, "attention.parallel").case(**shape, mode="training")
        self.assertEqual(_amounts(local), _amounts(parallel))
        self.assertEqual(_amounts(local)["effective_tflops"], 6 * macs / 1e12)
        prefill = get_benchmark(gpt, "attention.causal.low_precision").case(**shape)
        self.assertEqual(_amounts(prefill)["effective_tflops"], 2 * macs / 1e12)
        append = get_benchmark(gpt, "attention.causal.inference").case(**shape, cache=True, history_length=5)
        self.assertEqual(_amounts(append)["tokens_per_second"], 6)
        self.assertEqual(_amounts(append)["effective_tflops"], 2 * (macs + 6 * 5 * 2 * 8) / 1e12)

    def test_decode_counts_each_block_and_one_vocabulary_projection(self):
        from examples.benchmarking.workloads._metrics import gpt_metrics

        config = gpt.GPTConfig(vocab_size=32, max_seq_len=5, hidden_size=8, num_heads=2,
                               num_layers=2, intermediate_size=12)
        for experts, top_k in ((0, 1), (4, 2)):
            metrics = gpt_metrics(config, 2, mode="decode", history=4, num_experts=experts, top_k=top_k)
            amounts = {metric.name: metric.amount for metric in metrics}
            attention = 2 * (4 * 8**2 + 2 * 5 * 8)
            ffn = 2 * 8 * (experts + top_k * 2 * 12)
            self.assertEqual(amounts["tokens_per_second"], 2)
            self.assertEqual(amounts["effective_tflops"], 2 * (2 * (attention + ffn) + 2 * 8 * 32) / 1e12)

    def test_ffn_moe_and_rmsnorm_use_logical_projections_and_boundary_tensors(self):
        options = dict(shape=(2, 3, 8), mode="prefill", intermediate_size=12)
        dense = get_benchmark(gpt, "ffn.dense.gelu").case(**options)
        moe = get_benchmark(gpt, "ffn.moe.swiglu").case(**options, num_experts=4, top_k=2)
        self.assertEqual(_amounts(dense)["effective_tflops"], 2 * 6 * 8 * 12 * 2 / 1e12)
        self.assertEqual(_amounts(moe)["effective_tflops"], 2 * 6 * 8 * (4 + 2 * 12 * 3) / 1e12)
        rms = get_benchmark(gpt, "norm.rms")
        for mode, factor in (("prefill", 1), ("training", 2)):
            case = rms.case(shape=(2, 3, 8), mode=mode, dtype="bfloat16")
            self.assertEqual(_amounts(case)["logical_bandwidth"], factor * 2 * (2 * 6 + 1) * 8 / 1e9)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_logical_moe_load_is_available_without_an_oracle(self):
        case = get_benchmark(gpt, "ffn.moe.gelu").case(
            shape=(1, 2, 8), intermediate_size=12, num_experts=6, top_k=2)
        result, = run_benchmark(case, ["routed"], mode="performance", warmup=0, repeats=1).results
        load = result.metadata["logical_expert_load"]
        self.assertEqual(load["assignments"], 4)
        self.assertGreaterEqual(load["empty"], 2)
        self.assertEqual(load["peak_to_mean"], load["peak"] * 6 / 4)
        self.assertTrue(result.to_dict()["metrics"])

    def test_optimizer_counts_each_parameter_once_and_never_counts_unread_inputs(self):
        case = get_benchmark(optimizers, "optimizer.adamw.apply").case(rows=2, columns=3, matrices=4)
        self.assertEqual(_amounts(case)["parameters_per_second"], 24)
        self.assertEqual(_amounts(case)["logical_bandwidth"], 24 * (4 + 3 * 8) / 1e9)
        merge = get_benchmark(optimizers, "optimizer.gradient_statistics").case(mode="merge_sum", matrices=4)
        self.assertEqual(_amounts(merge), {"logical_bandwidth": 5 * 2 * 4 / 1e9})

    def test_collective_payload_normalization_and_absent_bus_estimates(self):
        from tierweave.communication.collectives.all_gather import _gather_plan
        from tierweave.communication.collectives.all_reduce import _all_reduce_inputs
        from tierweave.communication.collectives.all_to_all import _exchange_plan

        ctx = SimpleNamespace(size=4, storage_dtype=SimpleNamespace(itemsize=2))

        def amounts(plan):
            return {m.name: round(m.amount * 1e9) for m in plan.metrics(ctx)}

        reduce = _all_reduce_inputs(rows=2, columns=3, dtype="bfloat16", reduction="sum", async_op=False)
        self.assertEqual(amounts(reduce), {"logical_bandwidth": 12, "bus_bandwidth": 18})
        self.assertEqual(amounts(_gather_plan(2, 3, backward=True)), {"logical_bandwidth": 96, "bus_bandwidth": 72})
        self.assertEqual(amounts(_exchange_plan(2, 3, "equal")), {"logical_bandwidth": 48, "bus_bandwidth": 36})
        self.assertEqual(amounts(_exchange_plan(2, 3, "empty_source")), {"logical_bandwidth": 48})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_serving_report_uses_publications_outside_warmup(self):
        from examples.benchmarking.workloads.online import serving_case

        case = serving_case(batch_size=2, prompt_length=4, steps=2, page_size=2, chunk_size=2)
        report = run_benchmark(case, ["batched"], repeats=2, warmup=1, verify_timed=True).to_dict()
        json.dumps(report, allow_nan=False)
        self.assertEqual([m["name"] for m in report["metric_rankings"]],
                         ["latency", "ttft", "itl", "tokens_per_second"])
        for row in report["results"]:
            self.assertEqual(len(row["metadata"]["ttft_seconds"]), 2 * row["metadata"]["requests"])
            self.assertGreater(row["metrics"][-1]["value"], 0)
