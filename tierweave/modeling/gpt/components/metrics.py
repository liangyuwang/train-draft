"""Logical matmul work for one complete GPT input, independent of layout or arithmetic."""
from __future__ import annotations

from ....core.comparison import Metric, logical_bandwidth, token_rate


def attention_macs(shape, history_length=0):
    """QKV and O for new queries, plus QK and PV over visible causal pairs."""
    batch, length, width = shape
    pairs = history_length * length + length * (length + 1) // 2
    return batch * width * (4 * length * width + 2 * pairs)


def ffn_macs(shape, intermediate_size, activation, *, num_experts=0, top_k=1):
    """One router projection and only the selected experts, without padded routes."""
    batch, length, width = shape
    projections = 3 if activation == "swiglu" else 2
    return batch * length * width * (num_experts + projections * intermediate_size * top_k)


def matmul_metrics(shape, forward_macs, work):
    """Bind logical work now and select the declared forward/backward boundary at case construction."""
    def metrics(*, mode, dtype=None):
        training = mode == "training"
        factor = 3 if training else 1
        scope = "forward plus two gradient products" if training else "forward"
        definition = f"Logical {work} matmuls only, {scope}, two FLOPs per multiply-add, counted once across ranks"
        return (token_rate(shape[0] * shape[1]),
                Metric("effective_tflops", "TFLOP/s", definition,
                       amount=2 * factor * forward_macs / 1e12, kind="estimated"))

    return metrics


def attention_metrics(shape, history_length=0):
    return matmul_metrics(shape, attention_macs(shape, history_length), "QKV, output and visible causal QK/PV")


def rms_metrics(shape):
    def metrics(*, mode, dtype):
        batch, length, width = shape
        size = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}[dtype]
        nbytes = size * (2 * batch * length + 1) * width
        scope = "Input, output and scale bytes once"
        if mode == "training":
            nbytes *= 2
            scope += " plus their gradients once"
        return token_rate(batch * length), logical_bandwidth(nbytes, scope)

    return metrics
