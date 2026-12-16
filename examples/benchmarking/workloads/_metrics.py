"""Reuse the module work definitions for the GPT examples, counting global input tokens once."""

from tierweave.modeling.gpt.components.attention.softmax import attention_macs
from tierweave.modeling.gpt.components.declarations import matmul_metrics
from tierweave.modeling.gpt.components.ffn.dense import dense_macs
from tierweave.modeling.gpt.components.ffn.moe import moe_macs
from tierweave.modeling.gpt.components.head.linear import projection_macs


def gpt_metrics(config, batch, *, mode, history=0, num_experts=0, top_k=1):
    shape = batch, config.max_seq_len - history, config.hidden_size
    attention = attention_macs(shape, history)
    head = projection_macs(shape, config.vocab_size)
    if num_experts:
        ffn = moe_macs(shape, config.intermediate_size, "gelu", num_experts=num_experts, top_k=top_k)
        work = "causal attention, router, selected experts and vocabulary projection"
    else:
        ffn = dense_macs(shape, config.intermediate_size, "gelu")
        work = "causal attention, FFN and vocabulary projection"
    return matmul_metrics(shape, config.num_layers * (attention + ffn) + head, work, mode=mode)
