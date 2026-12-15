"""Reuse the module work definitions for the GPT examples, counting global input tokens once."""

from tierweave.modeling.gpt.components.metrics import attention_macs, ffn_macs, matmul_metrics


def gpt_metrics(config, batch, *, mode, history=0, num_experts=0, top_k=1):
    shape = batch, config.max_seq_len - history, config.hidden_size
    attention = attention_macs(shape, history)
    ffn = ffn_macs(shape, config.intermediate_size, "gelu", num_experts=num_experts, top_k=top_k)
    head = batch * shape[1] * config.hidden_size * config.vocab_size
    work = "causal attention, FFN and vocabulary projection"
    if num_experts:
        work = "causal attention, router, selected experts and vocabulary projection"
    return matmul_metrics(shape, config.num_layers * (attention + ffn) + head, work)(mode=mode)
