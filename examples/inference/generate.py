"""Local nanoGPT text generation over TierWeave's existing inference service.

The nanoGPT package reads its checkpoints. This CLI tokenizes text and uses
the inference service for weights, cache pages and generation jobs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from .launch import open_service


class CharacterTokenizer:
    """Read the exact vocabulary emitted by examples.training.prepare."""

    def __init__(self, metadata: dict) -> None:
        chars = metadata.get("chars")
        if (metadata.get("tokenizer") != "character" or not isinstance(chars, list) or not chars
                or any(not isinstance(char, str) or len(char) != 1 for char in chars)
                or len(set(chars)) != len(chars) or metadata.get("vocab_size") != len(chars)):
            raise ValueError("Character metadata must declare a unique character vocabulary")
        self.chars = tuple(chars)
        self._indices = {char: index for index, char in enumerate(chars)}
        self.n_vocab, self.eot_token = len(chars), None

    def encode(self, text: str) -> list[int]:
        try:
            return [self._indices[char] for char in text]
        except KeyError as error:
            raise ValueError(f"Character {error.args[0]!r} is outside the vocabulary") from error

    def decode(self, tokens) -> str:
        if any(type(token) is not int or not 0 <= token < self.n_vocab for token in tokens):
            raise ValueError("Token is outside the character vocabulary")
        return "".join(self.chars[token] for token in tokens)


def load_tokenizer(name: str = "gpt2", meta_path: str | Path | None = None) -> Any:
    if name == "character":
        if meta_path is None:
            raise ValueError("Character tokenization requires --meta pointing to meta.json")
        return CharacterTokenizer(json.loads(Path(meta_path).read_text(encoding="utf-8")))
    if name != "gpt2" or meta_path is not None:
        raise ValueError("Choose gpt2, or character with explicit metadata")
    try:
        import tiktoken
    except ImportError as error:
        raise ImportError("GPT-2 text generation requires the external tiktoken package") from error
    return tiktoken.get_encoding("gpt2")


def make_engine(model: Any, *, device: str = "cpu", dtype: str = "float32",
                num_pages: int = 64, page_size: int = 16, max_batch_size: int = 4,
                output_vocab_size: int | None = None, weight_values=None):
    """Adapt this recipe explicitly; never require an engine interface on a model."""
    import torch
    from tierweave.inference.adapters.functional import TorchModelAdapter
    from tierweave.inference.contracts import ModelLimits
    from tierweave.inference.engine.execution import InferenceEngine

    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("dtype must be float32, float16 or bfloat16")
    size = model.config.vocab_size if output_vocab_size is None else output_vocab_size
    if type(size) is not int or not 1 <= size <= model.config.vocab_size:
        raise ValueError("Tokenizer/output vocabulary must fit the model vocabulary")
    if any(getattr(block.attention, "cache_backend", None) is not None for block in model.blocks):
        raise ValueError("This example adapter supports eager/SDPA cache execution")
    adapter = TorchModelAdapter(model,
        limits=ModelLimits(size, model.config.block_size), cache_specs=model.cache_specs(),
        dtype=getattr(torch, dtype), guard_attributes=(("", "config"), ("", "gpt_config")),
        call_kwargs=lambda positions, cache: {"positions": positions, "cache": cache, "output_vocab_size": size})
    return InferenceEngine(adapter, device=device, num_pages=num_pages, page_size=page_size,
                           max_batch_size=max_batch_size, weight_values=weight_values)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Model JSON to validate against checkpoint configuration")
    parser.add_argument("--prompt", action="append", help="Repeat for independent sessions routed across replicas")
    parser.add_argument("--append", action="append", default=[], help="New text for each retained-session continuation")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    from tierweave.inference import SamplingParams

    with open_service(parser, argv, load_tokenizer) as (args, service, tokenizer):
        if service is None:
            return
        params = SamplingParams(temperature=args.temperature, top_k=args.top_k, seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            stop_token_ids=() if tokenizer.eot_token is None else (tokenizer.eot_token,))
        prompts = args.prompt or ["Once upon a time, a little fox"]
        sessions = [service.create_session() for _ in prompts]
        for turn in range(len(args.append) + 1):
            texts = prompts if turn == 0 else [args.append[turn - 1]] * len(prompts)
            tokens = [tokenizer.encode(text) for text in texts]
            started = perf_counter()
            handles = [service.submit(ids, params, session_id=session) for ids, session in zip(tokens, sessions)]
            for i, handle in enumerate(handles):
                result = handle.result()
                handle.retired.result()
                elapsed = perf_counter() - started
                row = {"turn": turn, "prompt": texts[i], "completion": tokenizer.decode(result.token_ids),
                       "prompt_tokens": len(tokens[i]), "generated_tokens": len(result.token_ids),
                       "seconds": elapsed, "tokens_per_second": len(result.token_ids) / elapsed,
                       "finish_reason": result.finish_reason, "model_version": result.model_version}
                if len(prompts) > 1:
                    row["prompt_index"] = i
                print(json.dumps(row, ensure_ascii=False), flush=True)
        for session in sessions:
            service.release_session(session)


if __name__ == "__main__":
    main()
