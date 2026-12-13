# nanoGPT inference

These examples run cached text generation and HTTP serving with the shared
[nanoGPT model](../model/nanogpt/README.md). The model package reads its checkpoint
format. The inference examples supply tokenization and CLI options, and the
framework loads compute weights, manages the cache and schedules requests.
See the [training recipe](../training/README.md), [framework inference guide](../../docs/inference_design.md)
and [inference source map](../../tierweave/inference/README.md).

## Source map

| File | Responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package description |
| [generate.py](generate.py) | Explicit model adapter, optional tokenizers and cached generation with retained-session continuation |
| [nanoGPT checkpoint reader](../model/nanogpt/checkpoint.py) | Read the known RMSNorm checkpoint into configuration and canonical CPU FP32 parameters |
| [serve.py](serve.py) | Loopback text-only Chat Completions/SSE bridge over the existing inference service |
| [nanoGPT model](../model/nanogpt/model.py) | Shared model dimensions, component composition, tied embeddings and initialization |
| [model configurations](../model/nanogpt/configs/README.md) | Shared pure model JSON configurations |

Commands below run from the repository root in an existing Python/PyTorch
environment. GPT-2 text generation uses optional `tiktoken`; its first vocabulary
lookup may download tokenizer data.

## Cached text generation

`examples.model.nanogpt.checkpoint.read_checkpoint(path)` reads exactly `model` and `model_args` using
`torch.load(weights_only=True, map_location="cpu")`. It validates parameter names,
FP32 shapes and tied token/output weights, handles one `_orig_mod.` prefix without
hiding collisions, and returns `(NanoGPTConfig, weight_values)`. The mapping
contains each unique model parameter once; the checked tied output head uses
the canonical token-embedding entry. The reader does not build or mutate a model.
The supported recipe uses
learned positions, RMSNorm with epsilon `1e-5`, exact GELU and tied embeddings.
Untagged weights cannot identify normalization mathematics: the caller must know
that the checkpoint follows this RMSNorm recipe. A general LayerNorm importer,
arbitrary training-checkpoint conversion and DCP-to-inference export are not
provided.

Both generation and serving accept optional `--model-config /path/to/model.json`.
They read the same flat model JSON format as training through
`NanoGPTConfig.from_json()`. Without this option, configuration comes entirely
from the checkpoint. With it, every resolved model field must match the
checkpoint-derived configuration, including normalization and tied-weight
settings; mismatches fail instead of overriding checkpoint metadata. Programmatic
callers can supply `read_checkpoint(path, model_config=config)`.
Training settings and inference runtime options are separate from this model
configuration. An explicit configuration does not add a weights-only checkpoint
import mode.

The CLI builds an evaluation template on `meta` and passes the mapping through
`make_engine(..., weight_values=weight_values)` to the framework's
[compute-weight loader](../../tierweave/inference/weights.py). The engine owns the
new runtime `WeightStore`; inference uses the loaded values without replacing the
template's parameters. After loading, the CLI releases its source mapping instead
of retaining a second checkpoint payload. The model package interprets the checkpoint format.
Inference validates and installs canonical parameters. Training checkpoint resume
and runtime storage remain independent. See the
[loading contract](../../docs/inference_design.md#loading-compute-weights) for file,
buffer, precision and ownership rules.

Supply a checkpoint matching the format above and a tokenizer matching its
training vocabulary. For GPT-2 tokenization, install the optional tokenizer in
your chosen environment if needed:

```sh
python -m pip install tiktoken
MODEL_CHECKPOINT=/path/to/model.pt
python -m examples.inference.generate \
  --checkpoint "$MODEL_CHECKPOINT" --device cpu --dtype float32 \
  --prompt 'Once upon a time, a little fox' \
  --append ' Then the fox found a friend.' \
  --max-new-tokens 24 --temperature 0 --prefill-chunk-size 8
```

Each `--append` supplies only new text after the preceding completion. One
retained session keeps history and KV pages between turns; it is released when
the command finishes. This exercises chunked prefill, token-by-token decode and
continuation through the existing inference service. The model receives explicit
positions and cache views through the example's adapter; inference and runtime
retain ownership of scheduling and storage. Per-turn JSON includes the generated
text and elapsed time.

The tokenizer's vocabulary must fit the stored embedding/output rows. Text
generation limits accepted tokens and output logits to the tokenizer's vocabulary
without resizing tied weights. The context limit comes from `model_args.block_size`
and includes previous turns; keep prompts, appended text and generation budgets
within that limit. History is not automatically truncated. A matching character
checkpoint can use `--tokenizer character --meta /path/to/meta.json` without
`tiktoken`; the metadata must match the checkpoint's vocabulary.

Tests use synthetic checkpoint tensors and independent equations to verify CPU
FP32 cached logits across chunk/page boundaries. The example adapter uses
eager/SDPA cache execution. CUDA needs a supported backend and hardware; MPS is
not supported.

## Loopback harness bridge

Start the optional HTTP example in one terminal:

```sh
python -m examples.inference.serve \
  --checkpoint /path/to/model.pt --host 127.0.0.1 --port 8000 \
  --device cpu --dtype float32 --threads 1 \
  --max-batch-size 4 --prefill-chunk-size 8 --max-new-tokens 16
```

It exposes `GET /v1/models` and `POST /v1/chat/completions`, with JSON or SSE
streaming responses. For example, from another terminal:

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nanogpt","messages":[{"role":"user","content":"Once upon a time, a fox"}],"max_tokens":16,"temperature":0,"stream":true}'
```

This is an unauthenticated loopback experiment, with plain role-prefixed text
formatting instead of a learned chat template. HTTP handler threads submit jobs
to the existing concurrent serving scheduler. Each HTTP request is an independent
job: resending a harness conversation does not reuse KV from the preceding HTTP
request. Use the in-process retained-session API or `examples.inference.generate --append` above
to exercise that lifecycle. Tools, multimodal input, text stop sequences and the
Responses API are unsupported; unknown request settings fail explicitly.

Point a compatible text client at the server's base URL and selected model ID.
Configure the client's context limit from the checkpoint's `block_size`, choose
an output budget within the server's limit, and disable tool declarations.
Whether role-prefixed text produces useful responses depends on the supplied
model; this bridge provides text transport rather than a model-specific chat
protocol.

See [validation boundaries](../../docs/validation.md) for recorded tests. CUDA/NCCL
execution, NVIDIA GPU throughput and convergence need measurements on the target setup.
