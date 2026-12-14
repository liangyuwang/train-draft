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
| [generate.py](generate.py) | Tokenizers and cached generation with retained-session continuation |
| [launch.py](launch.py), [parallel.py](parallel.py) | Role configuration, rank-local models, checkpoint loading, workers and replica routing |
| [sampling.py](sampling.py) | Sample fixed-length continuations on one inference replica for GRPO and OPD |
| [nanoGPT checkpoint reader](../model/nanogpt/checkpoint.py) | Read the known RMSNorm checkpoint into configuration and canonical CPU FP32 parameters |
| [serve.py](serve.py) | Loopback text-only Chat Completions/SSE bridge over the existing inference service |
| [nanoGPT model](../model/nanogpt/model.py) | Shared model dimensions, component composition, tied embeddings and initialization |
| [model configurations](../model/nanogpt/configs/README.md) | Shared pure model JSON configurations |

Commands below run from the repository root in an existing Python/PyTorch
environment. GPT-2 text generation uses optional `tiktoken`; its first vocabulary
lookup may download tokenizer data.

## Cached text generation

The shared reader accepts two weight formats.

* The original RMSNorm recipe uses an envelope with `model` and `model_args`.
  The reader checks tensor shapes, FP32 dtypes and the tied output embedding.
  An optional `--model-config` must match the checkpoint geometry.
* A canonical mapping from unique parameter names to CPU FP32 tensors requires
  its model JSON via `--model-config`. This also accepts MoE weights and
  untied output heads. GRPO's `--save-weights` writes this mapping.

Each rank reads the checkpoint into CPU memory. The loader constructs a meta
template, selects the regions its local stage or shard needs, copies them into
a resident `WeightStore`, and releases the checkpoint mapping. The engine
executes on the selected CPU or CUDA device. See the
[weight-loading contract](../../docs/inference_design.md#loading-compute-weights).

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
by loading the corresponding prefix of the embedding and output tables. The context limit comes from `model_args.block_size`
and includes previous turns; keep prompts, appended text and generation budgets
within that limit. History is not automatically truncated. A matching character
checkpoint can use `--tokenizer character --meta /path/to/meta.json` without
`tiktoken`; the metadata must match the checkpoint's vocabulary.

Tests use synthetic checkpoint tensors and independent equations to verify CPU
FP32 cached logits across chunk/page boundaries. The example adapter uses
eager/SDPA cache execution. CUDA needs a supported backend and hardware; MPS is
not supported.

## Parallel generation and serving

Both commands accept `--config`. The inference settings can be a standalone
object or the `inference` section of a shared file with `training` and `grpo`
sections. Omitted parallel axes have degree one. The following configuration
runs two replicas with two tensor-parallel ranks each.

```json
{"inference": {"parallel": {"dp": 2, "tp": 2}, "device": "cpu", "dtype": "float32",
               "num_pages": 64, "page_size": 16, "max_batch_size": 4, "prefill_chunk_size": 8}}
```

```sh
torchrun --standalone --nproc-per-node=4 -m examples.inference.generate \
  --config /path/to/settings.json --checkpoint /path/to/model.pt \
  --prompt 'Once upon a time' --prompt 'The next morning' --append ' Then' --max-new-tokens 4
```

Each repeated `--prompt` opens an independent session. The router assigns
sessions across replicas and keeps every `--append` with its original KV cache.
A single prompt occupies one replica. Rank zero prints one result per prompt
and turn. The HTTP command uses the same router behind a single listening
endpoint on rank zero. Other replica leaders accept authenticated internal
connections over the launcher's private network.

| Axis | Placement and admission |
| --- | --- |
| `dp` | Independent serving replicas with private weights and KV |
| `tp` | Split attention heads and dense MLP intermediate width. The head count must divide evenly across ranks |
| `ep` | Split complete GELU experts of a model with `num_experts > 0`. Expert count must divide evenly across ranks. TP attention and EP experts can share one group when the two degrees are equal |
| `pp` | Dense models with at least one complete block per stage. The first and last stages load the same immutable embedding rows for a tied head. Stage-local TP and EP require a different execution contract |

Launch exactly `dp * max(tp, ep, pp)` ranks. All ranks need access to the model,
checkpoint and tokenizer. Workers report startup failures and check their effective
settings through Gloo before creating the model groups. Cached inference requires
`cp=1`, `sequence_parallel=false` and `virtual_chunks=1`. CPU computation uses
Gloo. CUDA model groups use NCCL with one device per local rank.
Runtime config fields are `device`, `dtype`, `threads`, `num_pages`,
`page_size`, `max_batch_size` and `prefill_chunk_size`. Explicit CLI values take
precedence. Page settings bound KV capacity on the execution device. Both
weights and KV remain resident during serving.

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
