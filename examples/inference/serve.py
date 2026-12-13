"""Local text-only Chat Completions bridge for nanoGPT harness experiments.

HTTP owns JSON, chat formatting and SSE only. Each HTTP request is an independent
InferenceServing job; retained agent sessions use the in-process API separately.
This example does not implement tools, multimodal input or the Responses API.
"""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Full
import time
from typing import Any
from uuid import uuid4

from tierweave.inference.serving.scheduler import InferenceServing
from tierweave.inference.serving.generation import SamplingParams


def _prompt(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    parts = []
    for message in messages:
        if not isinstance(message, dict) or set(message) - {"role", "content"}:
            raise ValueError("Messages support only role and text content; tool calls are unsupported")
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Only system, developer, user and assistant text messages are supported")
        content = message.get("content")
        if isinstance(content, list):
            if any(not isinstance(part, dict) or set(part) != {"type", "text"}
                   or part["type"] != "text" or not isinstance(part["text"], str) for part in content):
                raise ValueError("Only text content parts are supported")
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise ValueError("Message content must be text")
        parts.append((role, content))
    if len(parts) == 1 and parts[0][0] == "user":
        return parts[0][1]
    # A visible, deliberately small formatting convention, not a learned chat template.
    return "\n".join(f"{role}: {content}" for role, content in parts) + "\nassistant:"


def make_server(service: InferenceServing, tokenizer: Any, *, host: str = "127.0.0.1",
                port: int = 8000, model_id: str = "nanogpt", max_new_tokens: int = 64,
                max_request_bytes: int = 1 << 20) -> ThreadingHTTPServer:
    """Borrow a serving instance for a loopback-only experimental HTTP endpoint.

    The caller closes the HTTP server, service and engine in that order. Tokenizer
    supplies encode/decode and optionally eot_token. No model/device work happens
    on HTTP handler threads. Unknown request settings fail instead of being ignored.
    """
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("This unauthenticated example only binds IPv4 loopback")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be nonempty text")
    if any(type(value) is not int or value < 1 for value in (max_new_tokens, max_request_bytes)):
        raise ValueError("Token and request-body limits must be positive integers")
    eot = getattr(tokenizer, "eot_token", None)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def log_message(self, format, *args):
            pass

        def _json(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(body)

        def _error(self, status, error):
            self._json(status, {"error": {"message": str(error), "type": "invalid_request_error"
                                         if status == 400 else "server_error"}})

        def _event(self, value):
            payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            self.wfile.write(("data: " + payload + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def do_GET(self):
            if self.path != "/v1/models":
                self._error(404, "Unknown endpoint")
                return
            self._json(200, {"object": "list", "data": [{"id": model_id, "object": "model",
                                                         "created": 0, "owned_by": "tierweave-example"}]})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._error(404, "Only /v1/chat/completions is implemented")
                return
            handle, streaming = None, False
            try:
                if self.headers.get("Transfer-Encoding") is not None:
                    raise ValueError("Use a Content-Length JSON request body")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= max_request_bytes:
                    raise ValueError("Request body exceeds the configured byte limit or is empty")
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete request body")
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError("Request body must be an object")
                allowed = {"model", "messages", "stream", "temperature", "top_p", "seed", "max_tokens",
                           "max_completion_tokens", "n", "stop", "stream_options"}
                if set(body) - allowed:
                    raise ValueError("Unsupported request fields: " + ", ".join(sorted(set(body) - allowed)))
                if body.get("model") != model_id:
                    raise ValueError(f"Select model {model_id!r}")
                if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
                    raise ValueError("Only n=1 is supported")
                if body.get("stop") not in (None, []):
                    raise ValueError("Text stop sequences are unsupported; tokenizer EOS is used")
                if type(body.get("stream", False)) is not bool:
                    raise ValueError("stream must be a boolean")
                stream_options = body.get("stream_options")
                stream_options = {} if stream_options is None else stream_options
                if (not isinstance(stream_options, dict) or set(stream_options) - {"include_usage"}
                        or type(stream_options.get("include_usage", False)) is not bool):
                    raise ValueError("stream_options only supports boolean include_usage")
                if "max_tokens" in body and "max_completion_tokens" in body:
                    raise ValueError("Specify only one output-token budget")
                count = body.get("max_tokens", body.get("max_completion_tokens", max_new_tokens))
                if type(count) is not int or not 1 <= count <= max_new_tokens:
                    raise ValueError(f"Output token budget must be in [1, {max_new_tokens}]")
                tokens = tokenizer.encode(_prompt(body.get("messages")))
                params = SamplingParams(temperature=body.get("temperature", 0.0), top_p=body.get("top_p", 1.0),
                                        seed=body.get("seed"), max_new_tokens=count,
                                        stop_token_ids=() if eot is None else (eot,))
                # Serving validates context/capacity before admitting the job.
                handle = service.submit(tokens, params)
                identifier, created = "chatcmpl-" + uuid4().hex, int(time.time())
                base = {"id": identifier, "created": created, "model": model_id}
                if not body.get("stream", False):
                    result = handle.result()
                    output = [token for token in result.token_ids if token != eot]
                    self._json(200, {**base, "object": "chat.completion", "choices": [{"index": 0,
                        "message": {"role": "assistant", "content": tokenizer.decode(output)},
                        "finish_reason": result.finish_reason}], "usage": self._usage(result)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                streaming = True

                def chunk(delta, finish=None):
                    return {**base, "object": "chat.completion.chunk", "choices": [
                        {"index": 0, "delta": delta, "finish_reason": finish}]}

                self._event(chunk({"role": "assistant", "content": ""}))
                output, emitted = [], ""
                for event in handle:
                    if event.token_id == eot:
                        continue
                    output.append(event.token_id)
                    # BPE tokens may end partway through a UTF-8 character.
                    text = tokenizer.decode(output).rstrip("\ufffd")
                    if not text.startswith(emitted):
                        raise ValueError("Tokenizer decoding must preserve completed text prefixes")
                    if len(text) > len(emitted):
                        self._event(chunk({"content": text[len(emitted):]}))
                        emitted = text
                result = handle.result()
                text = tokenizer.decode(output)
                if not text.startswith(emitted):
                    raise ValueError("Tokenizer decoding must preserve completed text prefixes")
                if len(text) > len(emitted):
                    self._event(chunk({"content": text[len(emitted):]}))
                self._event(chunk({}, result.finish_reason))
                if stream_options.get("include_usage", False):
                    self._event({**base, "object": "chat.completion.chunk", "choices": [],
                                 "usage": self._usage(result)})
                self._event("[DONE]")
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                if handle is not None:
                    handle.cancel()
            except (ValueError, TypeError, KeyError, UnicodeError) as error:
                self._failed(handle, streaming, 400, error)
            except Full as error:
                self._failed(handle, streaming, 429, error)
            except (RuntimeError, MemoryError, CancelledError) as error:
                self._failed(handle, streaming, 503, error)

        @staticmethod
        def _usage(result):
            prompt, generated = len(result.prompt_tokens), len(result.token_ids)
            return {"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated}

        def _failed(self, handle, streaming, status, error):
            if handle is not None:
                handle.cancel()
            try:
                if streaming:
                    self._event({"error": {"message": str(error), "type": "server_error"}})
                    self._event("[DONE]")
                else:
                    self._error(status, error)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config", help="Model JSON to validate against checkpoint configuration")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-id", default="nanogpt")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--num-pages", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    import torch
    from examples.model.nanogpt import NanoGPTConfig, build_model
    from examples.model.nanogpt.checkpoint import read_checkpoint
    from .generate import load_tokenizer, make_engine

    torch.set_num_threads(args.threads)
    model_config = NanoGPTConfig.from_json(args.model_config) if args.model_config is not None else None
    config, weight_values = read_checkpoint(args.checkpoint, model_config=model_config)
    with torch.device("meta"):
        model = build_model(config).eval()
    tokenizer = load_tokenizer()
    with make_engine(model, device=args.device, dtype=args.dtype, num_pages=args.num_pages,
                     page_size=args.page_size, max_batch_size=args.max_batch_size,
                     output_vocab_size=tokenizer.n_vocab, weight_values=weight_values) as engine:
        del weight_values
        with InferenceServing(engine, prefill_chunk_size=args.prefill_chunk_size) as service:
            server = make_server(service, tokenizer, host=args.host, port=args.port,
                                 model_id=args.model_id, max_new_tokens=args.max_new_tokens)
            print(json.dumps({"event": "listening", "base_url": f"http://{args.host}:{server.server_port}/v1",
                              "model": args.model_id, "context_length": engine.limits.max_seq_len,
                              "tools": False}), flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()


if __name__ == "__main__":
    main()
