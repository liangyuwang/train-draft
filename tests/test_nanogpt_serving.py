"""Local HTTP protocol adaptation delegates generation to InferenceServing."""
from http.client import HTTPConnection
import json
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.nanogpt.inference.serve import make_server


class _Tokenizer:
    eot_token = 0

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(tokens).decode("utf-8", errors="replace")


class _Handle:
    def __init__(self, prompt, tokens, params):
        self.cancelled = Event()
        self.value = SimpleNamespace(prompt_tokens=tuple(prompt), token_ids=tuple(tokens),
                                     finish_reason="stop" if tokens[-1] == 0 else "length")

    def result(self):
        return self.value

    def __iter__(self):
        for token in self.value.token_ids:
            yield SimpleNamespace(token_id=token)

    def cancel(self):
        self.cancelled.set()


class _Service:
    def __init__(self):
        self.calls = []

    def submit(self, tokens, params):
        if len(tokens) + params.max_new_tokens > 100:
            raise ValueError("Prompt and output exceed context capacity")
        handle = _Handle(tokens, list("Hi é".encode()) + [0], params)
        self.calls.append((tokens, params, handle))
        return handle


class NanoGPTHTTPTests(unittest.TestCase):
    def setUp(self):
        self.service = _Service()
        self.server = make_server(self.service, _Tokenizer(), port=0, max_request_bytes=1024)
        self.worker = Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.addCleanup(self.close)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(5)

    def request(self, payload=None, *, method="POST", path="/v1/chat/completions"):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(connection.close)
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()

    def payload(self, **options):
        return {"model": "nanogpt", "messages": [{"role": "user", "content": "Once"}], "max_tokens": 8, **options}

    def test_model_listing_and_plain_completion_delegate_exact_prompt(self):
        status, body = self.request(method="GET", path="/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "nanogpt")
        status, body = self.request(self.payload(temperature=.7, top_p=.8, seed=9))
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"], {"role": "assistant", "content": "Hi é"})
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertEqual(result["usage"], {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10})
        tokens, params, handle = self.service.calls[0]
        self.assertEqual(bytes(tokens).decode(), "Once")
        self.assertEqual((params.temperature, params.top_p, params.seed, params.stop_token_ids), (.7, .8, 9, (0,)))
        self.assertFalse(handle.cancelled.is_set())

    def test_streaming_preserves_utf8_and_emits_usage_finish_and_done(self):
        status, body = self.request(self.payload(stream=True, stream_options={"include_usage": True}))
        self.assertEqual(status, 200)
        data = [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(data[-1], "[DONE]")
        chunks = [json.loads(value) for value in data[:-1]]
        choices = [item["choices"][0] for item in chunks if item["choices"]]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual("".join(item["delta"].get("content", "") for item in choices), "Hi é")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 6)

    def test_chat_text_parts_are_serialized_without_a_hidden_template(self):
        messages = [{"role": "system", "content": "Story."},
                    {"role": "user", "content": [{"type": "text", "text": "Once"}]}]
        status, _ = self.request(self.payload(messages=messages))
        self.assertEqual(status, 200)
        self.assertEqual(bytes(self.service.calls[0][0]).decode(), "system: Story.\nuser: Once\nassistant:")

    def test_unsupported_requests_and_context_overflow_do_not_generate(self):
        cases = ({"tools": []}, {"n": 2}, {"stop": "END"}, {"response_format": {"type": "json_object"}},
                 {"messages": [{"role": "tool", "content": "result"}]},
                 {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
                 {"messages": [{"role": "assistant", "content": "", "tool_calls": []}]},
                 {"messages": [{"role": "user", "content": "x" * 95}]},
                 {"max_tokens": 65}, {"stream": "yes"}, {"model": "other"})
        for options in cases:
            with self.subTest(options=options):
                status, body = self.request(self.payload(**options))
                self.assertEqual(status, 400)
                self.assertIn("error", json.loads(body))
        self.assertEqual(self.service.calls, [])

    def test_request_size_and_responses_api_are_explicitly_rejected(self):
        status, _ = self.request(self.payload(messages=[{"role": "user", "content": "x" * 1024}]))
        self.assertEqual(status, 400)
        status, _ = self.request({}, path="/v1/responses")
        self.assertEqual(status, 404)
        self.assertEqual(self.service.calls, [])

    def test_disconnected_stream_cancels_its_generation_handle(self):
        with patch.object(self.server.RequestHandlerClass, "_event", side_effect=BrokenPipeError):
            status, _ = self.request(self.payload(stream=True))
        self.assertEqual(status, 200)
        self.assertTrue(self.service.calls[0][2].cancelled.wait(5))

    def test_bridge_is_loopback_only(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            make_server(self.service, _Tokenizer(), host="0.0.0.0")


if __name__ == "__main__":
    unittest.main()
