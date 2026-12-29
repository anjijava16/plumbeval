"""The real SDKs, talking to a local server instead of the provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from plumbeval import AnthropicModel, ConfigError, JudgeError, OpenAIModel
from plumbeval.judges import correctness
from plumbeval.models import LiteLLMModel, get_model

QA = {"input": "q", "output": "a", "expected": "a"}
REPLY = json.dumps({"reason": "same", "label": "correct"})


class Server:
    def __init__(self):
        self.requests, self.responses = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"]))
                outer.requests.append((self.path, json.loads(body)))
                status, payload = outer.responses.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.send_header("retry-after-ms", "1")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()


@pytest.fixture
def server(monkeypatch):
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    server = Server()
    yield server
    server.close()


def chat(content=REPLY, finish="stop", **message):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def message(text=REPLY, stop="end_turn"):
    return {
        "id": "x",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }


def test_openai(server):
    pytest.importorskip("openai")
    server.responses = [(429, {"error": {"message": "slow down"}}), (200, chat())]
    model = OpenAIModel("m", api_key="k", base_url=server.url, temperature=0)
    score = correctness(model).evaluate(QA)
    assert score.passed, score.reason
    assert (score.usage.input_tokens, score.usage.output_tokens) == (7, 3)
    path, body = server.requests[-1]
    assert (path, body["model"], body["temperature"]) == ("/chat/completions", "m", 0)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_anthropic(server):
    pytest.importorskip("anthropic")
    server.responses = [(529, {"error": {"message": "overloaded"}}), (200, message())]
    model = AnthropicModel("m", api_key="k", base_url=server.url, output_config={"effort": "low"})
    score = correctness(model).evaluate(QA)
    assert score.passed, score.reason
    assert (score.usage.input_tokens, score.usage.output_tokens) == (7, 3)
    path, body = server.requests[-1]
    assert (path, body["max_tokens"]) == ("/v1/messages", 4096)
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "data" in body["system"]


@pytest.mark.filterwarnings("ignore")  # LiteLLM's own warnings
def test_litellm(server):
    pytest.importorskip("litellm")
    server.responses = [(200, chat())]
    model = LiteLLMModel("openai/m", api_key="k", base_url=server.url)
    assert '"k"' not in model.cache_key
    score = correctness(model).evaluate(QA)
    assert score.passed, score.reason
    assert server.requests[-1][1]["response_format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    ("payload", "problem"),
    [
        (chat("", "length"), "stopped early"),
        (chat(None, refusal="no"), "refused"),
        ({**chat(), "choices": []}, "no choices"),
    ],
)
def test_openai_replies_that_are_not_verdicts(server, payload, problem):
    pytest.importorskip("openai")
    server.responses = [(200, payload)]
    model = OpenAIModel("m", api_key="k", base_url=server.url)
    with pytest.raises(JudgeError, match=problem) as info:
        model.complete("s", "p", {"type": "object"})
    assert info.value.usage.input_tokens == 7


def test_anthropic_refusal(server):
    pytest.importorskip("anthropic")
    server.responses = [(200, message("", "refusal"))]
    with pytest.raises(JudgeError, match="refusal"):
        AnthropicModel("m", api_key="k", base_url=server.url).complete("s", "p", {"type": "object"})


def test_bad_key_is_an_error_score(server):
    pytest.importorskip("openai")
    server.responses = [(401, {"error": {"message": "bad key"}})]
    model = OpenAIModel("m", api_key="k", base_url=server.url)
    score = correctness(model).evaluate(QA)
    assert (score.status, score.value) == ("error", None)
    assert "AuthenticationError" in score.reason


def test_get_model(monkeypatch):
    pytest.importorskip("openai")
    model = get_model("openai/org/m", api_key="k")
    assert model.name == "org/m"
    assert get_model(model) is model
    for bad in ("gpt", "openai/", "nobody/m", 3):
        with pytest.raises(ConfigError):
            get_model(bad)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OpenAI client"):
        get_model("openai/m")


def test_missing_sdk_says_what_to_install(monkeypatch):
    for package in ("openai", "anthropic", "litellm"):
        monkeypatch.setitem(__import__("sys").modules, package, None)
        with pytest.raises(ConfigError, match=rf"plumbeval\[{package}\]"):
            get_model(f"{package}/m")
