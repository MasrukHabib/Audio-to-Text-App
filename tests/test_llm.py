import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from speech_to_text import llm


@pytest.fixture
def ollama(monkeypatch):
    """A stand-in for Ollama on a real port. Set `.reply` to (status, body)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.answer()

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            server.received = json.loads(self.rfile.read(length))
            self.answer()

        def answer(self):
            status, body = server.reply
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(llm, "OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


def test_models_are_listed(ollama):
    ollama.reply = (200, '{"models": [{"name": "qwen3"}, {"name": "gemma3"}]}')
    assert llm.list_models() == ["gemma3", "qwen3"]


def test_answer_is_streamed(ollama):
    ollama.reply = (200, '{"response": "Hello "}\n{"response": "world"}\n{"done": true}\n')
    assert list(llm.run_task("some text", "Summarize.", "gemma3")) == ["Hello ", "world", ""]
    assert ollama.received["model"] == "gemma3"
    assert "some text" in ollama.received["prompt"]


def test_long_transcripts_get_a_larger_context(ollama):
    ollama.reply = (200, '{"done": true}\n')
    list(llm.run_task("word " * 3000, "Summarize.", "gemma3"))
    assert ollama.received["options"]["num_ctx"] > 15_000


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ((404, '{"error": "model not found"}'), "model not found"),
        ((200, '{"error": "out of memory"}\n'), "out of memory"),
        ((200, "not json\n"), "broke"),
    ],
)
def test_errors_are_explained(ollama, reply, message):
    ollama.reply = reply
    with pytest.raises(llm.OllamaError, match=message):
        list(llm.run_task("text", "Summarize.", "gemma3"))


def test_ollama_not_running(monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_HOST", "http://127.0.0.1:9")
    with pytest.raises(llm.OllamaError, match="not running|too long"):
        llm.list_models()
