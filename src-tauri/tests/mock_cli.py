"""Run with python3 tests/mock_cli.py target/release/context-lemon-tui on Linux."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory


class Inference(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path.startswith("/offline/"):
            self.respond({}, 503)
            return
        assert self.path.endswith("/models")
        self.respond({"data": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/noembed/embeddings", "/nochat/chat/completions"):
            self.respond({"error": {"message": "model missing"}}, 404)
            return
        if self.path.endswith("/embeddings"):
            data = []
            for i, text in enumerate(body["input"]):
                if "simulate failure" in text:
                    self.respond({"error": {"message": "embedding unavailable"}}, 503)
                    return
                vector = [1, 0] if "gateway" in text else [0, 1]
                data.append({"index": i, "embedding": vector})
            self.respond({"data": data[::-1]})
        else:
            assert self.path.endswith("/chat/completions")
            prompt = body["messages"][-1]["content"]
            answer = "OK"
            if "gateway" in prompt:
                port = "7913" if "7913" in prompt else "8924"
                assert port in prompt
                answer = f"{port} [Source 1] [Source 1] [Source 99]"
            self.respond({"choices": [{"message": {"content": answer}}]})


with TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Inference) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def cli(*args, endpoint="/v1", fail=False):
        result = subprocess.run(
            [sys.argv[1], "--url", base + endpoint, *args],
            env=dict(os.environ, XDG_CONFIG_HOME=tmp, HOME=tmp),
            capture_output=True, text=True, timeout=15,
        )
        assert (result.returncode != 0) == fail, result
        return result.stderr if fail else result.stdout

    a, b = Path(tmp, "a"), Path(tmp, "b")
    a.mkdir()
    b.mkdir()
    guide, noise = a / "guide.md", b / "unrelated.md"
    guide.write_text("gateway port 7913")
    noise.write_text("recipes")
    assert "responded" in cli("--check")
    assert "Start the server" in cli("--check", endpoint="/offline", fail=True)
    assert "embedding model" in cli("--check", endpoint="/noembed", fail=True)
    assert "chat model" in cli("--check", endpoint="/nochat", fail=True)
    cli("--index", a)
    cli("--index", b)
    ask = ("--ask", "gateway port?")
    answer = cli(*ask)
    assert "7913" in answer and "invalid citation" in answer
    assert answer.count("guide.md") == 1 and "unrelated.md" not in answer
    assert "Rebuild" in cli(*ask, endpoint="/new", fail=True)
    assert "Rebuild" in cli("--backend", "ollama", "--url", base + "/v1", *ask, fail=True)
    config = Path(tmp, "lemonade-context-engine", "config.json")
    original = config.read_text()
    config.write_text(json.dumps(dict(json.loads(original), embedding_model="new-model")))
    assert "Rebuild" in cli(*ask, fail=True)
    config.write_text(original)
    guide.write_text("gateway port 8924")
    noise.write_text("simulate failure")
    assert "unavailable" in cli("--rebuild", endpoint="/new", fail=True)
    assert "7913" in cli(*ask)
    noise.write_text("recipes")
    assert "2 files" in cli("--rebuild", endpoint="/new")
    assert "8924" in cli(*ask, endpoint="/new")
    assert "Rebuild" in cli(*ask, fail=True)
    guide.write_text("gateway port 7913")
    cli("--index", a, endpoint="/new")
    assert "7913" in cli(*ask, endpoint="/new")
    noise.unlink()
    cli("--index", b, endpoint="/new")
    assert "1 files" in cli("--status", endpoint="/new")
    sample = Path(__file__).resolve().parents[2] / "sample"
    guide.unlink()
    cli("--index", a, endpoint="/new")
    cli("--index", sample, endpoint="/new")
    assert "7913" in cli(*ask, endpoint="/new")
    print("Mock CLI setup, citations, space changes, rollback, edits and sample passed")
