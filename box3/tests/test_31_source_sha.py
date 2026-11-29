"""


Sections: (1) in-process, with the engine probe replaced; (2) the gate's helpers against a throwaway HTTP server;
(3) the live adapters on :8001 and :8003 (skipped while they predate the key - the deploy enables them).
"""
import asyncio
import hashlib
import json
import re
import socket
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from conftest import (
    ADAPTER_MAIN_PY, ADAPTER_OLD_CODE_REASON, OMNI_URL, REPLICA_URL, adapter_running_current_code,
    adapter_source_sha, record_measurement, repo_adapter_source_sha,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapter"))
import main as adapter  # noqa: E402 - the adapter module under test

HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ------------------------------------------------------------------ 1. in-process


def test_source_sha_is_the_sha256_of_the_imported_main_py():
    assert adapter.SOURCE_PATH == ADAPTER_MAIN_PY.resolve()
    assert HEX64.match(adapter.SOURCE_SHA)
    assert adapter.SOURCE_SHA == hashlib.sha256(ADAPTER_MAIN_PY.read_bytes()).hexdigest()
    assert adapter.SOURCE_SHA == repo_adapter_source_sha()


def test_health_reports_source_sha_without_the_engine(monkeypatch):
    async def no_engine():
        return None
    monkeypatch.setattr(adapter, "_engine_health", no_engine)
    h = asyncio.run(adapter.health())
    assert h["source_sha"] == adapter.SOURCE_SHA
    assert h["engine"] == "down"   # the key is static: it does not depend on the engine


# ------------------------------------------------------------------ 2. the gate's helpers


class _Health(BaseHTTPRequestHandler):
    body: dict = {}

    def do_GET(self):
        data = json.dumps(self.body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_health():
    """A loopback /health that answers whatever `body` is set to; yields (port, set_body)."""
    srv = HTTPServer(("127.0.0.1", 0), _Health)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1], lambda b: setattr(_Health, "body", b)
    finally:
        srv.shutdown()
        srv.server_close()


def _closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_gate_is_false_when_nothing_listens():
    port = _closed_port()
    assert adapter_source_sha(port, timeout=2) is None
    assert adapter_running_current_code(port) is False


def test_gate_is_false_when_health_predates_the_key(fake_health):
    port, set_body = fake_health
    set_body({"status": "ok", "engine": "up"})
    assert adapter_source_sha(port) is None
    assert adapter_running_current_code(port) is False


def test_gate_is_false_on_other_bytes_and_true_on_the_repo_file(fake_health):
    port, set_body = fake_health
    set_body({"source_sha": "0" * 64})               # a worktree adapter, a reverted file, an older main.py
    assert adapter_source_sha(port) == "0" * 64
    assert adapter_running_current_code(port) is False
    set_body({"source_sha": repo_adapter_source_sha()})
    assert adapter_running_current_code(port) is True


# ------------------------------------------------------------------ 3. live


def _live_health(url):
    try:
        return json.load(urllib.request.urlopen(url + "/health", timeout=10))
    except Exception as e:   # noqa: BLE001 - any failure means "not answering"
        pytest.skip(f"{url} not answering: {e!r}")


@pytest.mark.parametrize("url", [OMNI_URL, REPLICA_URL], ids=["omni-8001", "replica-8003"])
def test_live_adapter_reports_source_sha_and_the_gate_agrees(url):
    h = _live_health(url)
    if "source_sha" not in h:
        pytest.skip(ADAPTER_OLD_CODE_REASON)
    sha = h["source_sha"]
    assert HEX64.match(sha), sha
    port = int(url.rsplit(":", 1)[1])
    assert adapter_source_sha(port) == sha
    assert adapter_running_current_code(port) is (sha == repo_adapter_source_sha())
    record_measurement(f"adapter_source_sha_{port}", sha)
    record_measurement(f"adapter_serves_repo_code_{port}", sha == repo_adapter_source_sha())
