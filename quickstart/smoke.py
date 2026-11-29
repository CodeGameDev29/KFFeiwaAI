#!/usr/bin/env python3
"""Smoke test for the one-host quickstart.

Run after `docker compose up -d` (from the quickstart directory, or anywhere -
it finds its .env next to itself):

    python smoke.py

Checks, in order:
  1. the gateway answers /health/liveliness;
  2. a chat through the gateway (model `primary`) gets a non-empty answer;
  3. the memory engine answers /health;
  4. the admin login in Open WebUI works (the .env credentials);
  5. the memory filter function is installed and active in Open WebUI;
  6. the model override row keeps the built-in tool categories off on the
     gateway's primary model (chats, memory, knowledge, notes);
  7. THE MEMORY STORY: one fact is stated in one chat ("For the record, ..."),
     the write path is flushed, the fact comes back from the engine's recall,
     and a NEW chat - which has never seen the fact - answers from it.

Exit 0 only when every check passes; 1 otherwise. Stdlib only - no install.

    python smoke.py --self-test

runs the same checks against in-process fakes of the gateway, the memory
engine and the Open WebUI filter (no network, no Docker). The fakes mirror
the real contracts: the filter posts finished turns to the memory engine's
observe route and injects the engine's recall block before the model call,
so the story logic is exercised end to end offline.
"""
import argparse
import http.server
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEA_FACT = "my favourite tea is earl grey"
FACT_REGEX = re.compile(r"earl[\s\-]?grey", re.I)

DEFAULTS = {
    "GATEWAY_URL": "http://127.0.0.1:14000",
    "WEBUI_URL": "http://127.0.0.1:18080",
    "MEMORY_URL": "http://127.0.0.1:18400",
    "LITELLM_MASTER_KEY": "change-me",
    "WEBUI_ADMIN_EMAIL": "admin@example.org",
    "WEBUI_ADMIN_PASSWORD": "change-me",
}


def load_env() -> dict:
    """Values for the smoke run: process environment wins, then the .env file
    next to this script, then the documented defaults."""
    values = dict(DEFAULTS)
    env_file = HERE / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip()
    for k in values:
        if k in os.environ:
            values[k] = os.environ[k]
    return values


def request(method: str, url: str, body=None, headers=None, timeout=90.0):
    """(status, parsed-json-or-text). HTTP errors are returned, not raised."""
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        status = exc.code
    except (urllib.error.URLError, OSError) as exc:
        return None, f"unreachable: {exc}"
    try:
        return status, json.loads(raw)
    except (ValueError, TypeError):
        return status, raw


def chat_content(resp) -> str:
    if isinstance(resp, dict):
        for choice in resp.get("choices") or []:
            msg = (choice or {}).get("message") or {}
            if msg.get("content"):
                return str(msg["content"])
    return ""


# ---------------------------------------------------------------------------
# the checks (shared by the live run and the self-test)
# ---------------------------------------------------------------------------

def step_gateway_liveliness(cfg):
    status, body = request("GET", cfg["GATEWAY_URL"].rstrip("/") + "/health/liveliness")
    return status == 200, f"status {status}"


def step_gateway_chat(cfg):
    status, body = request(
        "POST", cfg["GATEWAY_URL"].rstrip("/") + "/v1/chat/completions",
        {"model": "primary", "messages": [{"role": "user", "content": "Say the word: pong"}]},
        {"Authorization": "Bearer " + cfg["LITELLM_MASTER_KEY"]})
    content = chat_content(body)
    ok = status == 200 and bool(content.strip()) and "pong" in content.lower()
    return ok, f"status {status}, answer {content[:60]!r}"


def step_memory_health(cfg):
    status, body = request("GET", cfg["MEMORY_URL"].rstrip("/") + "/health")
    return status == 200, f"status {status}"


def webui_login(cfg, state):
    status, body = request(
        "POST", cfg["WEBUI_URL"].rstrip("/") + "/api/v1/auths/signin",
        {"email": cfg["WEBUI_ADMIN_EMAIL"], "password": cfg["WEBUI_ADMIN_PASSWORD"]})
    if status != 200 or not isinstance(body, dict) or not (body.get("token") or body.get("access_token")):
        return False, f"signin status {status}: {str(body)[:200]}"
    state["webui_token"] = body.get("token") or body["access_token"]  # Open WebUI 0.11 returns "token"
    status, body = request(
        "GET", cfg["WEBUI_URL"].rstrip("/") + "/api/v1/auths/",
        headers={"Authorization": "Bearer " + state["webui_token"]})
    if status != 200 or not isinstance(body, dict) or not body.get("id"):
        return False, f"current user status {status}: {str(body)[:200]}"
    state["admin_user_id"] = str(body["id"])
    return True, f"signed in as {cfg['WEBUI_ADMIN_EMAIL']}"


def step_webui_function(cfg, state):
    status, body = request(
        "GET", cfg["WEBUI_URL"].rstrip("/") + "/api/v1/functions/id/feiwa_memory",
        headers={"Authorization": "Bearer " + state["webui_token"]})
    if status == 404:
        return False, "function not found - run install_webui_functions.py first"
    ok = isinstance(body, dict) and status == 200 and bool(body.get("is_active"))
    detail = f"status {status}, active={body.get('is_active')}" if isinstance(body, dict) \
        else f"status {status}: {str(body)[:200]}"
    return ok, detail


def step_webui_builtin_tools(cfg, state):
    """The installer's override row: the model list shows primary with
    info.meta.builtinTools holding the four off entries."""
    status, body = request(
        "GET", cfg["WEBUI_URL"].rstrip("/") + "/api/models",
        headers={"Authorization": "Bearer " + state["webui_token"]})
    if status != 200 or not isinstance(body, dict):
        return False, f"status {status}: {str(body)[:200]}"
    for m in body.get("data") or []:
        if (m or {}).get("id") == "primary":
            info = m.get("info") or {}
            tools = (info.get("meta") or {}).get("builtinTools") or {}
            ok = all(tools.get(k) is False for k in ("chats", "memory",
                                                     "knowledge", "notes"))
            return ok, f"primary builtinTools = {tools}"
    return False, "primary is not in the model list"


def step_memory_story(cfg, state):
    """The fact lives in one chat, then is recalled in a NEW chat."""
    webui = cfg["WEBUI_URL"].rstrip("/")
    memory = cfg["MEMORY_URL"].rstrip("/")
    chat_a = "smoke-a-" + uuid.uuid4().hex
    status, body = request(
        "POST", webui + "/api/chat/completions",
        {"model": "primary",
         "messages": [{"role": "user",
                       "content": f"For the record, {TEA_FACT}. Just say ok."}],
         "chat_id": chat_a},
        {"Authorization": "Bearer " + state["webui_token"]})
    if status != 200:
        return False, f"chat A status {status}: {str(body)[:200]}"
    # the engine's chat id for the turn - Open WebUI echoes it back
    chat_id = chat_a
    if isinstance(body, dict) and isinstance(body.get("chat"), dict) and body["chat"].get("id"):
        chat_id = body["chat"]["id"]

    # force the extraction boundary for this chat now; it waits for the work
    status, body = request("POST", memory + "/v1/memory/flush", {"chat_id": chat_id})
    if status != 200:
        return False, f"flush status {status}: {str(body)[:200]}"

    # the fact must come back from the engine's recall (never a model call)
    deadline = time.time() + cfg["RECALL_TIMEOUT_S"]
    last = ""
    while time.time() < deadline:
        status, body = request(
            "POST", memory + "/v1/memory/recall",
            {"user_id": state["admin_user_id"],
             "query": "What is my favourite tea?", "mode": "auto"})
        if status == 200 and FACT_REGEX.search(json.dumps(body)):
            break
        last = f"status {status}: {str(body)[:120]}"
        time.sleep(cfg["RECALL_INTERVAL_S"])
    else:
        return False, f"fact never recalled ({last})"

    chat_b = "smoke-b-" + uuid.uuid4().hex
    status, body = request(
        "POST", webui + "/api/chat/completions",
        {"model": "primary",
         "messages": [{"role": "user", "content": "What is my favourite tea?"}],
         "chat_id": chat_b},
        {"Authorization": "Bearer " + state["webui_token"]})
    content = chat_content(body)
    if status != 200:
        return False, f"new chat status {status}: {str(body)[:200]}"
    if not FACT_REGEX.search(content):
        return False, f"new chat did not answer from memory: {content[:200]!r}"
    return True, f"new chat answered {content[:80]!r}"


def run_checks(cfg):
    state = {}
    results = []

    def record(name, ok, detail=""):
        results.append((name, ok, detail))
        print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))

    steps = [
        ("gateway /health/liveliness", lambda s: step_gateway_liveliness(cfg)),
        ("gateway chat through primary", lambda s: step_gateway_chat(cfg)),
        ("memory engine /health", lambda s: step_memory_health(cfg)),
        ("webui admin login", lambda s: webui_login(cfg, s)),
        ("memory filter installed", lambda s: step_webui_function(cfg, s)),
        ("built-in tools off on primary (override row)",
         lambda s: step_webui_builtin_tools(cfg, s)),
        ("memory story (new chat answers from memory)", lambda s: step_memory_story(cfg, s)),
    ]
    login_failed = False
    for name, fn in steps:
        if name != "webui admin login" and login_failed:
            record(name, False, "(skipped: login failed)")
            continue
        ok, detail = fn(state)
        record(name, ok, detail)
        if name == "webui admin login" and not ok:
            login_failed = True
    return all(ok for _, ok, _ in results)


# ---------------------------------------------------------------------------
# the self-test: in-process fakes mirroring the real contracts
# ---------------------------------------------------------------------------

class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

    @staticmethod
    def _last_user(messages):
        for m in reversed(messages or []):
            if (m or {}).get("role") == "user":
                return str((m or {}).get("content") or "")
        return ""


class FakeGateway(_Handler):
    """The primary model: answers pong to the ping, answers from the recall
    block when it is injected, and nothing else knows about the tea."""

    def do_GET(self):
        if self.path.rstrip("/") == "/health/liveliness":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"detail": "not found"})
            return
        text = self._last_user(self._body().get("messages"))
        if "pong" in text:
            content = "pong."
        elif "Known about this user" in text:
            content = "Your favourite tea is earl grey."
        else:
            content = "ok."
        self._send(200, {"id": "gen-1", "object": "chat.completion",
                         "choices": [{"index": 0,
                                      "message": {"role": "assistant", "content": content},
                                      "finish_reason": "stop"}]})


class FakeMemory(_Handler):
    """The engine's write path and recall: observe queues the turn, flush
    runs the extraction, recall serves the fact (never before the flush)."""

    def __init__(self, request, client_address, server, state=None):
        self.mem = state or {"observed": [], "extracted": False}
        super().__init__(request, client_address, server)

    def do_GET(self):
        self._send(200, {"status": "ok"})

    def do_POST(self):
        body = self._body()
        if self.path.rstrip("/") == "/v1/memory/observe":
            self.mem["observed"].append(body.get("turn"))
            self._send(202, {"queued": True, "queue_depth": len(self.mem["observed"])})
        elif self.path.rstrip("/") == "/v1/memory/flush":
            self.mem["extracted"] = True
            self._send(200, {"chats": [{"chat_id": body.get("chat_id"),
                                        "turns": len(self.mem["observed"]),
                                        "facts": 1 if self.mem["observed"] else 0}]})
        elif self.path.rstrip("/") == "/v1/memory/recall":
            if self.mem["extracted"] and self.mem["observed"]:
                facts = [{"text": "The user's favourite tea is earl grey.",
                          "confidence": 0.95}]
                block = ("Known about this user:\n"
                         "- The user's favourite tea is earl grey. "
                         "(stored by the memory engine)")
            else:
                facts, block = [], ""
            self._send(200, {"user_id": body.get("user_id"), "facts": facts,
                             "prompt_block": block, "mode": "auto",
                             "token_estimate": 10 if facts else 0,
                             "latency_ms": 1.0})
        else:
            self._send(404, {"detail": "not found"})


class FakeWebUI(_Handler):
    """Mimics the deployed filter: a finished turn goes to the memory
    engine's observe route, and the next chat gets the engine's recall block
    injected before the model call - the real topology, without the models."""

    def __init__(self, request, client_address, server,
                 memory_url=None, gateway_url=None, admin_email="admin@example.org"):
        self.memory_url = memory_url
        self.gateway_url = gateway_url
        self.admin_email = admin_email
        super().__init__(request, client_address, server)

    def _call_gateway(self, text):
        status, body = request("POST", self.gateway_url + "/v1/chat/completions",
                               {"model": "primary",
                                "messages": [{"role": "user", "content": text}]})
        return chat_content(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/api/v1/auths", "/api/v1/auths/"):
            self._send(200, {"id": "fake-admin", "email": self.admin_email})
        elif self.path.rstrip("/") == "/api/models":
            # the installed override row, as the model list serves it
            self._send(200, {"data": [
                {"id": "primary", "name": "primary",
                 "info": {"meta": {"builtinTools": {
                     "chats": False, "memory": False,
                     "knowledge": False, "notes": False}}}},
                {"id": "extraction", "name": "extraction", "info": {}},
                {"id": "embed", "name": "embed", "info": {}}]})
        elif self.path.rstrip("/") == "/api/v1/functions/id/feiwa_memory":
            self._send(200, {"id": "feiwa_memory", "name": "Feiwa Memory",
                             "is_active": True, "is_global": True,
                             "content": "fake"})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        p = self.path.rstrip("/")
        if p == "/api/v1/auths/signin":
            self._send(200, {"token_type": "Bearer", "token": "fake-token"})
            return
        if p != "/api/chat/completions":
            self._send(404, {"detail": "not found"})
            return
        body = self._body()
        text = self._last_user(body.get("messages"))
        chat = body.get("chat") or {}
        chat_id = chat.get("id") or "fake-chat"
        if "For the record" in text:
            # the filter's outlet: post the finished turn to the write path
            request("POST", self.memory_url + "/v1/memory/observe",
                    {"user_id": "fake-admin", "chat_id": chat_id, "path": "chat",
                     "turn": {"user": text, "assistant": "ok."}})
            content = "ok."
        else:
            # the filter's inlet: recall this user's facts and inject them
            status, rec = request("POST", self.memory_url + "/v1/memory/recall",
                                  {"user_id": "fake-admin", "query": text,
                                   "mode": "auto"})
            if isinstance(rec, dict) and rec.get("facts"):
                content = self._call_gateway(rec["prompt_block"] + "\n\n" + text)
            else:
                content = self._call_gateway(text)
        self._send(200, {"id": "chat-1", "object": "chat.completion",
                         "choices": [{"index": 0,
                                      "message": {"role": "assistant", "content": content},
                                      "finish_reason": "stop"}],
                         "chat": {"id": chat_id}})


def serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def self_test():
    gw_server = serve(FakeGateway)
    gw_url = "http://127.0.0.1:%d" % gw_server.server_address[1]
    mem = {"observed": [], "extracted": False}
    mem_server = serve(partial(FakeMemory, state=mem))
    mem_url = "http://127.0.0.1:%d" % mem_server.server_address[1]
    webui_server = serve(partial(FakeWebUI, memory_url=mem_url, gateway_url=gw_url))

    cfg = dict(DEFAULTS)
    cfg.update({
        "GATEWAY_URL": gw_url,
        "MEMORY_URL": mem_url,
        "WEBUI_URL": "http://127.0.0.1:%d" % webui_server.server_address[1],
        "LITELLM_MASTER_KEY": "fake-key",
        "WEBUI_ADMIN_EMAIL": "admin@example.org",
        "WEBUI_ADMIN_PASSWORD": "fake-password",
        "RECALL_TIMEOUT_S": 30,
        "RECALL_INTERVAL_S": 0.5,
    })
    ok = run_checks(cfg)
    for s in (gw_server, mem_server, webui_server):
        s.shutdown()
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true",
                    help="run the checks against in-process fakes (no Docker needed)")
    ap.add_argument("--recall-timeout", type=float, default=120.0,
                    help="seconds to wait for the remembered fact (default 120)")
    ap.add_argument("--recall-interval", type=float, default=3.0,
                    help="seconds between recall polls (default 3)")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    cfg = load_env()
    cfg["RECALL_TIMEOUT_S"] = a.recall_timeout
    cfg["RECALL_INTERVAL_S"] = a.recall_interval
    ok = run_checks(cfg)
    print("SMOKE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
