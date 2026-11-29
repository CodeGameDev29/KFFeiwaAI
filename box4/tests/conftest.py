"""Shared fixtures and helpers for Box 4 tests.

"""
import json
import os
import socket
import subprocess
import time
import urllib.request
import urllib.error
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOX4_DIR = REPO_ROOT / "box4"
WORKFLOWS_DIR = BOX4_DIR / "workflows"
MEASUREMENTS_FILE = BOX4_DIR / "measurements.json"

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
ADAPTER_URL = os.environ.get("ADAPTER_URL", "http://127.0.0.1:8189")
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://box2:4000")

COMFY_DIR = Path(os.environ.get("COMFY_DIR", str(REPO_ROOT.parent / "ComfyUI")))
# The adapter's log. A candidate instance on a spare port logs elsewhere; point the
# rows that read it there with $ADAPTER_LOG, as $ADAPTER_URL points them at its port.
ADAPTER_LOG = Path(os.environ.get("ADAPTER_LOG", str(BOX4_DIR / "logs" / "adapter.log")))


def _worker_python():
    """The interpreter the in-process adapter rows run the adapter under.

    The suite itself runs under the system Python (pytest, no fastapi); the adapter
    needs fastapi, so it is imported in a SUBPROCESS (tests/adapter_probe.py and
    tests/inproc_adapter.py) under: $ADAPTER_WORKER_PYTHON if set and present, else
    ComfyUI's venv (the box's own interpreter), else this interpreter.
    """
    env = os.environ.get("ADAPTER_WORKER_PYTHON")
    if env:
        p = Path(env)
        if p.exists():
            return p
    venv = COMFY_DIR / ".venv" / "Scripts" / "python.exe"
    if venv.exists():
        return venv
    import sys
    return Path(sys.executable)


# ComfyUI's venv: the interpreter the adapter runs under (fastapi, PIL, numpy live there).
COMFY_PYTHON = _worker_python()

# ---------------------------------------------------------------- gateway auth
#
# The key lives OUTSIDE the repo, like every other secret on this fleet:
# gateway.env at the repo root (move it with $BOX4_GATEWAY_ENV), or $LITELLM_MASTER_KEY
# in the environment. It is never printed, never logged and never written to
# measurements.json; LiteLLM echoes a *rejected* key back in its 401 body, so every
# gateway error body a test puts in an assertion goes through redact_key().

GATEWAY_ENV_FILE = Path(os.environ.get("BOX4_GATEWAY_ENV", str(REPO_ROOT / "gateway.env")))
GATEWAY_KEY_NAMES = ("LITELLM_MASTER_KEY", "LITELLM_API_KEY", "LITELLM_KEY", "MASTER_KEY")


def gateway_key():
    r"""The LiteLLM key for Box 2's gateway, or None when this box does not hold one.

    $LITELLM_MASTER_KEY wins. Otherwise parse GATEWAY_ENV_FILE (default:
    gateway.env at the repo root, moved by $BOX4_GATEWAY_ENV): `KEY=value` lines,
    `#` comments, an optional `export ` prefix, surrounding quotes stripped. A file
    holding a single bare line (a pasted key with no `=`) is accepted as that key.
    """
    key = (os.environ.get("LITELLM_MASTER_KEY") or "").strip()
    if key:
        return key
    try:
        text = GATEWAY_ENV_FILE.read_text()
    except OSError:
        return None
    bare = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            bare.append(line.strip('"').strip("'"))
            continue
        name, value = line.split("=", 1)
        if name.strip() in GATEWAY_KEY_NAMES:
            value = value.strip().strip('"').strip("'")
            if value:
                return value
    return bare[0] if len(bare) == 1 and bare[0] else None


def _auth_headers(url):
    """Bearer header for GATEWAY_URL requests only; {} for every other host."""
    if not url.startswith(GATEWAY_URL):
        return {}
    key = gateway_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def redact_key(text):
    """Scrub the key out of anything a test is about to print.

    LiteLLM's 401 body quotes the API key it rejected, so an assertion message
    built from a gateway error body would otherwise leak it into the test log.
    """
    key = gateway_key()
    text = text if isinstance(text, str) else repr(text)
    return text.replace(key, "<gateway key redacted>") if key else text


# ---------------------------------------------------------------- helpers

def http_json(url, payload=None, timeout=30, headers=None):
    """GET (payload=None) or POST json; returns parsed body or raises.

    Requests to GATEWAY_URL carry the gateway key automatically (see above).
    """
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    hdrs.update(_auth_headers(url))
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def http_status(url, payload=None, timeout=30, headers=None):
    """Like http_json but returns (status, body) and never raises on an HTTP error.

    Transport failures (connection refused, read timeout) still raise OSError — a
    caller that needs to tell "answered with an error" from "hung" has to see them.
    """
    data = json.dumps(payload).encode() if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if data else {}
    hdrs.update(_auth_headers(url))
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body)
        except ValueError:
            pass
        return e.code, body


def completion_text(resp):
    """The text a chat completion produced — reasoning included.



    NO TIMEOUT IN THIS SUITE WAS CHANGED for that speed-up, deliberately: every one
    was sized against ~10 tok/s and is now ~6x more generous than the path it guards.
    They are budgets for the slow case, not measurements of the fast one — and a
    recovering `primary` can still be slow (Box 1's cold start is now ~130 s with a
    cold torch.compile cache, ~56 s warm).

    So a latency probe asserts that TOKENS CAME BACK, not that the model finished
    thinking: asserting on `content` alone would silently buy a much longer request
    than the thing being measured.
    """
    msg = ((resp.get("choices") or [{}])[0] or {}).get("message") or {}
    return ((msg.get("content") or "") or (msg.get("reasoning_content") or "")
            or (msg.get("reasoning") or "")).strip()


def reachable(host, port, timeout=3):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def service_up(url, timeout=5):
    try:
        urllib.request.urlopen(
            urllib.request.Request(url, headers=_auth_headers(url)), timeout=timeout
        )
        return True
    except urllib.error.HTTPError:
        return True  # server answered, status irrelevant here
    except OSError:
        return False


def nvidia_smi(*fields):
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return [v.strip() for v in out.split(",")]


def free_system_ram_gb():
    ps = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(ps) / 1024 / 1024  # KB -> GB


def record_measurement(key, value):
    data = {}
    if MEASUREMENTS_FILE.exists():
        data = json.loads(MEASUREMENTS_FILE.read_text())
    data[key] = value
    MEASUREMENTS_FILE.write_text(json.dumps(data, indent=2))


def load_workflow(name):
    return json.loads((WORKFLOWS_DIR / name).read_text())


def clip_source(graph):
    return ["20", 0] if graph.get("20", {}).get("class_type") == "DualCLIPLoader" else ["1", 1]


# ---------------------------------------------------------------- skip markers

def skip_unless_box(n, port):
    host = f"box{n}"
    if not reachable(host, port):
        pytest.skip(
            f"{host}:{port} unreachable — Session {n} not complete "
            f"(see the design review). Re-run once box{n} is up."
        )


def skip_unless_gateway():
    """Gateway tests need box2:4000 to answer *and* a key — LiteLLM 401s without one.

    """
    skip_unless_box(2, 4000)
    if not gateway_key():
        pytest.skip(
            "box2:4000 reachable but no gateway key — Box 2 mints alias box4-tests, "
            r"write gateway.env at the repo root as LITELLM_MASTER_KEY=<key>"
        )


def skip_unless_comfy():
    if not service_up(f"{COMFY_URL}/system_stats"):
        pytest.fail(f"ComfyUI not answering at {COMFY_URL} — start it first (box4/scripts/run_comfyui.ps1)")


def skip_unless_adapter():
    if not service_up(f"{ADAPTER_URL}/health"):
        pytest.fail(f"adapter not answering at {ADAPTER_URL} — start it first (box4/scripts/run_adapter.ps1)")


@pytest.fixture(scope="session")
def comfy():
    skip_unless_comfy()
    return COMFY_URL


@pytest.fixture(scope="session")
def adapter():
    skip_unless_adapter()
    return ADAPTER_URL
