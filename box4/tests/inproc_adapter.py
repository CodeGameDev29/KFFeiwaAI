"""Opt-in pytest plugin: run the adapter rows of this suite against THIS working tree's
box4/adapter/main.py in-process - no uvicorn, no port, no GPU, no ComfyUI.

    cd box4
    python -m pytest -p tests.inproc_adapter tests/test_15_adapter.py ... -k "<non-GPU rows>"

Why: a row like "a bad seed is a 422" is about the adapter's code, and before a change is live
the only adapters with a port are the live one (which runs the OLD code) and a candidate (which
needs the GPU to be free to be worth starting). This points $ADAPTER_URL at a name that does not
resolve, and routes conftest's http_json / http_status / service_up for that name to an
adapter_probe.ProbeWorker - the adapter imported under ComfyUI's venv and driven through
FastAPI's TestClient. Its COMFY_URL is a dead port, so a row that would reach ComfyUI fails
with a 503 instead of submitting a job: only rows that never leave the adapter belong here.

The patch lands when pytest registers conftest.py as a plugin, i.e. before any test module
does `from conftest import http_json`, so the modules bind the routed functions.
"""
import io
import json
import os
import urllib.error

import pytest

INPROC_URL = "http://inproc-adapter.invalid"
os.environ["ADAPTER_URL"] = INPROC_URL           # read by conftest at its import, after this

_worker = None


def _get_worker():
    global _worker
    if _worker is None:
        from pathlib import Path
        import sys
        import adapter_probe
        here = Path(__file__).resolve().parent
        env = os.environ.get("ADAPTER_WORKER_PYTHON")
        repo_root = here.parent.parent
        python = (Path(env) if env
                  else Path(os.environ.get("COMFY_DIR", str(repo_root.parent / "ComfyUI")))
                  / ".venv" / "Scripts" / "python.exe")
        if not python.exists():                  # offline: the first interpreter with fastapi
            python = Path(sys.executable)
        _worker = adapter_probe.ProbeWorker(python, here.parent / "adapter")
    return _worker


def _route(url, payload, method=None):
    path = url[len(INPROC_URL):] or "/"
    method = method or ("GET" if payload is None else "POST")
    return _get_worker().http(method, path, payload)


def pytest_plugin_registered(plugin, manager):
    if getattr(plugin, "__name__", "") != "conftest" or not hasattr(plugin, "http_json"):
        return
    conftest = plugin
    if getattr(conftest, "_inproc_patched", False):
        return
    import sys
    sys.path.insert(0, os.path.dirname(conftest.__file__))
    orig_json, orig_status, orig_up = conftest.http_json, conftest.http_status, conftest.service_up

    def http_json(url, payload=None, timeout=30, headers=None):
        if not url.startswith(INPROC_URL):
            return orig_json(url, payload, timeout, headers)
        status, body, ans = _route(url, payload)
        if status >= 400:
            raise urllib.error.HTTPError(url, status, "inproc", {},
                                         io.BytesIO(json.dumps(body).encode()))
        return body

    def http_status(url, payload=None, timeout=30, headers=None):
        if not url.startswith(INPROC_URL):
            return orig_status(url, payload, timeout, headers)
        status, body, _ = _route(url, payload)
        return status, body

    def service_up(url, timeout=5):
        return True if url.startswith(INPROC_URL) else orig_up(url, timeout)

    conftest.http_json, conftest.http_status, conftest.service_up = http_json, http_status, service_up
    conftest.ADAPTER_URL = INPROC_URL
    conftest._inproc_patched = True


def pytest_report_header(config):
    return f"inproc_adapter: $ADAPTER_URL -> {INPROC_URL} (this tree's adapter, in-process)"


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    if _worker is not None:
        _worker.close()
