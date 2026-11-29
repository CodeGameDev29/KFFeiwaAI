#!/usr/bin/env python3
"""Install the memory filter and the model override rows into Open WebUI
over its HTTP API.

Logs in with the admin account from .env (WEBUI_ADMIN_EMAIL /
WEBUI_ADMIN_PASSWORD, against WEBUI_URL), then makes the memory filter the
running function:

  * creates the function `feiwa_memory` from the exported
    box2/webui/feiwa_memory_filter.py, or updates it when the installed copy
    differs;
  * turns it on and on globally if it is not already (the API toggles, so it
    reads the state first and only acts when it is off);
  * sets the memory_url valve to the compose-service address of the memory
    engine (MEMORY_ENGINE_URL from .env, default http://memory:8400);
  * gives the gateway's `primary`, `extraction` and `embed` models an
    Open WebUI override row with the built-in tool categories (chats,
    memory, knowledge, notes) off, so a recall comes from the memory
    engine, not from Open WebUI's own memory, chat-search or knowledge
    tools.

Idempotent: a second run changes nothing. Stdlib only - no install.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUNCTION_ID = "feiwa_memory"
FILTER_PATH = HERE.parent / "box2" / "webui" / "feiwa_memory_filter.py"

# The gateway's model ids (gateway.yaml model_list: primary the chat model,
# extraction the memory engine's write path, embed the encoders). An Open
# WebUI model row with the same id and a null base_model_id replaces that
# model's info, and a false entry in its meta.builtinTools keeps that
# built-in tool category off.
OVERRIDE_MODEL_IDS = ("primary", "extraction", "embed")
BUILTIN_TOOLS_OFF = {"chats": False, "memory": False,
                     "knowledge": False, "notes": False}


def load_env() -> dict:
    values = {
        "WEBUI_URL": "http://127.0.0.1:18080",
        "WEBUI_ADMIN_EMAIL": "admin@example.org",
        "WEBUI_ADMIN_PASSWORD": "change-me",
        "MEMORY_ENGINE_URL": "http://memory:8400",
    }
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


def call(method, url, token, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp:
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


def ensure_builtin_tools_off(webui, token, mid):
    """Give one gateway model the override row with the built-in tool
    categories off.

    The row is looked up by id; Open WebUI answers 404 while it is absent.
    The create endpoint makes the row; the update endpoint replaces the
    row's meta and params wholesale, so the update body sends the row's
    current name and params back unchanged, with the off-map merged into
    its existing meta. A second run changes nothing.
    """
    status, row = call("GET", webui + "/api/v1/models/model?id=" + mid, token)
    if status == 404:
        status, body = call("POST", webui + "/api/v1/models/create", token,
                            {"id": mid, "name": mid, "base_model_id": None,
                             "meta": {"builtinTools": BUILTIN_TOOLS_OFF},
                             "params": {}, "is_active": True})
        ok = status in (200, 201)
    elif status == 200 and isinstance(row, dict):
        meta = dict(row.get("meta") or {})
        tools = dict(meta.get("builtinTools") or {})
        tools.update(BUILTIN_TOOLS_OFF)
        meta["builtinTools"] = tools
        status, body = call("POST", webui + "/api/v1/models/model/update", token,
                            {"id": mid, "name": row.get("name") or mid,
                             "base_model_id": None,
                             "meta": meta, "params": row.get("params") or {},
                             "is_active": True})
        ok = status == 200
    else:
        print(f"FAIL: could not read the override row for {mid} (status {status}): "
              f"{str(row)[:200]}")
        return False
    tools = (body if isinstance(body, dict) else {}).get("meta", {}).get("builtinTools")
    if ok:
        print(f"PASS override row for {mid}: builtinTools = {tools}")
    else:
        print(f"FAIL setting the override row for {mid} (status {status}): "
              f"{str(body)[:300]}")
    return ok


def main():
    cfg = load_env()
    webui = cfg["WEBUI_URL"].rstrip("/")

    if not FILTER_PATH.is_file():
        print(f"FAIL: the exported filter is not at {FILTER_PATH}")
        return 1
    content = FILTER_PATH.read_text(encoding="utf-8")

    status, body = call("POST", webui + "/api/v1/auths/signin", "",
                        {"email": cfg["WEBUI_ADMIN_EMAIL"],
                         "password": cfg["WEBUI_ADMIN_PASSWORD"]})
    if status != 200 or not isinstance(body, dict) or not (body.get("token") or body.get("access_token")):
        print(f"FAIL: admin login (status {status}): {str(body)[:200]} - "
              f"sign up in the browser first, then put those credentials in .env")
        return 1
    token = body.get("token") or body["access_token"]  # Open WebUI 0.11 returns "token"
    print(f"PASS signed in as {cfg['WEBUI_ADMIN_EMAIL']}")

    status, fn = call("GET", f"{webui}/api/v1/functions/id/{FUNCTION_ID}", token)
    # Open WebUI 0.11 answers an unknown id with a non-200 error body (not always 404): anything but 200 = create
    if status != 200 or not isinstance(fn, dict) or not fn.get("id"):
        status, body = call("POST", webui + "/api/v1/functions/create", token,
                            {"id": FUNCTION_ID, "name": "Feiwa Memory",
                             "content": content,
                             "meta": {"source": "feiwa quickstart"}})
        print(("PASS created" if status in (200, 201) else "FAIL creating")
              + f" the function (status {status})")
        if status not in (200, 201):
            print(str(body)[:300])
            return 1
        fn = {}
    elif fn.get("content") == content:
        print("PASS function is current (no change)")
    else:
        status, body = call("POST", f"{webui}/api/v1/functions/id/{FUNCTION_ID}/update",
                            token, {"id": FUNCTION_ID, "name": "Feiwa Memory", "content": content,
                                    "meta": {"source": "feiwa quickstart"}})
        print(("PASS updated" if status == 200 else "FAIL updating")
              + f" the function (status {status})")
        if status != 200:
            print(str(body)[:300])
            return 1
        fn = {}

    # read the live state, then toggle only what is off
    status, fn = call("GET", f"{webui}/api/v1/functions/id/{FUNCTION_ID}", token)
    if status != 200 or not isinstance(fn, dict):
        print(f"FAIL: could not read the function back (status {status})")
        return 1
    if fn.get("is_active"):
        print("PASS function is active")
    else:
        status, body = call("POST", f"{webui}/api/v1/functions/id/{FUNCTION_ID}/toggle",
                            token, {})
        print(("PASS enabled" if status == 200 else "FAIL enabling")
              + f" the function (status {status})")
        if status != 200:
            return 1
    if fn.get("is_global"):
        print("PASS function is global")
    else:
        status, body = call(
            "POST", f"{webui}/api/v1/functions/id/{FUNCTION_ID}/toggle/global", token, {})
        print(("PASS made the function global" if status == 200
               else "FAIL making the function global") + f" (status {status})")
        if status != 200:
            return 1

    status, body = call(
        "POST", f"{webui}/api/v1/functions/id/{FUNCTION_ID}/valves/update", token,
        {"memory_url": cfg["MEMORY_ENGINE_URL"]})
    print(("PASS set the memory_url valve to " if status == 200
           else "FAIL setting the memory_url valve to ")
          + f"{cfg['MEMORY_ENGINE_URL']} (status {status})")
    if status != 200:
        print(str(body)[:300])
        return 1

    for mid in OVERRIDE_MODEL_IDS:
        if not ensure_builtin_tools_off(webui, token, mid):
            return 1

    print("DONE: the memory filter is installed, the built-in tool categories are "
          "off on the gateway's models, and the filter is pointed at the memory engine")
    print("Next: python smoke.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
