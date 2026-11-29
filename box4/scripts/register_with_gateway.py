"""Register Box 4's `image` model with Box 2's gateway — SUPERSEDED, kept as a tool.


It is kept for the case it was written for: a gateway that does not yet know this
box (a rebuilt Box 2, or a second generation node), where adding a backend must not
restart the process and drop live sessions.

Run from any box:
    python register_with_gateway.py

The key: $LITELLM_MASTER_KEY, else a KEY=value line in gateway.env at the repo root
(move it with $BOX4_GATEWAY_ENV) — the same resolution box4/tests/conftest.py uses.
NOTE: /model/new is an ADMIN route. The scoped `box4-tests` key that the test suite
uses authenticates /v1/* but not this; writing needs Box 2's master key.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

GATEWAY = os.environ.get("GATEWAY_URL", "http://box2:4000")
GATEWAY_ENV_FILE = Path(os.environ.get("BOX4_GATEWAY_ENV", str(Path(__file__).resolve().parents[2] / "gateway.env")))
KEY_NAMES = ("LITELLM_MASTER_KEY", "LITELLM_API_KEY", "LITELLM_KEY", "MASTER_KEY")


def gateway_key():
    r"""$LITELLM_MASTER_KEY, else a KEY=value line in gateway.env at the repo root.

    Same rules as box4/tests/conftest.py: `#` comments, an optional `export `
    prefix, quotes stripped, a lone bare line accepted as the key. Never printed.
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
        if name.strip() in KEY_NAMES:
            value = value.strip().strip('"').strip("'")
            if value:
                return value
    return bare[0] if len(bare) == 1 and bare[0] else None


KEY = gateway_key()
if not KEY:
    sys.exit(f"no gateway key: set LITELLM_MASTER_KEY or write {GATEWAY_ENV_FILE} "
             "as LITELLM_MASTER_KEY=<key>")

HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}

# Already registered? Then stop. A second /model/new for the same model_name adds a
# deployment rather than updating one.
req = urllib.request.Request(f"{GATEWAY}/v1/models", headers=HEADERS)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        ids = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
except urllib.error.HTTPError as e:
    sys.exit(f"GET {GATEWAY}/v1/models returned {e.code} — the key was refused; "
             "this script cannot tell whether `image` is registered, so it will not write")
except OSError as e:
    sys.exit(f"cannot reach {GATEWAY}: {e}")

if "image" in ids:
    print(f"already registered: image (gateway lists {sorted(ids)})")
    print("box2/gateway/config.yaml owns the four image names and video — "
          "nothing to do.")
    sys.exit(0)

payload = {
    "model_name": "image",
    "litellm_params": {
        # LiteLLM's OpenAI-compatible passthrough; box4 adapter speaks the
        # OpenAI images API natively.
        "model": "openai/image",
        "api_base": "http://box4:8189/v1",
        "api_key": "none",
    },
    "model_info": {"description": "Qwen-Image-2.1 via ComfyUI on box4"},
}

req = urllib.request.Request(
    f"{GATEWAY}/model/new", data=json.dumps(payload).encode(), headers=HEADERS,
)
with urllib.request.urlopen(req, timeout=30) as r:
    print(r.status, r.read().decode()[:500])
print("Registered. Verify: GET", f"{GATEWAY}/v1/models", "lists `image` healthy.")
