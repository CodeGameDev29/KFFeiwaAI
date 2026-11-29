"""Register Box 3's models with Box 2's LiteLLM gateway.

Run from any box once Session 2's gateway is up (the master key lives in box2/.env):
    LITELLM_MASTER_KEY=... python register_with_gateway.py            # omni -> http://box3:8001/v1
    LITELLM_MASTER_KEY=... python register_with_gateway.py --replica  # primary-box3 -> http://box3:8003/v1

On Box 3 the key may instead live in ~/AI/box3/gateway.env (`LITELLM_MASTER_KEY=...`,
outside the repo, chmod 600) — the same file box3/tests/conftest.py reads, so the tests and this
script are keyed the same way.


--replica: the Box 3 `primary` replica (the design review) as the model group `primary-box3`.
It serves the name `primary` itself, so a client pointed straight at box3:8003 sees the same model
name as Box 1. It is kept warm (weights preloaded, no idle unload) with a lower context ceiling and ~4x slower prefill than Box 1,
so it belongs in the FALLBACK chain, never beside Box 1 in the `primary` group (simple-shuffle would
send it half of normal traffic). /model/new cannot edit router_settings; Box 2 must change
box2/gateway/config.yaml to `fallbacks: [{primary: ["primary-box3", "fallback"]}]` itself.
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

GATEWAY = os.environ.get("GATEWAY_URL", "http://box2:4000")
REPLICA = "--replica" in sys.argv[1:]

# Same contract as box3/tests/conftest.py::gateway_key — keep the two in step.
KEY_NAMES = ("LITELLM_MASTER_KEY", "LITELLM_API_KEY", "LITELLM_KEY", "MASTER_KEY")


def gateway_key():
    """$LITELLM_MASTER_KEY, else ~/AI/box3/gateway.env, else None. Never printed."""
    key = (os.environ.get("LITELLM_MASTER_KEY") or "").strip()
    if key:
        return key
    path = Path(os.environ.get("BOX3_HOME", Path.home() / "AI" / "box3")) / "gateway.env"
    try:
        text = path.read_text()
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
        if name.strip() in KEY_NAMES and value.strip().strip('"').strip("'"):
            return value.strip().strip('"').strip("'")
    return bare[0] if len(bare) == 1 and bare[0] else None


KEY = gateway_key()
if not KEY:
    sys.exit("set LITELLM_MASTER_KEY or write ~/AI/box3/gateway.env")

if REPLICA:
    base = os.environ.get("BOX3_REPLICA_API_BASE", "http://box3:8003/v1")
    timeout = int(os.environ.get("REPLICA_GATEWAY_TIMEOUT_S", "900"))   # cold load + slow prefill
    ceiling = int(os.environ.get("REPLICA_MAX_INPUT_TOKENS", "32768"))
    payload = {
        "model_name": "primary-box3",
        "litellm_params": {"model": "openai/primary", "api_base": base, "api_key": "none",
                           "timeout": timeout, "stream_timeout": timeout},
        "model_info": {"description": "Qwen3.8-27B 4-bit MLX on box3 - replica of primary (degraded speed and context; Qwen3.8-27B-4bit; a failover to it changes the model)",
                       "mode": "chat", "max_input_tokens": ceiling, "supports_vision": True,
                       "supports_function_calling": True, "supports_reasoning": True},
    }
else:
    base = os.environ.get("BOX3_API_BASE", "http://box3:8001/v1")
    timeout = int(os.environ.get("OMNI_GATEWAY_TIMEOUT_S", "1800"))
    payload = {
        "model_name": "omni",
        "litellm_params": {"model": "openai/omni",   # OpenAI-compatible passthrough; adapter serves `omni`
                           "api_base": base, "api_key": "none", "timeout": timeout, "stream_timeout": timeout},
        "model_info": {"description": "Nemotron-3-Nano-Omni-30B-A3B 4-bit on box3 (MLX) - audio/video understanding",
                       "mode": "chat", "supports_audio_input": True, "supports_video_input": True, "supports_vision": True},
    }

req = urllib.request.Request(
    f"{GATEWAY}/model/new",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    print(r.status, r.read().decode()[:500])
print(f"Registered {payload['model_name']} -> {base}. Verify: GET {GATEWAY}/v1/models;",
      "then: pytest box3/tests/test_90_integration.py" if not REPLICA else
      "then add primary-box3 to the primary fallback chain in box2/gateway/config.yaml (Box 2).")
