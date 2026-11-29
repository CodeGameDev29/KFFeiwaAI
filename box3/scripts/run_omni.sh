#!/usr/bin/env bash
# Box 3 — start the Omni stack in the background (idempotent):
#   engine  mlx_vlm.server via adapter/engine.py  127.0.0.1:8002  (localhost only; BF16 KV, see below)
#   adapter uvicorn main:app 0.0.0.0:8001   (the contract endpoint, model `omni`)
# Logs: $BOX3_HOME/logs/{engine,adapter}.log.  Stop with stop_omni.sh.
set -euo pipefail
BOX3_HOME="${BOX3_HOME:-$HOME/AI/box3}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_REPO="${OMNI_MODEL_REPO:-mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit}"
MODEL_DIR="${OMNI_MODEL_DIR:-$BOX3_HOME/models/$(basename "$MODEL_REPO")}"
PY="$BOX3_HOME/.venv/bin/python"
KV_BITS="${OMNI_KV_BITS:-}"
PREFILL_STEP="${OMNI_PREFILL_STEP:-2048}"
ENGINE_PORT="${OMNI_ENGINE_PORT:-8002}"
ADAPTER_PORT="${OMNI_PORT:-8001}"
mkdir -p "$BOX3_HOME/logs"

[ -x "$PY" ] || { echo "no venv at $PY — run setup_omni.sh"; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "no model at $MODEL_DIR — run setup_omni.sh"; exit 1; }

up() { curl -s -m 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }

# Boot-time LaunchDaemons (install_service.sh --boot) own ports 8001/8002 with KeepAlive. An
# unmanaged copy started here would race launchd for the ports and lose on every respawn, so
# when the daemons are installed this script only waits for them - just after boot the engine
# is still loading the model (1-2 min) - and never starts processes of its own.
if [ -f /Library/LaunchDaemons/ai.feiwa.box3.engine.plist ] || [ -f /Library/LaunchDaemons/ai.feiwa.box3.omni.plist ]; then
  echo "[run] engine + adapter are launchd-managed (boot-time LaunchDaemons); waiting for them, not starting copies"
  for i in $(seq 1 150); do up "$ENGINE_PORT" && up "$ADAPTER_PORT" && break; sleep 2; done
  if up "$ENGINE_PORT" && up "$ADAPTER_PORT"; then
    curl -s "http://127.0.0.1:$ADAPTER_PORT/health"; echo
    exit 0
  fi
  echo "[run] still not answering after 300 s. Inspect: launchctl print system/ai.feiwa.box3.engine | grep -E 'state|last exit'"
  echo "      and $BOX3_HOME/logs/engine.log. Restart in place: sudo launchctl kickstart -k system/ai.feiwa.box3.engine"
  echo "      (then .omni). If the plists were removed by hand: sudo box3/scripts/install_service.sh --boot"
  exit 1
fi

if up "$ENGINE_PORT"; then
  echo "[run] engine already up on $ENGINE_PORT"
else
  echo "[run] starting engine: $MODEL_DIR (KV cache: ${KV_BITS:+${KV_BITS}-bit quantized — EXPERIMENT ONLY}${KV_BITS:-bf16 unquantized}; prefill step $PREFILL_STEP)"
  # macOS ships bash 3.2, where "${ARR[@]}" on an EMPTY array is an unbound-variable error
  # under `set -u` — which would break the shipped default (no KV quantization) while the
  # dangerous OMNI_KV_BITS=8 path kept working. Build a plain string instead; the values are
  # our own and contain no whitespace.
  KV_ARGS=""
  if [ -n "$KV_BITS" ]; then KV_ARGS="--kv-bits $KV_BITS"; fi
  nohup env MLX_VLM_TOKEN_QUEUE_TIMEOUT="${OMNI_PREFILL_TIMEOUT_S:-3600}" OMNI_VIDEO_NATIVE="${OMNI_VIDEO_NATIVE:-0}" OMNI_VIDEO_MAX_FRAMES="${OMNI_VIDEO_MAX_FRAMES:-64}" \
      "$PY" "$REPO/box3/adapter/engine.py" --model "$MODEL_DIR" --host 127.0.0.1 --port "$ENGINE_PORT" \
      --prefill-step-size "$PREFILL_STEP" $KV_ARGS --log-level INFO >> "$BOX3_HOME/logs/engine.log" 2>&1 &
  for i in $(seq 1 300); do up "$ENGINE_PORT" && break; sleep 2; done
  up "$ENGINE_PORT" || { echo "[run] engine failed to come up; see $BOX3_HOME/logs/engine.log"; exit 1; }
  echo "[run] engine up after ~$((i*2))s"
fi

if up "$ADAPTER_PORT"; then
  echo "[run] adapter already up on $ADAPTER_PORT"
else
  echo "[run] starting adapter on 0.0.0.0:$ADAPTER_PORT"
  nohup env ENGINE_URL="http://127.0.0.1:$ENGINE_PORT" OMNI_ENGINE_MODEL="$MODEL_DIR" \
      "$PY" -m uvicorn main:app --app-dir "$REPO/box3/adapter" --host 0.0.0.0 --port "$ADAPTER_PORT" \
      >> "$BOX3_HOME/logs/adapter.log" 2>&1 &
  for i in $(seq 1 30); do up "$ADAPTER_PORT" && break; sleep 1; done
  up "$ADAPTER_PORT" || { echo "[run] adapter failed; see $BOX3_HOME/logs/adapter.log"; exit 1; }
fi
curl -s "http://127.0.0.1:$ADAPTER_PORT/health"; echo
