#!/usr/bin/env bash
# Box 1 'primary' serve loop. System contract: model name exactly 'primary' at
# http://box1:8000/v1, bound 0.0.0.0, 262144 context, FP8 KV cache.
# Runs inside Ubuntu WSL2. Normally launched by run_primary.ps1, which copies
# this file + serving.env into ~ (with dos2unix) and executes it.
#
# DO NOT ADD, ever (verified upstream breakage):
#   --calculate-kv-scales          -> corrupts the FP8 KV cache on Qwen3.6/3.8's hybrid
#                                     linear/full-attention arch (vLLM issue #37554)
#   --kv-cache-dtype turboquant_*  -> asserts on this arch (vLLM issue #41560)
#   MTP speculative decoding flags -> deferred; broken upstream (vLLM issue #47194)
set -euo pipefail

# --- locate serving.env: repo layout first, then ~ (the copy run_primary.ps1 makes)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE=""
for c in "$SCRIPT_DIR/../serving.env" "$SCRIPT_DIR/serving.env" "$HOME/serving.env"; do
  if [ -f "$c" ]; then ENV_FILE="$c"; break; fi
done
if [ -z "$ENV_FILE" ]; then
  echo "serving.env not found (looked next to the script and in ~)" >&2
  exit 1
fi

first=1
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%$'\r'}"
  if [ "$first" = 1 ]; then line="${line#$'\xef\xbb\xbf'}"; first=0; fi
  case "$line" in ''|'#'*) continue ;; esac
  key="${line%%=*}"
  val="${line#*=}"
  printf -v "$key" '%s' "$val"
done < "$ENV_FILE"

: "${WSL_MODEL_DIR:?missing in serving.env}" "${SERVED_NAME:?}" "${PORT:?}" \
  "${MAX_MODEL_LEN:?}" "${KV_CACHE_DTYPE:?}"

RUNTIME="${RUNTIME:-vllm}"
case "$RUNTIME" in
  vllm|ninfer) ;;
  *) echo "RUNTIME=$RUNTIME in $ENV_FILE is neither vllm nor ninfer" >&2; exit 1 ;;
esac
if [ "$RUNTIME" = "ninfer" ]; then
  : "${NINFER_BIN:?missing in serving.env (RUNTIME=ninfer)}" \
    "${NINFER_MODEL:?missing in serving.env (RUNTIME=ninfer)}"
  NINFER_BIN="${NINFER_BIN/#\~/$HOME}"
  NINFER_MODEL="${NINFER_MODEL/#\~/$HOME}"
  CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"
  CHAT_TEMPLATE="${CHAT_TEMPLATE/#\~/$HOME}"
  SERVE_DRY_RUN="${SERVE_DRY_RUN:-}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"                   # -> --max-concurrency (NInfer default 1)
  NINFER_KV_CAPACITY="${NINFER_KV_CAPACITY:-$MAX_MODEL_LEN}"  # shared KV pool, tokens (or auto)
  NINFER_SPEC="${NINFER_SPEC:-}"                     # mtp | dflash | dflash2; unset = none
  NINFER_DRAFT_TOKENS="${NINFER_DRAFT_TOKENS:-}"     # MTP 1..5
  NINFER_LM_HEAD_DRAFT="${NINFER_LM_HEAD_DRAFT:-}"   # 1 -> --lm-head-draft
  NINFER_VISION="${NINFER_VISION:-}"                 # 1 -> --vision (image/video input)
  NINFER_PREFILL_CHUNK="${NINFER_PREFILL_CHUNK:-}"   # multiple of 128; NInfer default 1024
  NINFER_EXTRA_FLAGS="${NINFER_EXTRA_FLAGS:-}"       # raw extra flags, word-split like QUANT_FLAGS
  NINFER_CUDA_SYNC="${NINFER_CUDA_SYNC:-}"           # env var: spin (default) | blocking | yield | auto
  NINFER_SRC="${NINFER_SRC:-$HOME/ninfer}"
  NINFER_SRC="${NINFER_SRC/#\~/$HOME}"
  NINFER_OPT_FLAGS=()
  if [ -n "$MAX_NUM_SEQS" ]; then
    NINFER_OPT_FLAGS+=(--max-concurrency "$MAX_NUM_SEQS")
  fi
  if [ -n "$NINFER_SPEC" ]; then
    NINFER_OPT_FLAGS+=(--spec "$NINFER_SPEC")
  fi
  if [ -n "$NINFER_DRAFT_TOKENS" ]; then
    NINFER_OPT_FLAGS+=(--draft-tokens "$NINFER_DRAFT_TOKENS")
  fi
  if [ "$NINFER_LM_HEAD_DRAFT" = "1" ]; then
    NINFER_OPT_FLAGS+=(--lm-head-draft)
  fi
  if [ "$NINFER_VISION" = "1" ]; then
    NINFER_OPT_FLAGS+=(--vision)
  fi
  if [ -n "$NINFER_PREFILL_CHUNK" ]; then
    NINFER_OPT_FLAGS+=(--prefill-chunk "$NINFER_PREFILL_CHUNK")
  fi
  NINFER_TEMPLATE_FLAGS=()
  if [ -n "$CHAT_TEMPLATE" ]; then
    NINFER_TEMPLATE_FLAGS+=(--chat-template "$CHAT_TEMPLATE")
  fi
  # The one argv both paths use, as for vLLM. $NINFER_EXTRA_FLAGS is intentionally unquoted.
  # shellcheck disable=SC2206
  NINFER_CMD=("$NINFER_BIN" "$NINFER_MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --model-id "$SERVED_NAME"
    --max-context "$MAX_MODEL_LEN"
    --kv-capacity "$NINFER_KV_CAPACITY"
    --kv-dtype "$KV_CACHE_DTYPE"
    "${NINFER_OPT_FLAGS[@]}"
    $NINFER_EXTRA_FLAGS
    "${NINFER_TEMPLATE_FLAGS[@]}")

  if [ "$SERVE_DRY_RUN" = "1" ]; then
    echo "SERVE_DRY_RUN env=$ENV_FILE runtime=ninfer bin=$NINFER_BIN commit=${NINFER_COMMIT:-unrecorded} template=${CHAT_TEMPLATE:-artifact}"
    echo "SERVE_DRY_RUN argv: ${NINFER_CMD[*]}"
    printf 'SERVE_DRY_RUN quoted:'; printf ' %q' "${NINFER_CMD[@]}"; printf '\n'
    _rc=0
    if [ ! -x "$NINFER_BIN" ]; then
      echo "SERVE_DRY_RUN ninfer binary $NINFER_BIN MISSING or not executable - a real start exits 1 here" >&2
      _rc=1
    fi
    if [ ! -f "$NINFER_MODEL" ]; then
      echo "SERVE_DRY_RUN model file $NINFER_MODEL MISSING - a real start exits 1 here" >&2
      _rc=1
    fi
    if [ -n "$CHAT_TEMPLATE" ] && [ ! -f "$CHAT_TEMPLATE" ]; then
      _src="$(dirname "$ENV_FILE")/$(basename "$CHAT_TEMPLATE")"
      if [ -f "$_src" ]; then
        echo "SERVE_DRY_RUN chat template $CHAT_TEMPLATE not in place yet - run_primary.ps1 installs it from $_src at launch"
      else
        echo "SERVE_DRY_RUN chat template $CHAT_TEMPLATE MISSING, and no $_src beside the env file - a real start exits 1 here" >&2
        _rc=1
      fi
    fi
    exit "$_rc"
  fi

  if [ ! -x "$NINFER_BIN" ]; then
    echo "ninfer binary $NINFER_BIN (NINFER_BIN in $ENV_FILE) missing or not executable - build it per box1/README.md" >&2
    exit 1
  fi
  if [ ! -f "$NINFER_MODEL" ]; then
    echo "model file $NINFER_MODEL (NINFER_MODEL in $ENV_FILE) missing - stage and upgrade it (box1/ninfer/)" >&2
    exit 1
  fi
  if [ -n "$CHAT_TEMPLATE" ] && [ ! -f "$CHAT_TEMPLATE" ]; then
    echo "chat template $CHAT_TEMPLATE (CHAT_TEMPLATE in $ENV_FILE) missing - run_primary.ps1 copies box1/*.jinja into ~ at every launch" >&2
    exit 1
  fi
  # Provenance, logged and never fatal: a mismatch is reported, not refused, so a boot is
  # never held hostage to a bookkeeping line (swap_primary.ps1 and box1/tests/test_23 are
  # the gates that refuse it).
  _head="$(git -C "$NINFER_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ -n "${NINFER_COMMIT:-}" ] && [ "$_head" != "$NINFER_COMMIT" ]; then
    echo "$(date -Is) WARNING: $NINFER_SRC is at $_head, serving.env records NINFER_COMMIT=$NINFER_COMMIT"
  fi
  if [ -n "${NINFER_BIN_SHA256:-}" ]; then
    _bsha="$(sha256sum < "$NINFER_BIN" | cut -c1-64)"
    if [ "$_bsha" != "$NINFER_BIN_SHA256" ]; then
      echo "$(date -Is) WARNING: $NINFER_BIN sha256 $_bsha, serving.env records NINFER_BIN_SHA256=$NINFER_BIN_SHA256"
    fi
  fi
  if [ -n "$NINFER_CUDA_SYNC" ]; then export NINFER_CUDA_SYNC; fi
  echo "$(date -Is) serving $NINFER_MODEL as '$SERVED_NAME' on 0.0.0.0:$PORT with ninfer-serve (output -> ~/primary.log)"
  echo "$(date -Is) runtime=ninfer commit=$_head len=$MAX_MODEL_LEN kv=$KV_CACHE_DTYPE kv_capacity=$NINFER_KV_CAPACITY opt=${NINFER_OPT_FLAGS[*]} extra=$NINFER_EXTRA_FLAGS template=${CHAT_TEMPLATE:-artifact}"
  exec "${NINFER_CMD[@]}" >>"$HOME/primary.log" 2>&1
fi
# --- end of RUNTIME=ninfer; the vLLM path follows, unchanged -----------------------------
QUANT_FLAGS="${QUANT_FLAGS:-}"
# vLLM's own default is 0.92. It is IGNORED whenever KV_CACHE_MEMORY_BYTES is
# set (vllm/v1/worker/gpu_worker.py: kv_cache_memory_bytes skips the profiling
# path entirely and "does not respect the gpu_memory_utilization config"), which
# is how 262144 fits on this card - see the evidence block in serving.env.
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
WSL_MODEL_DIR="${WSL_MODEL_DIR/#\~/$HOME}"   # serving.env stores a literal ~
VLLM_VENV="${VLLM_VENV:-$HOME/vllm-env}"     # optional key; the venv primary runs from
VLLM_VENV="${VLLM_VENV/#\~/$HOME}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-}"           # optional key; unset = the model's own template
CHAT_TEMPLATE="${CHAT_TEMPLATE/#\~/$HOME}"
SERVE_DRY_RUN="${SERVE_DRY_RUN:-}"

# --- optional knobs: each is passed to vllm ONLY when set in serving.env -------
# Commenting a key out in serving.env removes its flag and restores vLLM's own
# default. `set -e` is why these are if/fi and not `[ -n .. ] && ..` (a false
# test as the last statement of the script body would exit the shell).
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"   # prefill chunk; sets peak activation
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"                       # concurrent sequences the scheduler allows
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-}"     # exact KV bytes; overrides GPU_MEM_UTIL
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-}"                   # weights streamed from host RAM (slow)
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-}"     # 0 -> --no-enable-prefix-caching
FLASHINFER_WORKSPACE_BYTES="${FLASHINFER_WORKSPACE_BYTES:-}"  # env var, default 394 MiB

OPT_FLAGS=()
if [ -n "$MAX_NUM_BATCHED_TOKENS" ]; then
  OPT_FLAGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi
if [ -n "$MAX_NUM_SEQS" ]; then
  OPT_FLAGS+=(--max-num-seqs "$MAX_NUM_SEQS")
fi
if [ -n "$KV_CACHE_MEMORY_BYTES" ]; then
  OPT_FLAGS+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
fi
if [ -n "$CPU_OFFLOAD_GB" ]; then
  OPT_FLAGS+=(--cpu-offload-gb "$CPU_OFFLOAD_GB")
fi
if [ "$ENABLE_PREFIX_CACHING" = "0" ]; then
  OPT_FLAGS+=(--no-enable-prefix-caching)
fi
if [ -n "$FLASHINFER_WORKSPACE_BYTES" ]; then
  export VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE="$FLASHINFER_WORKSPACE_BYTES"
fi
# Appended LAST, and only when the key is set, so an env file without it keeps the
# argv it has always had, flag for flag.
TEMPLATE_FLAGS=()
if [ -n "$CHAT_TEMPLATE" ]; then
  TEMPLATE_FLAGS+=(--chat-template "$CHAT_TEMPLATE")
fi

VLLM_CMD=(vllm serve "$WSL_MODEL_DIR"
  --served-model-name "$SERVED_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  $QUANT_FLAGS
  "${OPT_FLAGS[@]}"
  --reasoning-parser qwen3
  "${TEMPLATE_FLAGS[@]}")

if [ "$SERVE_DRY_RUN" = "1" ]; then
  echo "SERVE_DRY_RUN env=$ENV_FILE venv=$VLLM_VENV template=${CHAT_TEMPLATE:-vendor}"
  echo "SERVE_DRY_RUN argv: ${VLLM_CMD[*]}"
  printf 'SERVE_DRY_RUN quoted:'; printf ' %q' "${VLLM_CMD[@]}"; printf '\n'
  if [ ! -d "$WSL_MODEL_DIR" ]; then
    echo "SERVE_DRY_RUN model dir $WSL_MODEL_DIR MISSING - a real start exits 1 here" >&2
    exit 1
  fi
  if [ -n "$CHAT_TEMPLATE" ] && [ ! -f "$CHAT_TEMPLATE" ]; then
    _src="$(dirname "$ENV_FILE")/$(basename "$CHAT_TEMPLATE")"
    if [ -f "$_src" ]; then
      echo "SERVE_DRY_RUN chat template $CHAT_TEMPLATE not in place yet - run_primary.ps1 installs it from $_src at launch"
    else
      echo "SERVE_DRY_RUN chat template $CHAT_TEMPLATE MISSING, and no $_src beside the env file - a real start exits 1 here" >&2
      exit 1
    fi
  fi
  exit 0
fi

if [ ! -d "$WSL_MODEL_DIR" ]; then
  echo "model dir $WSL_MODEL_DIR missing - run setup_wsl_vllm.sh first" >&2
  exit 1
fi
if [ -n "$CHAT_TEMPLATE" ] && [ ! -f "$CHAT_TEMPLATE" ]; then
  echo "chat template $CHAT_TEMPLATE (CHAT_TEMPLATE in $ENV_FILE) missing - run_primary.ps1 copies box1/*.jinja into ~ at every launch" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VLLM_VENV/bin/activate"

export VLLM_WSL2_ENABLE_PIN_MEMORY=1

if [ -z "${CUDA_HOME:-}" ]; then
  for _c in "$VLLM_VENV"/lib/python*/site-packages/nvidia/cu13; do
    if [ -x "$_c/bin/nvcc" ]; then export CUDA_HOME="$_c"; break; fi
  done
fi
if [ -n "${CUDA_HOME:-}" ]; then export PATH="$CUDA_HOME/bin:$PATH"; fi

export MAX_JOBS="${MAX_JOBS:-3}"

echo "$(date -Is) serving $WSL_MODEL_DIR as '$SERVED_NAME' on 0.0.0.0:$PORT (output -> ~/primary.log)"
echo "$(date -Is) len=$MAX_MODEL_LEN kv=$KV_CACHE_DTYPE util=$GPU_MEM_UTIL opt=${OPT_FLAGS[*]} venv=$VLLM_VENV template=${CHAT_TEMPLATE:-vendor}"
exec "${VLLM_CMD[@]}" >>"$HOME/primary.log" 2>&1
