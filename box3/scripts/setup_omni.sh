#!/usr/bin/env bash
# Box 3 — install the Omni runtime (mlx-vlm on Metal) and fetch the 4-bit model.
#
# Everything lives OUTSIDE the repo under $BOX3_HOME (default ~/AI/box3), mirroring
# Box 4's ComfyUI install directory: weights are never committed. Re-runnable; skips finished steps.
#
#   BOX3_HOME=~/AI/box3 OMNI_MODEL_REPO=<org/repo> [OMNI_MODEL_REVISION=<sha>] ./setup_omni.sh
set -euo pipefail

BOX3_HOME="${BOX3_HOME:-$HOME/AI/box3}"
MODEL_REPO="${OMNI_MODEL_REPO:-mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit}"
# Pinned revision of the default repo; another repo floats unless set.
if [ "$MODEL_REPO" = "mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit" ]; then
  MODEL_REVISION="${OMNI_MODEL_REVISION:-736a5aca22c2183bfb04534739fc8a6cd8422810}"
else MODEL_REVISION="${OMNI_MODEL_REVISION:-main}"; fi
MLX_VLM_VERSION="${MLX_VLM_VERSION:-0.6.17}"   # pin, do not float
PY="$BOX3_HOME/.venv/bin/python"
MODEL_DIR="$BOX3_HOME/models/$(basename "$MODEL_REPO")"

mkdir -p "$BOX3_HOME"/{models,media,logs}
echo "[setup] BOX3_HOME=$BOX3_HOME  model=$MODEL_REPO  mlx-vlm=$MLX_VLM_VERSION"

if [ ! -x "$PY" ]; then
  echo "[setup] creating venv (python 3.13)"
  uv venv --python 3.13 "$BOX3_HOME/.venv"
fi

echo "[setup] installing runtime"
# jinja2: transformers 5.x made it optional but chat templates need it; soundfile: audio decode
uv pip install --python "$PY" "mlx-vlm==$MLX_VLM_VERSION" "huggingface_hub>=1.0" jinja2 soundfile fastapi uvicorn httpx pytest
"$PY" -c "import mlx.core as mx, mlx_vlm; print('[setup] mlx', mx.__version__, 'mlx-vlm', mlx_vlm.__version__, 'metal:', mx.metal.is_available())"

if [ -f "$MODEL_DIR/config.json" ] && [ -f "$MODEL_DIR/model.safetensors.index.json" ]; then
  echo "[setup] model already present at $MODEL_DIR"
else
  echo "[setup] downloading $MODEL_REPO@$MODEL_REVISION -> $MODEL_DIR"
  "$BOX3_HOME/.venv/bin/hf" download "$MODEL_REPO" --revision "$MODEL_REVISION" --local-dir "$MODEL_DIR"
fi
du -sh "$MODEL_DIR"
echo "[setup] done"
