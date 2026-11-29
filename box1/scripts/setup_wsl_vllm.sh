#!/usr/bin/env bash
# Box 1: install vLLM (pinned 0.29.0) inside Ubuntu WSL2 and stage the weights on ext4.
# Run INSIDE the Ubuntu distro AFTER admin_setup_box1.ps1 + reboot + write_wslconfig.ps1:
#   bash /mnt/c/Users/<user>/Documents/FeiwaAI/box1/scripts/setup_wsl_vllm.sh
# (If this file was checked out with CRLF endings, run: sed -i 's/\r$//' <this file> first.)
# Artifact, staging dir and destination come from ../serving.env (the single source
# of truth) - swapping the artifact there is enough; nothing is hard-coded here.
set -euo pipefail

# --- serving.env (same CRLF-tolerant parser as serve_primary.sh) ---------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Candidate list matches serve_primary.sh: the repo layout first, then a copy
# next to the script or in ~ (post_reboot_setup.ps1 copies both files into ~ and
# runs this from there, where "$SCRIPT_DIR/.." is /home and has no serving.env).
ENV_FILE=""
for c in "$SCRIPT_DIR/../serving.env" "$SCRIPT_DIR/serving.env" "$HOME/serving.env"; do
  if [ -f "$c" ]; then ENV_FILE="$c"; break; fi
done
[ -n "$ENV_FILE" ] || { echo "serving.env not found (looked next to the script and in ~)" >&2; exit 1; }
first=1
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%$'\r'}"
  if [ "$first" = 1 ]; then line="${line#$'\xef\xbb\xbf'}"; first=0; fi
  case "$line" in ''|'#'*) continue ;; esac
  printf -v "${line%%=*}" '%s' "${line#*=}"
done < "$ENV_FILE"
: "${STAGING_DIR:?missing in serving.env}" "${WSL_MODEL_DIR:?missing in serving.env}"
DEST="${WSL_MODEL_DIR/#\~/$HOME}"
# Windows staging path -> WSL mount: C:\models\staging\X -> /mnt/c/models/staging/X
STAGING="$(printf '%s' "$STAGING_DIR" | sed -E 's#^([A-Za-z]):#/mnt/\L\1#; s#\\#/#g')"
echo "serving.env: staging=$STAGING dest=$DEST"

echo "== [1/5] apt packages =="
sudo apt-get update
sudo apt-get install -y build-essential python3-venv python3-dev curl

echo "== [2/5] uv (Astral installer) =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "== [3/5] vLLM venv =="
# Do NOT preinstall torch. The 'uv pip install vllm ... --torch-backend=auto' below lets
# vLLM's resolver pick the matching torch build, and the wheels BUNDLE the CUDA
# runtime (CUDA >= 12.8 is required for sm_120 Blackwell; the wheel provides
# the runtime, the Windows driver provides the kernel interface via /usr/lib/wsl).
if [ ! -d "$HOME/vllm-env" ]; then
  uv venv "$HOME/vllm-env"
fi
# shellcheck disable=SC1091
source "$HOME/vllm-env/bin/activate"
uv pip install "vllm==0.29.0" --torch-backend=auto

echo "== [3b/5] CUDA toolkit consistency (needed by JIT-compiled kernels) =="
uv pip install "nvidia-cuda-nvcc==13.2.*" "nvidia-cuda-crt==13.2.*" "nvidia-nvvm==13.2.*"
for CU in "$HOME"/vllm-env/lib/python*/site-packages/nvidia/cu13; do
  [ -d "$CU" ] || continue
  [ -e "$CU/lib64" ] || ln -s lib "$CU/lib64"
  # unversioned sonames for every wheel lib: the linker wants -lcudart, -lcublas,
  # -lcublasLt ... but the wheels only ship libX.so.13
  ( cd "$CU/lib" && for f in lib*.so.*; do
      case "$f" in *.a) continue;; esac
      b="${f%%.so.*}"; [ -e "$b.so" ] || ln -s "$f" "$b.so"
    done )
  mkdir -p "$CU/lib/stubs"
  [ -e "$CU/lib/stubs/libcuda.so" ] || ln -s /usr/lib/wsl/lib/libcuda.so.1 "$CU/lib/stubs/libcuda.so"
  echo "CUDA toolkit links in place: $CU"
done

echo "== [4/5] GPU verification =="
# The Windows NVIDIA driver is mounted into WSL under /usr/lib/wsl. On a
# Blackwell-capable (R580+) driver the mount includes nvmdi.inf_amd64_*:
if ls -d /usr/lib/wsl/drivers/nvmdi.inf_amd64_* >/dev/null 2>&1; then
  echo "driver mount OK:"
  ls -d /usr/lib/wsl/drivers/nvmdi.inf_amd64_*
else
  echo "WARN: no /usr/lib/wsl/drivers/nvmdi.inf_amd64_* - the Windows driver may still be pre-R580"
  echo "      (576.88 was installed; Game Ready 616.64 is current). Update it on the Windows side."
fi
python - <<'PY'
import torch
assert torch.cuda.is_available(), (
    "CUDA not available inside WSL. Check, in order: "
    "(1) Windows NVIDIA driver is R580+ (nvidia-smi on the WINDOWS side); "
    "(2) ls /usr/lib/wsl/lib shows libcuda.so; "
    "(3) if init still fails, prepend the WSL driver libs and retry: "
    "export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH")
cap = torch.cuda.get_device_capability()
assert cap == (12, 0), f"expected compute capability (12, 0) / sm_120 RTX 5090, got {cap}"
x = torch.randn(64, 64, device="cuda")
s = (x @ x).sum().item()
print(f"GPU OK: {torch.cuda.get_device_name(0)}, capability {cap}, matmul checksum {s:.2f}")
PY

echo "== [5/5] model weights on ext4 =="
# Weights MUST live on the WSL ext4 filesystem (~/models), NEVER be served from
# /mnt/c (the 9p mount is far too slow). Copied once from the Windows staging
# dir (download_model_staging.ps1 fills it). The copy goes to DEST.partial and
# is renamed only on success, so an interrupted copy never masquerades as done.
if [ -f "$DEST/config.json" ] && [ -n "$(ls "$DEST"/*.safetensors 2>/dev/null)" ]; then
  echo "weights already present at $DEST - skipping copy"
elif [ -d "$STAGING" ]; then
  echo "copying $STAGING -> $DEST (~20 GiB over 9p - takes a while)..."
  rm -rf "$DEST.partial"
  mkdir -p "$DEST.partial"
  cp -r "$STAGING/." "$DEST.partial/"
  mkdir -p "$(dirname "$DEST")"
  mv "$DEST.partial" "$DEST"
  echo "copy complete"
else
  echo "WARN: staging dir $STAGING not found."
  echo "      Run box1/scripts/download_model_staging.ps1 on the Windows side (it may"
  echo "      still be in progress), then re-run this script - earlier steps are idempotent."
fi

echo ""
echo "Setup complete. Next: run serve_primary.sh (from Windows: box1/scripts/run_primary.ps1,"
echo "which copies it into ~ with LF endings and launches it)."
