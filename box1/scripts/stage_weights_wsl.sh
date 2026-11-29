#!/usr/bin/env bash
# Box 1: copy a STAGED artifact from the Windows staging dir onto WSL ext4 and verify it.
# Run INSIDE the Ubuntu distro, like setup_wsl_vllm.sh (no sudo, no GPU, no venv):
#   bash /mnt/c/Users/<user>/Documents/FeiwaAI/box1/scripts/stage_weights_wsl.sh <env-file>
# <env-file> is a WSL path or a Windows one (C:\...\serving.qwen38.env is translated to
# /mnt/c/...); default: the repo's box1/serving.env. STAGE_CHECK_ONLY=1 in the environment
# runs every precondition, prints the plan and stops before copying anything.
#
# Exit: 0 copied (or already present) and verified; 1 verification failed (a new copy is
# left at <dest>.partial for inspection and NOT renamed); 2 precondition failed, nothing
# copied; 3 refused, nothing touched.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_CHECK_ONLY="${STAGE_CHECK_ONLY:-}"

to_wsl_path() {  # C:\x -> /mnt/c/x (same sed as setup_wsl_vllm.sh); others unchanged
  printf '%s' "$1" | sed -E 's#^([A-Za-z]):#/mnt/\L\1#; s#\\#/#g'
}

# --- parse KEY=VALUE into <prefix>KEY, tolerating CRLF line endings, a UTF-8 BOM, blank
# lines and # comments - the serve_primary.sh loop (see its note on why the BOM strip is not
# cosmetic), with a prefix so two env files can be read side by side, and non-identifier
# keys skipped instead of aborting the script under `set -e`.
parse_env() {
  local file="$1" prefix="$2" line key first=1
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    if [ "$first" = 1 ]; then line="${line#$'\xef\xbb\xbf'}"; first=0; fi
    case "$line" in ''|'#'*) continue ;; esac
    key="${line%%=*}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    printf -v "${prefix}${key}" '%s' "${line#*=}"
  done < "$file"
}

canon() { realpath -m -- "${1/#\~/$HOME}"; }
now() { date +%s.%N; }
secs() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.1f", b - a }'; }

ENV_FILE="${1:-$SCRIPT_DIR/../serving.env}"
case "$ENV_FILE" in [A-Za-z]:\\*|[A-Za-z]:/*) ENV_FILE="$(to_wsl_path "$ENV_FILE")" ;; esac
[ -f "$ENV_FILE" ] || { echo "env file $ENV_FILE not found" >&2; exit 2; }
parse_env "$ENV_FILE" CFG_
: "${CFG_STAGING_DIR:?STAGING_DIR missing in $ENV_FILE}" \
  "${CFG_WSL_MODEL_DIR:?WSL_MODEL_DIR missing in $ENV_FILE}"
STAGING="$(to_wsl_path "$CFG_STAGING_DIR")"
DEST="$(canon "$CFG_WSL_MODEL_DIR")"
SUMS="$STAGING/sha256sums.txt"
echo "$(date -Is) stage_weights_wsl.sh env=$ENV_FILE"
echo "  artifact ${CFG_MODEL_ARTIFACT:-<MODEL_ARTIFACT not set>}"
echo "  staging  $STAGING"
echo "  dest     $DEST"

# --- refuse: never copy over (or next to, as .partial) the weights being served ----------
case "$DEST" in /mnt/*) echo "REFUSED: dest $DEST is on a Windows mount - weights live on ext4" >&2; exit 3 ;; esac
served_pids="$(pgrep -f '[v]llm serve' || true)"
if [ -n "$served_pids" ]; then
  live_dirs=()
  for pid in $served_pids; do
    # the argument after `serve` in the engine's own argv
    d="$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | awk 'f{print; exit} $0=="serve"{f=1}')" || true
    [ -n "$d" ] && live_dirs+=("$d")
  done
  for live_env in "$SCRIPT_DIR/../serving.env" "$HOME/serving.env"; do
    if [ -f "$live_env" ]; then
      unset LIVE_WSL_MODEL_DIR
      parse_env "$live_env" LIVE_
      [ -n "${LIVE_WSL_MODEL_DIR:-}" ] && live_dirs+=("$LIVE_WSL_MODEL_DIR")
    fi
  done
  for d in "${live_dirs[@]}"; do
    if [ "$(canon "$d")" = "$DEST" ]; then
      echo "REFUSED: $DEST is the directory being served (vllm serve pid(s) $(echo $served_pids)," \
           "live dir $d) - never stage over the weights primary is running on" >&2
      exit 3
    fi
  done
  echo "  guard    vllm serve running (pid $(echo $served_pids)); its dirs ${live_dirs[*]} != dest - OK"
else
  echo "  guard    no vllm serve running"
fi
ninfer_pids="$(pgrep -x ninfer-serve || true)"
if [ -n "$ninfer_pids" ]; then
  ninfer_dirs=()
  for pid in $ninfer_pids; do
    f="$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | sed -n 2p)" || true
    if [ -n "$f" ]; then
      case "$f" in
        /*) ;;
        *) f="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)/$f" ;;
      esac
      ninfer_dirs+=("$(dirname -- "$f")")
    fi
  done
  for live_env in "$SCRIPT_DIR/../serving.env" "$HOME/serving.env"; do
    if [ -f "$live_env" ]; then
      unset LIVE_RUNTIME LIVE_NINFER_MODEL LIVE_WSL_MODEL_DIR
      parse_env "$live_env" LIVE_
      if [ "${LIVE_RUNTIME:-vllm}" = "ninfer" ]; then
        if [ -n "${LIVE_NINFER_MODEL:-}" ]; then
          ninfer_dirs+=("$(dirname -- "$(canon "$LIVE_NINFER_MODEL")")")
        fi
        if [ -n "${LIVE_WSL_MODEL_DIR:-}" ]; then
          ninfer_dirs+=("$LIVE_WSL_MODEL_DIR")
        fi
      fi
    fi
  done
  for d in "${ninfer_dirs[@]}"; do
    if [ "$(canon "$d")" = "$DEST" ]; then
      echo "REFUSED: $DEST is the directory being served (ninfer-serve pid(s) $(echo $ninfer_pids)," \
           "live dir $d) - never stage over the weights primary is running on" >&2
      exit 3
    fi
  done
  echo "  guard    ninfer-serve running (pid $(echo $ninfer_pids)); its dirs ${ninfer_dirs[*]} != dest - OK"
fi

# --- preconditions ------------------------------------------------------------------------
if [ ! -f "$SUMS" ]; then
  echo "FAIL: $SUMS not found - run box1/scripts/verify_staged_weights.py --env-file <this env>" \
       "on the Windows side first; nothing is staged unverified" >&2
  exit 2
fi
lfs_n=$(grep -cE '^[0-9a-f]{64}  ' "$SUMS" || true)
SIZE_RE='^# size [0-9]+  '
BLOB_RE='^# gitblob [0-9a-f]{40}  '
size_n=$(grep -cE "$SIZE_RE" "$SUMS" || true)
blob_n=$(grep -cE "$BLOB_RE" "$SUMS" || true)
echo "  sums     $SUMS ($lfs_n sha256, $size_n sizes, $blob_n git blobs)"
if [ "$lfs_n" = 0 ] && [ "$size_n" = 0 ]; then
  echo "FAIL: $SUMS holds no sha256 and no size lines" >&2; exit 2
fi

complete=0
if [ -f "$DEST/config.json" ] && compgen -G "$DEST/*.safetensors" >/dev/null; then complete=1; fi
if [ "$complete" = 1 ]; then
  plan="dest already holds config.json + safetensors: skip the copy, verify $DEST"
elif [ -e "$DEST" ]; then
  echo "FAIL: $DEST exists but has no config.json + *.safetensors - move it aside (it is not" \
       "removed automatically) and re-run" >&2
  exit 2
elif [ ! -d "$STAGING" ]; then
  echo "FAIL: staging dir $STAGING not found - run download_model_staging.ps1 -EnvFile first" >&2
  exit 2
else
  need_kb=$(du -sk "$STAGING" | cut -f1)
  free_kb=$(df -Pk "$(dirname "$DEST")" 2>/dev/null | awk 'NR==2 {print $4}' || true)
  [ -n "$free_kb" ] || free_kb=$(df -Pk "$HOME" | awk 'NR==2 {print $4}')
  if [ "$free_kb" -le "$need_kb" ]; then
    echo "FAIL: $STAGING needs $need_kb KiB, only $free_kb KiB free on the dest filesystem" >&2
    exit 2
  fi
  plan="copy $STAGING -> $DEST.partial ($need_kb KiB; $free_kb KiB free), verify, rename to $DEST"
fi
echo "  plan     $plan"
if [ "$STAGE_CHECK_ONLY" = "1" ]; then
  echo "STAGE_CHECK_ONLY=1: preconditions passed, nothing copied"
  exit 0
fi

# --- copy -----------------------------------------------------------------------------------
TARGET="$DEST"
if [ "$complete" = 0 ]; then
  TARGET="$DEST.partial"
  rm -rf "$TARGET"
  mkdir -p "$TARGET"
  t0=$(now)
  cp -r "$STAGING/." "$TARGET/"
  t1=$(now)
  bytes=$(du -sb "$TARGET" | cut -f1)
  echo "copied $bytes bytes in $(secs "$t0" "$t1") s" \
       "($(awk -v b="$bytes" -v a="$t0" -v c="$t1" 'BEGIN { printf "%.0f", b / 1e6 / (c - a) }') MB/s)"
fi

# --- verify ---------------------------------------------------------------------------------
fail=0
t0=$(now)
if [ "$lfs_n" -gt 0 ]; then
  if (cd "$TARGET" && sha256sum -c "$SUMS"); then
    echo "sha256: $lfs_n/$lfs_n OK"
  else
    echo "sha256: FAILED (see the lines above)"; fail=1
  fi
fi
size_bad=0
while read -r _hash _tag n path; do
  f="$TARGET/$path"
  if [ ! -f "$f" ]; then echo "$path: MISSING"; size_bad=$((size_bad + 1)); continue; fi
  got=$(stat -c %s -- "$f")
  if [ "$got" != "$n" ]; then echo "$path: SIZE $got != $n"; size_bad=$((size_bad + 1)); fi
done < <(grep -E "$SIZE_RE" "$SUMS")
echo "sizes: $((size_n - size_bad))/$size_n OK"
[ "$size_bad" = 0 ] || fail=1
blob_bad=0
while read -r _hash _tag want path; do
  f="$TARGET/$path"
  if [ ! -f "$f" ]; then echo "$path: MISSING"; blob_bad=$((blob_bad + 1)); continue; fi
  got=$( (printf 'blob %s\0' "$(stat -c %s -- "$f")"; cat -- "$f") | sha1sum | cut -d' ' -f1)
  if [ "$got" != "$want" ]; then echo "$path: GITBLOB $got != $want"; blob_bad=$((blob_bad + 1)); fi
done < <(grep -E "$BLOB_RE" "$SUMS")
echo "git blobs: $((blob_n - blob_bad))/$blob_n OK"
[ "$blob_bad" = 0 ] || fail=1
t1=$(now)
echo "verified $TARGET in $(secs "$t0" "$t1") s"

if [ "$fail" != 0 ]; then
  if [ "$TARGET" != "$DEST" ]; then
    echo "FAIL: the copy does not match $SUMS - left at $TARGET, NOT renamed to $DEST" >&2
  else
    echo "FAIL: the existing $DEST does not match $SUMS - move it aside and re-run" >&2
  fi
  exit 1
fi
if [ "$TARGET" != "$DEST" ]; then
  mkdir -p "$(dirname "$DEST")"
  mv "$TARGET" "$DEST"
  echo "renamed $TARGET -> $DEST"
fi
echo "$(date -Is) PASS: $DEST verified against $SUMS"
