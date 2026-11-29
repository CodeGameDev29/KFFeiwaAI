#!/usr/bin/env bash
# Box 3 — register engine + adapter with launchd so they start automatically and
# restart on failure.
#
#   ./install_service.sh          LaunchAgent (no sudo): starts at LOGIN of this user
#   sudo ./install_service.sh --boot
#                                 LaunchDaemon: starts at BOOT, before login, as this
#                                 user — the "survives an unattended reboot" criterion.
#                                 HUMAN ACTION (needs admin).
#   ... [--boot] --only <svc>     install that ONE service (e.g. `sudo ./install_service.sh --boot
#                                 --only memguard`) and leave every other daemon untouched - a full
#                                 run boots out and restarts omni.
# Uninstall: ./uninstall_service.sh [--boot]
set -euo pipefail
BOX3_HOME="${BOX3_HOME:-$HOME/AI/box3}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_REPO="${OMNI_MODEL_REPO:-mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit}"
MODEL_DIR="${OMNI_MODEL_DIR:-$BOX3_HOME/models/$(basename "$MODEL_REPO")}"
# The Box 3 `primary` replica (the design review) and the permanent memory guard.
PRIMARY_MODEL_DIR="${PRIMARY_MODEL_DIR:-$BOX3_HOME/models/Qwen3.8-27B-4bit}"
PRIMARY_MAX_CONTEXT="${PRIMARY_MAX_CONTEXT:-49152}"
PRIMARY_MAX_INFLIGHT="${PRIMARY_MAX_INFLIGHT:-2}"
PRIMARY_IDLE_UNLOAD_S="${PRIMARY_IDLE_UNLOAD_S:-0}"
PRIMARY_APC="${PRIMARY_APC:-0}"   # 1 = mlx-vlm APC (exact prefix snapshots, 2 entries) on the replica engine; FAILED beside omni, keep 0
# The replica plist's ADAPTER_MODEL_DESCRIPTION names its model by ONE rule, copied identically into
# install_service.sh and switch_primary_replica.sh (box3/tests/test_23 compares the two bodies):
primary_model_label() {   # .../Qwen3.8-27B-4bit -> "Qwen3.8-27B (4-bit MLX)"; no -<N>bit suffix: the basename verbatim
  local b="${1%/}"; b="${b##*/}"
  if [[ "$b" =~ ^(.+)-([0-9]+)bit$ ]]; then echo "${BASH_REMATCH[1]} (${BASH_REMATCH[2]}-bit MLX)"; else echo "$b"; fi
}
SERVICES="engine omni memguard"
if [ -f "$PRIMARY_MODEL_DIR/config.json" ]; then
  SERVICES="$SERVICES primary-engine primary"
else
  echo "no primary replica model at $PRIMARY_MODEL_DIR - installing omni and memguard only"
fi
PY="$BOX3_HOME/.venv/bin/python"
MODE="${1:-agent}"
ONLY=""
if [ "$MODE" = "--only" ]; then MODE=agent; ONLY="${2:?--only needs a service name}"
elif [ "${2:-}" = "--only" ]; then ONLY="${3:?--only needs a service name}"; fi

if [ "$MODE" = "--boot" ]; then
  [ "$(id -u)" = 0 ] || { echo "--boot needs sudo"; exit 1; }
  USER_NAME="${SUDO_USER:?run with sudo, not as root login}"
  HOME_DIR=$(eval echo "~$USER_NAME")
  BOX3_HOME="${BOX3_HOME/#$HOME/$HOME_DIR}"; MODEL_DIR="${MODEL_DIR/#$HOME/$HOME_DIR}"; PY="${PY/#$HOME/$HOME_DIR}"
  PRIMARY_MODEL_DIR="${PRIMARY_MODEL_DIR/#$HOME/$HOME_DIR}"
  DEST=/Library/LaunchDaemons; DOMAIN=system
  USERNAME_XML="<key>UserName</key><string>$USER_NAME</string>"
  # Retire the login-time LaunchAgent first: left in place, the next login starts a second
  # engine + adapter that cannot bind 8002/8001 and KeepAlive respawns them forever.
  USER_UID=$(id -u "$USER_NAME")
  for svc in primary primary-engine omni engine memguard; do
    label="ai.feiwa.box3.$svc"
    if launchctl print "gui/$USER_UID/$label" >/dev/null 2>&1; then
      launchctl bootout "gui/$USER_UID/$label" 2>/dev/null || true
      for i in $(seq 1 30); do launchctl print "gui/$USER_UID/$label" >/dev/null 2>&1 || break; sleep 1; done
      echo "retired LaunchAgent gui/$USER_UID/$label"
    fi
    rm -f "$HOME_DIR/Library/LaunchAgents/$label.plist"
  done
else
  HOME_DIR="$HOME"; DEST="$HOME/Library/LaunchAgents"; DOMAIN="gui/$(id -u)"; USERNAME_XML=""
fi
if [ -n "$ONLY" ]; then
  case " $SERVICES " in
    *" $ONLY "*) SERVICES="$ONLY" ;;
    *) echo "--only $ONLY: not one of: $SERVICES"; exit 1 ;;
  esac
fi
# Fills __PRIMARY_MODEL_LABEL__ in the replica plist template (only the basename is read).
PRIMARY_MODEL_LABEL="$(primary_model_label "$PRIMARY_MODEL_DIR")"
mkdir -p "$DEST" "$BOX3_HOME/logs"

for svc in $SERVICES; do
  label="ai.feiwa.box3.$svc"
  sed -e "s|__PY__|$PY|g" -e "s|__PRIMARY_MODEL_DIR__|$PRIMARY_MODEL_DIR|g" -e "s|__MODEL_DIR__|$MODEL_DIR|g" \
      -e "s|__PRIMARY_MODEL_LABEL__|$PRIMARY_MODEL_LABEL|g" \
      -e "s|__BOX3_HOME__|$BOX3_HOME|g" -e "s|__PRIMARY_MAX_CONTEXT__|$PRIMARY_MAX_CONTEXT|g" \
      -e "s|__PRIMARY_MAX_INFLIGHT__|$PRIMARY_MAX_INFLIGHT|g" -e "s|__PRIMARY_IDLE_UNLOAD_S__|$PRIMARY_IDLE_UNLOAD_S|g" -e "s|__PRIMARY_APC__|$PRIMARY_APC|g" \
      -e "s|__REPO__|$REPO|g" -e "s|__HOME__|$HOME_DIR|g" -e "s|__USERNAME__|$USERNAME_XML|g" \
      "$REPO/box3/launchd/$label.plist.template" > "$DEST/$label.plist"
  plutil -lint "$DEST/$label.plist" >/dev/null
  launchctl bootout "$DOMAIN/$label" 2>/dev/null || true
  # bootout is asynchronous (uvicorn drains on TERM); bootstrap races it and fails with I/O error 5
  for i in $(seq 1 30); do launchctl print "$DOMAIN/$label" >/dev/null 2>&1 || break; sleep 1; done
  launchctl bootstrap "$DOMAIN" "$DEST/$label.plist"
  echo "installed $DEST/$label.plist -> $DOMAIN"
done
launchctl print "$DOMAIN/ai.feiwa.box3.omni" | grep -E "state|pid" | head -3 || true
echo "logs: $BOX3_HOME/logs/{engine,adapter}.log ; check: curl -s http://127.0.0.1:8001/health"
