#!/usr/bin/env bash
# Box 3 — stop engine + adapter started by run_omni.sh.
# launchd-managed copies (install_service.sh) restart themselves within seconds of a kill, so
# for those this script stops them through launchctl instead (as root), or says exactly how.
LABELS="ai.feiwa.box3.omni ai.feiwa.box3.engine"   # adapter first, so it stops taking requests
managed=""
for l in $LABELS; do
  if launchctl print "system/$l" >/dev/null 2>&1; then managed="$managed system/$l"
  elif launchctl print "gui/$(id -u)/$l" >/dev/null 2>&1; then managed="$managed gui/$(id -u)/$l"
  fi
done
if [ -n "$managed" ]; then
  echo "launchd-managed:$managed - KeepAlive restarts a killed process, so nothing is killed here."
  if [ "$(id -u)" -eq 0 ]; then
    for target in $managed; do
      launchctl bootout "$target" && echo "booted out $target (stays down until next boot)"
    done
    echo "start again: launchctl bootstrap system /Library/LaunchDaemons/ai.feiwa.box3.engine.plist (then .omni)"
    exit 0
  fi
  echo "  stop until next boot:  sudo box3/scripts/stop_omni.sh"
  echo "  restart in place:      sudo launchctl kickstart -k system/ai.feiwa.box3.engine   (then .omni)"
  echo "  remove the service:    sudo box3/scripts/uninstall_service.sh --boot"
  exit 1
fi
# TERM first, then KILL after a grace period: uvicorn drains in-flight requests on
# TERM and a long prefill can hold the engine for minutes.
PAT_ENGINE="(mlx_vlm.server|engine.py) --model"
PAT_ADAPTER="uvicorn main:app --app-dir .*box3/adapter"
for pat in "$PAT_ENGINE" "$PAT_ADAPTER"; do
  if pgrep -f "$pat" >/dev/null; then
    pkill -f "$pat"
    for i in 1 2 3 4 5 6; do pgrep -f "$pat" >/dev/null || break; sleep 1; done
    pgrep -f "$pat" >/dev/null && { pkill -9 -f "$pat"; sleep 1; echo "killed (SIGKILL): $pat"; } || echo "stopped: $pat"
  else
    echo "not running: $pat"
  fi
done
