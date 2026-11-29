#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--boot" ]; then DEST=/Library/LaunchDaemons; DOMAIN=system; else DEST="$HOME/Library/LaunchAgents"; DOMAIN="gui/$(id -u)"; fi
for svc in primary primary-engine omni engine memguard; do
  label="ai.feiwa.box3.$svc"
  launchctl bootout "$DOMAIN/$label" 2>/dev/null && echo "stopped $label" || true
  rm -f "$DEST/$label.plist"
done
