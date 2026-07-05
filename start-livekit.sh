#!/usr/bin/env bash
# Start LiveKit server for local macOS development.
#
# --node-ip 127.0.0.1 is passed on the CLI because --dev mode overrides
# rtc.node_ip set in config files. The CLI flag always wins.
# This routes all WebRTC through loopback, bypassing the macOS Application
# Firewall which blocks non-loopback UDP for unsigned binaries.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: .env not found at $ENV_FILE" >&2
  exit 1
fi

# Load only the LiveKit keys from .env (avoid polluting the shell env)
LIVEKIT_API_KEY=$(grep -E '^LIVEKIT_API_KEY=' "$ENV_FILE" | cut -d= -f2-)
LIVEKIT_API_SECRET=$(grep -E '^LIVEKIT_API_SECRET=' "$ENV_FILE" | cut -d= -f2-)

if [[ -z "$LIVEKIT_API_KEY" || -z "$LIVEKIT_API_SECRET" ]]; then
  echo "ERROR: LIVEKIT_API_KEY or LIVEKIT_API_SECRET missing from .env" >&2
  exit 1
fi

pkill -f livekit-server 2>/dev/null || true
sleep 0.5

echo "Starting LiveKit server (node-ip=127.0.0.1, port=7880)..."
exec livekit-server \
  --dev \
  --node-ip 127.0.0.1 \
  --keys "${LIVEKIT_API_KEY}: ${LIVEKIT_API_SECRET}"
