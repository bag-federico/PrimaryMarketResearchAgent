#!/usr/bin/env bash
# start-whatsapp-tunnel.sh — Start an ngrok tunnel for WhatsApp webhook development.
#
# Usage:
#   ./scripts/start-whatsapp-tunnel.sh [--port 8000]
#
# After the tunnel starts:
#   1. Copy the HTTPS URL printed below.
#   2. Set PUBLIC_BASE_URL=<that URL> in your .env and restart the server.
#   3. In Twilio Console → Messaging → Try it out → Send a WhatsApp message
#      → Sandbox Configuration, set:
#        "When a Message Comes in" → <URL>/api/webhooks/twilio/whatsapp  (POST)
#        "Status callback URL"     → <URL>/api/webhooks/twilio/status
#   NOTE: Signature validation uses this exact URL — a mismatch causes 403 on every webhook.
#   TIP:  Use a reserved ngrok domain to avoid having to update the console on every restart.

set -euo pipefail

PORT="${1:-8000}"
# Override with second arg: ./start-whatsapp-tunnel.sh --port 9000
for arg in "$@"; do
  case $arg in
    --port=*) PORT="${arg#*=}" ;;
    --port)   shift; PORT="$1" ;;
  esac
done

if ! command -v ngrok &>/dev/null; then
  echo "Error: ngrok not found. Install from https://ngrok.com/download"
  exit 1
fi

echo "Starting ngrok tunnel on port ${PORT}..."
echo "==========================================="
echo "After startup, update .env:"
echo "  PUBLIC_BASE_URL=<the https URL below>"
echo ""
echo "Webhook path: <URL>/api/webhooks/twilio/whatsapp"
echo "Status path:  <URL>/api/webhooks/twilio/status"
echo "==========================================="
echo ""

ngrok http "${PORT}"
