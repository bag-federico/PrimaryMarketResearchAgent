#!/usr/bin/env python3
"""
Render docs/sandbox-setup-checklist.md with current .env values.

Auth token is NEVER rendered — reference only.
Run after changing PUBLIC_BASE_URL or other env vars.

Usage:
    python3 scripts/render_sandbox_checklist.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "<not set — run ngrok first>")
TWILIO_WHATSAPP_FROM = os.environ.get("TWILIO_WHATSAPP_FROM", "<not set>")
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "<not set>")
TWILIO_INVITE_CONTENT_SID = os.environ.get("TWILIO_INVITE_CONTENT_SID", "<not set>")
TWILIO_NUDGE_CONTENT_SID = os.environ.get("TWILIO_NUDGE_CONTENT_SID", "<not set>")

content = f"""# Twilio WhatsApp Sandbox — Setup & Re-setup Checklist

## One-time (human)
1. Twilio Console → Messaging → Try it out → Send a WhatsApp message.
2. From your phone, WhatsApp "join <your-code>" to +1 415 523 8886.
   ⚠ Sandbox membership expires after 3 days — rejoin when replies stop.
   ⚠ Only joined numbers can receive messages (Error 63015 otherwise).
3. Have a second device join (needed for concurrent-respondent tests).

## Every time the tunnel URL rotates (human, ~1 min)
1. Run: ./scripts/start-whatsapp-tunnel.sh   → note HTTPS URL.
2. Update .env: PUBLIC_BASE_URL=<tunnel URL>  → restart server.
3. Re-run: python3 scripts/render_sandbox_checklist.py  → updates this file.
4. Console → Sandbox settings → Sandbox configuration:
   - "When a Message Comes in": {PUBLIC_BASE_URL}/api/webhooks/twilio/whatsapp  (POST)
   - "Status callback URL":     {PUBLIC_BASE_URL}/api/webhooks/twilio/status
   ⚠ Signature validation uses this EXACT URL — any mismatch = 403 on every webhook.
   Tip: an ngrok reserved domain eliminates this step entirely.

## Current values (auto-rendered — do not edit by hand)
- PUBLIC_BASE_URL:          {PUBLIC_BASE_URL}
- Webhook URL:              {PUBLIC_BASE_URL}/api/webhooks/twilio/whatsapp
- Status callback URL:      {PUBLIC_BASE_URL}/api/webhooks/twilio/status
- From number:              {TWILIO_WHATSAPP_FROM}
- Account SID:              {TWILIO_ACCOUNT_SID}
- Invite Content SID:       {TWILIO_INVITE_CONTENT_SID}
- Nudge Content SID:        {TWILIO_NUDGE_CONTENT_SID}
- Auth token:               (see .env — never rendered here)

## Verification sequence (human, per phase gate)
1. Send "hello" from joined phone → webhook hits, signature valid (check server logs).
2. Echo reply arrives on phone within a few seconds.
3. Replay a captured payload via curl with the same MessageSid → dedup fires (no second reply).
4. Console → Monitor → Logs → Messaging: zero delivery errors.

## Sandbox constraints (affect tests)
- Business-initiated = pre-approved canned templates only; custom templates prod-only.
- Rate limit: 1 message / 3 seconds — sender enforces ≥3s spacing between parts.
- "join <code>" itself opens a 24h freeform window — test freeform right after joining.
- Trial accounts: 100 free WhatsApp messages; standard pricing after.
- Spain (+34): no known sandbox country restrictions.
"""

out = Path(__file__).parent.parent / "docs" / "sandbox-setup-checklist.md"
out.write_text(content)
print(f"Rendered → {out}")
print(f"  Webhook: {PUBLIC_BASE_URL}/api/webhooks/twilio/whatsapp")
