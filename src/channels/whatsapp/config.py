"""
WhatsApp channel configuration (Phase 40b).

All settings come from environment variables. Call `require_config()` to get a
validated config object; it raises `ConfigurationError` at startup if the channel
is enabled but required vars are missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


class ConfigurationError(Exception):
    """Raised when required WhatsApp env vars are absent."""


_REQUIRED_WHEN_ENABLED = [
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_WHATSAPP_FROM",
    "TWILIO_INVITE_CONTENT_SID",
    "TWILIO_NUDGE_CONTENT_SID",
    "PUBLIC_BASE_URL",
]


@dataclass(frozen=True)
class WhatsAppConfig:
    account_sid: str
    auth_token: str
    from_number: str           # e.g. "whatsapp:+14155238886"
    invite_content_sid: str
    nudge_content_sid: str
    public_base_url: str       # e.g. "https://abc.ngrok-free.app" — no trailing slash
    channel_enabled: bool
    mode: str                  # "echo" | "interview"
    signature_validation: bool # False only when TWILIO_SIGNATURE_VALIDATION=off
    quiet_hours: tuple[int, int]  # (start_hour, end_hour) in 24h, e.g. (22, 8)
    accept_voice_notes: bool
    debounce_seconds: int
    invite_text: str           # Freeform invite body; {topics} is substituted. Empty = use template.


def _parse_quiet_hours(raw: str) -> tuple[int, int]:
    parts = raw.strip().split("-")
    if len(parts) != 2:
        raise ConfigurationError(f"WHATSAPP_QUIET_HOURS must be HH-HH, got {raw!r}")
    return int(parts[0]), int(parts[1])


def load_config() -> WhatsAppConfig:
    """Load config from env without validation. Always succeeds."""
    return WhatsAppConfig(
        account_sid=os.environ.get("TWILIO_ACCOUNT_SID", ""),
        auth_token=os.environ.get("TWILIO_AUTH_TOKEN", ""),
        from_number=os.environ.get("TWILIO_WHATSAPP_FROM", ""),
        invite_content_sid=os.environ.get("TWILIO_INVITE_CONTENT_SID", ""),
        nudge_content_sid=os.environ.get("TWILIO_NUDGE_CONTENT_SID", ""),
        public_base_url=os.environ.get("PUBLIC_BASE_URL", "").rstrip("/"),
        channel_enabled=os.environ.get("WHATSAPP_CHANNEL_ENABLED", "false").lower() == "true",
        mode=os.environ.get("WHATSAPP_MODE", "echo").lower(),
        signature_validation=os.environ.get("TWILIO_SIGNATURE_VALIDATION", "on").lower() != "off",
        quiet_hours=_parse_quiet_hours(os.environ.get("WHATSAPP_QUIET_HOURS", "22-08")),
        accept_voice_notes=os.environ.get("WHATSAPP_ACCEPT_VOICE_NOTES", "true").lower() == "true",
        debounce_seconds=int(os.environ.get("WHATSAPP_DEBOUNCE_SECONDS", "8")),
        invite_text=os.environ.get(
            "WHATSAPP_INVITE_TEXT",
            "Hi! We're doing a quick research chat about {topics} — would love your take. "
            "Reply *START* whenever you're ready (takes about 5 min). Reply STOP to opt out.",
        ),
    )


def validate_if_enabled() -> None:
    """Call at server startup. Raises ConfigurationError if channel enabled but vars missing."""
    cfg = load_config()
    if not cfg.channel_enabled:
        return
    missing = [k for k in _REQUIRED_WHEN_ENABLED if not os.environ.get(k, "")]
    if missing:
        raise ConfigurationError(
            f"WHATSAPP_CHANNEL_ENABLED=true but required vars not set: {missing}"
        )
