"""
WhatsApp outbound message sender (Phase 40b).

Design decisions (locked in Phase 40b):
- Twilio REST client is synchronous → wrapped in asyncio.to_thread() for async contexts.
- Long messages (>1500 chars) are split on sentence boundaries; sequential sends have
  ≥3s spacing to respect the sandbox rate limit (1 msg/3s).
- Quiet hours apply to TEMPLATE sends only; freeform replies to a live inbound are exempt
  (the respondent just messaged us — no reason to withhold the reply).
- WindowClosedError: caller decides whether to send a nudge template or wait.
- QuietHoursError: caller queues the template; freeform always goes through.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.channels.whatsapp.config import WhatsAppConfig
    from src.channels.whatsapp.db import WADatabase

_MAX_CHARS = 1500
_RATE_LIMIT_SLEEP = 3.0  # seconds between sequential sends (sandbox: 1 msg/3s)

# Sentence-boundary split points (greedy: longest match wins)
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


class WindowClosedError(Exception):
    """Raised when the 24-hour Twilio messaging window has expired."""


class QuietHoursError(Exception):
    """Raised when a template send is attempted during the respondent's quiet hours."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def split_text(text: str, max_chars: int = _MAX_CHARS) -> list[str]:
    """Split text into chunks ≤ max_chars, preferring sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    remaining = text.strip()

    while len(remaining) > max_chars:
        # Find the last sentence boundary within the limit
        window = remaining[:max_chars]
        boundaries = [m.start() + 1 for m in _SENTENCE_END.finditer(window)]
        if boundaries:
            cut = boundaries[-1]
        else:
            # No sentence boundary — cut at last space
            cut = window.rfind(" ")
            if cut == -1:
                cut = max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()

    if remaining:
        parts.append(remaining)

    return parts


def in_quiet_hours(
    quiet_hours: tuple[int, int],
    respondent_tz: str = "UTC",
    now: datetime | None = None,
) -> bool:
    """Return True if the current time is inside the quiet window (template sends blocked).

    quiet_hours = (start_hour, end_hour) in 24h format.
    If start > end the window wraps midnight (e.g. 22–08: 22:00→07:59 is quiet).
    """
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(respondent_tz)
    except Exception:
        tz = timezone.utc

    current = now.astimezone(tz) if now else datetime.now(tz)
    h = current.hour
    start, end = quiet_hours
    if start > end:  # wraps midnight
        return h >= start or h < end
    return start <= h < end


# ---------------------------------------------------------------------------
# Sender
# ---------------------------------------------------------------------------

class WhatsAppSender:
    """Async wrapper around the Twilio REST client for WhatsApp message delivery."""

    def __init__(self, config: "WhatsAppConfig", db: "WADatabase") -> None:
        from twilio.rest import Client
        self._client = Client(config.account_sid, config.auth_token)
        self._config = config
        self._db = db

    def _to_wa(self, phone: str) -> str:
        """Normalise phone to whatsapp:+E164 format."""
        if phone.startswith("whatsapp:"):
            return phone
        return f"whatsapp:{phone}"

    async def send_freeform(
        self,
        phone: str,
        text: str,
        interview_id: str | None = None,
    ) -> str:
        """Send plain text (one or more parts). Returns the last MessageSid."""
        parts = split_text(text)
        last_sid = ""
        for i, part in enumerate(parts):
            if i > 0:
                await asyncio.sleep(_RATE_LIMIT_SLEEP)
            msg = await asyncio.to_thread(
                self._client.messages.create,
                from_=self._config.from_number,
                to=self._to_wa(phone),
                body=part,
            )
            last_sid = msg.sid
            await self._db.log_outbound(msg.sid, phone, part, interview_id)
        return last_sid

    async def send_template(
        self,
        phone: str,
        content_sid: str,
        variables: dict,
        respondent_tz: str = "UTC",
        interview_id: str | None = None,
    ) -> str:
        """Send a pre-approved content template.

        Raises QuietHoursError if current time is inside the respondent's quiet window.
        Template sends are never split (Twilio handles template formatting).
        """
        if in_quiet_hours(self._config.quiet_hours, respondent_tz):
            raise QuietHoursError(
                f"Template send refused: quiet hours active for tz={respondent_tz}"
            )
        msg = await asyncio.to_thread(
            self._client.messages.create,
            from_=self._config.from_number,
            to=self._to_wa(phone),
            content_sid=content_sid,
            content_variables=json.dumps(variables),
        )
        await self._db.log_outbound(
            msg.sid, phone, f"[template:{content_sid}]", interview_id
        )
        return msg.sid

    async def send(
        self,
        phone: str,
        text: str,
        window_open: bool,
        interview_id: str | None = None,
    ) -> str:
        """Facade: freeform if window open, else raise WindowClosedError.

        Callers check session.window_open themselves and pass the bool here so
        this method stays pure (testable without a DB session).
        """
        if not window_open:
            raise WindowClosedError(
                f"Twilio 24h messaging window expired for {phone}"
            )
        return await self.send_freeform(phone, text, interview_id)
