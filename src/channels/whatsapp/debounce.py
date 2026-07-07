"""
WhatsApp message debouncer (Phase 40e).

Concatenates rapid multi-message answers from the same phone into a single
turn. When WHATSAPP_DEBOUNCE_SECONDS > 0, each inbound message is held for
`debounce_seconds` before processing. If a second message arrives from the
same phone in that window, the timer resets and the bodies are concatenated
(space-joined). After the window expires, the concatenated body is processed
as one turn.

Thread safety: asyncio single-thread model; all state is in-process dicts.
Debouncer instances are module-level singletons (one per process).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)


class Debouncer:
    """Per-phone asyncio debounce for multi-message concatenation."""

    def __init__(self, debounce_seconds: float) -> None:
        self._delay = debounce_seconds
        self._pending_tasks: dict[str, asyncio.Task] = {}
        self._pending_bodies: dict[str, list[str]] = {}
        self._pending_kwargs: dict[str, dict[str, Any]] = {}

    @property
    def debounce_seconds(self) -> float:
        return self._delay

    async def submit(
        self,
        phone: str,
        body: str,
        handler: Callable[..., Awaitable[Any]],
        **kwargs: Any,
    ) -> None:
        """Submit a message for debounced delivery to handler.

        If WHATSAPP_DEBOUNCE_SECONDS == 0 the handler is called immediately
        (no debounce), which preserves the existing behaviour for tests.
        """
        if self._delay <= 0:
            await handler(body=body, **kwargs)
            return

        # Cancel any pending task for this phone
        if phone in self._pending_tasks:
            self._pending_tasks[phone].cancel()
            self._pending_bodies[phone].append(body)
        else:
            self._pending_bodies[phone] = [body]
            self._pending_kwargs[phone] = kwargs

        async def _fire() -> None:
            try:
                await asyncio.sleep(self._delay)
            except asyncio.CancelledError:
                return
            bodies = self._pending_bodies.pop(phone, [body])
            kw = self._pending_kwargs.pop(phone, kwargs)
            self._pending_tasks.pop(phone, None)
            combined = " ".join(b for b in bodies if b.strip())
            logger.debug(
                "Debounce fired: phone=%s messages=%d combined_len=%d",
                phone, len(bodies), len(combined),
            )
            try:
                await handler(body=combined, **kw)
            except Exception:
                logger.exception("Debounce handler failed for phone=%s", phone)

        task = asyncio.create_task(_fire())
        self._pending_tasks[phone] = task

    def pending_count(self, phone: str) -> int:
        """Number of buffered messages for a phone (0 if nothing pending)."""
        return len(self._pending_bodies.get(phone, []))


# Module-level singleton — replaced in tests via dependency injection.
_instance: Debouncer | None = None


def get_debouncer(debounce_seconds: float | None = None) -> Debouncer:
    """Return the process-wide debouncer singleton.

    On first call, creates an instance using `debounce_seconds` (if provided)
    or the WHATSAPP_DEBOUNCE_SECONDS env var. Subsequent calls return the
    existing instance regardless of `debounce_seconds`.

    Call `reset_debouncer()` to force re-creation (used in tests only).
    """
    global _instance
    if _instance is None:
        import os
        delay = debounce_seconds if debounce_seconds is not None else float(
            os.environ.get("WHATSAPP_DEBOUNCE_SECONDS", "8")
        )
        _instance = Debouncer(delay)
    return _instance


def reset_debouncer() -> None:
    """Reset singleton — used in tests to ensure a fresh instance."""
    global _instance
    _instance = None
