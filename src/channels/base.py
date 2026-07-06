"""
Interview channel protocol (Phase 40c).

All channels (voice, WhatsApp, future channels) implement this interface so the
webhook / LiveKit entry points can dispatch to a common graph-advancing primitive.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class InterviewChannel(ABC):
    """Protocol that every interview channel must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable channel name, e.g. 'whatsapp' or 'voice'."""

    @abstractmethod
    async def advance_one_turn(
        self,
        respondent_input: str,
        *,
        phone: str | None = None,
        modality: str = "text",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Advance the shared interview graph by exactly one turn.

        Args:
            respondent_input: The respondent's answer (transcribed text).
            phone: E.164 phone number (WhatsApp only).
            modality: "text", "voice_note", "voice" — recorded per turn.
            **kwargs: Channel-specific extras (e.g. latency, voice_note_url).

        Returns:
            Dict with at least:
              - utterance: str — the interviewer's next question
              - route: str — "listen_and_evaluate" or "end"
              - turn_count: int
              - topic_coverage: dict
              - next_step: str
        """

    @abstractmethod
    async def create_session(
        self,
        phone: str,
        topics: list[str],
        max_turns: int = 10,
        respondent_tz: str = "UTC",
    ) -> dict[str, Any]:
        """Create a new interview session and send the invite template.

        Returns:
            Dict with session_id, interview_id, phone.
        """

    @abstractmethod
    async def opt_out(self, phone: str) -> bool:
        """Opt the respondent out. Returns True if session was found and updated."""
