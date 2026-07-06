"""
WhatsApp simulator for Layer-5 E2E tests (Phase 40f).

Builds correctly signed Twilio form payloads and posts them to a live
ASGI test fixture (FastAPI + real SQLite in tmpdir, mocked Twilio REST).

Usage example:
    sim = WASimulator(app, db_path, auth_token, base_url)
    await sim.send("hello")
    outbound = sim.outbound_messages  # list of bodies sent back
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
from twilio.request_validator import RequestValidator

WEBHOOK_PATH = "/api/webhooks/twilio/whatsapp"
STATUS_PATH = "/api/webhooks/twilio/status"


class WASimulator:
    """Posts signed Twilio webhooks to an ASGI app and captures outbound messages."""

    def __init__(
        self,
        app,
        db_path: str,
        auth_token: str,
        base_url: str,
        from_number: str,
        phone: str,
    ) -> None:
        self._app = app
        self._db_path = db_path
        self._auth_token = auth_token
        self._base_url = base_url
        self._from_number = from_number
        self._phone = phone
        self._webhook_url = base_url + WEBHOOK_PATH
        self._validator = RequestValidator(auth_token)
        # All outbound messages captured in order (body strings)
        self.outbound_messages: list[str] = []
        # Raw mock call records for detailed assertions
        self.twilio_calls: list[dict] = []

    def _sign(self, params: dict) -> str:
        return self._validator.compute_signature(self._webhook_url, params)

    def _make_params(
        self,
        body: str,
        num_media: int = 0,
        media_url: str | None = None,
        message_sid: str | None = None,
    ) -> dict:
        sid = message_sid or f"SM{uuid.uuid4().hex[:32]}"
        p = {
            "MessageSid": sid,
            "From": f"whatsapp:{self._phone}",
            "To": self._from_number,
            "Body": body,
            "NumMedia": str(num_media),
            "ProfileName": "Simulator",
        }
        if num_media > 0 and media_url:
            p["MediaUrl0"] = media_url
        return p

    async def send(
        self,
        body: str,
        num_media: int = 0,
        media_url: str | None = None,
        message_sid: str | None = None,
        wait_for_background: float = 0.3,
    ) -> httpx.Response:
        """Post one inbound webhook. Waits briefly for background task."""
        params = self._make_params(body, num_media, media_url, message_sid)
        sig = self._sign(params)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._app),
            base_url="http://test",
        ) as client:
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": sig},
            )

        # Give background task time to run
        await asyncio.sleep(wait_for_background)
        return resp

    async def send_duplicate(self, body: str, message_sid: str) -> httpx.Response:
        """Re-send the exact same MessageSid to test idempotency."""
        return await self.send(body, message_sid=message_sid, wait_for_background=0.05)

    @property
    def phone(self) -> str:
        return self._phone


def make_mock_twilio_client(simulator: WASimulator, *, quiet_hours: bool = False):
    """Build an asyncio.to_thread-compatible mock that captures outbound sends."""

    def _make_message(*args, **kwargs):
        body = kwargs.get("body", kwargs.get("content_variables", ""))
        if isinstance(body, str) and body.startswith("{"):
            body = f"[template] {kwargs.get('content_sid','?')}"
        msg = MagicMock()
        msg.sid = f"SMout{uuid.uuid4().hex[:8]}"
        msg.body = body
        simulator.outbound_messages.append(str(body))
        simulator.twilio_calls.append(
            {"sid": msg.sid, "body": body, "kwargs": kwargs}
        )
        return msg

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = _make_message
    return mock_client


def make_scripted_llm_responses(responses: list[str]):
    """Return a patch target dict for FAKE_LLM=scripted mode.

    Patches the interviewer_node's LLM to cycle through ``responses``.
    Each call returns the next string as an AIMessage.
    """
    from langchain_core.messages import AIMessage

    # Build a cycling iterator
    _idx = [0]

    def _scripted_invoke(self_or_messages, *args, **kwargs):
        content = responses[_idx[0] % len(responses)]
        _idx[0] += 1
        return AIMessage(content=content)

    return _scripted_invoke
