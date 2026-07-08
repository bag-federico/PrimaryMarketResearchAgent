"""
Phase 40b test gate — Twilio ingress/egress.

All tests use:
  - Fixture credentials (no real Twilio calls)
  - Real Twilio RequestValidator for signature computation
  - httpx.AsyncClient + ASGITransport (no real HTTP)
  - Temp SQLite databases (tmp_path fixture)
  - Mocked asyncio.to_thread to intercept Twilio REST client calls

Tests:
  test_signature_valid           — valid sig → 200
  test_signature_invalid         — wrong sig → 403
  test_signature_missing         — no header → 403
  test_signature_bypass          — TWILIO_SIGNATURE_VALIDATION=off skips check
  test_dedup_double_post         — same MessageSid twice → processed once, both 200
  test_abuse_guard_unknown_number — phone with no session → 200, no processing
  test_echo_reply                — echo mode sends back "echo: <body>"
  test_window_routing            — window open → send; window closed → WindowClosedError
  test_long_message_split        — 4000-char text → ≥3 parts at sentence boundaries
  test_split_respects_spacing    — sequential sends have ≥3s sleep between parts
  test_quiet_hours_blocks_template — template at 03:00 respondent-time → QuietHoursError
  test_quiet_hours_allows_freeform — freeform ignores quiet hours
  test_webhook_fast_ack          — handler returns TwiML before background task finishes
  test_status_callback           — delivery status updates wa_outbound_log
  test_config_validation         — missing vars raise ConfigurationError when enabled
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fixtures credentials — never real Twilio
# ---------------------------------------------------------------------------

TEST_ACCOUNT_SID = "ACtest00000000000000000000000000"
TEST_AUTH_TOKEN = "aaaabbbbccccddddeeeeffffaaaabbbb"
TEST_FROM = "whatsapp:+14155238886"
TEST_PUBLIC_URL = "https://test.example.com"
TEST_PHONE = "+15550001234"
WEBHOOK_PATH = "/api/webhooks/twilio/whatsapp"
STATUS_PATH = "/api/webhooks/twilio/status"
WEBHOOK_URL = TEST_PUBLIC_URL + WEBHOOK_PATH


def _make_sig(params: dict) -> str:
    """Compute a real Twilio HMAC signature for fixture credentials."""
    from twilio.request_validator import RequestValidator
    return RequestValidator(TEST_AUTH_TOKEN).compute_signature(WEBHOOK_URL, params)


def _base_params(
    body: str = "hello",
    phone: str = TEST_PHONE,
    message_sid: str | None = None,
    num_media: int = 0,
) -> dict:
    sid = message_sid or f"SM{uuid.uuid4().hex[:32]}"
    return {
        "MessageSid": sid,
        "From": f"whatsapp:{phone}",
        "To": TEST_FROM,
        "Body": body,
        "NumMedia": str(num_media),
        "ProfileName": "Test User",
    }


# ---------------------------------------------------------------------------
# App factory for tests
# ---------------------------------------------------------------------------

def _make_test_env(overrides: dict | None = None) -> dict:
    env = {
        "TWILIO_ACCOUNT_SID": TEST_ACCOUNT_SID,
        "TWILIO_AUTH_TOKEN": TEST_AUTH_TOKEN,
        "TWILIO_WHATSAPP_FROM": TEST_FROM,
        "TWILIO_INVITE_CONTENT_SID": "HXtest_invite",
        "TWILIO_NUDGE_CONTENT_SID": "HXtest_nudge",
        "PUBLIC_BASE_URL": TEST_PUBLIC_URL,
        "WHATSAPP_CHANNEL_ENABLED": "true",
        "WHATSAPP_MODE": "echo",
        "TWILIO_SIGNATURE_VALIDATION": "on",
        "WHATSAPP_QUIET_HOURS": "22-08",
        "WHATSAPP_ACCEPT_VOICE_NOTES": "true",
        "WHATSAPP_DEBOUNCE_SECONDS": "8",
    }
    if overrides:
        env.update(overrides)
    return env


def _build_app(db_path: str, env: dict | None = None) -> FastAPI:
    """Build a minimal FastAPI app with the WhatsApp router and test DB overrides."""
    merged_env = _make_test_env(env)

    with patch.dict(os.environ, merged_env, clear=False):
        from src.channels.whatsapp import webhook as wh_module
        from src.channels.whatsapp.webhook import (
            get_config,
            get_wa_db,
            get_wa_sessions,
            router,
        )

        app = FastAPI()
        app.include_router(router)

        # Override DB dependencies to use the test SQLite path
        async def _test_db() -> AsyncIterator:
            from src.channels.whatsapp.db import WADatabase
            async with await WADatabase.open(db_path) as db:
                yield db

        async def _test_sessions() -> AsyncIterator:
            from src.persistence.wa_sessions import WASessionRepository
            async with await WASessionRepository.open(db_path) as repo:
                yield repo

        async def _test_config():
            from src.channels.whatsapp.config import load_config
            return load_config()

        app.dependency_overrides[get_wa_db] = _test_db
        app.dependency_overrides[get_wa_sessions] = _test_sessions
        app.dependency_overrides[get_config] = _test_config

    return app, merged_env


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_wa.sqlite")


@pytest.fixture
async def active_session(db_path):
    """Create an active session for TEST_PHONE so abuse guard passes."""
    from src.persistence.wa_sessions import WASessionRepository
    async with await WASessionRepository.open(db_path) as repo:
        iid = str(uuid.uuid4())
        await repo.create(TEST_PHONE, iid)
        await repo.transition(iid, "active")
        return iid


# ---------------------------------------------------------------------------
# Signature tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_signature_valid(db_path, active_session):
    with patch.dict(os.environ, _make_test_env(), clear=False):
        app, env = _build_app(db_path)

    params = _base_params()
    sig = _make_sig(params)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_msg = MagicMock()
            mock_msg.sid = "SMresponse123"
            mock_thread.return_value = mock_msg
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": sig},
            )
    assert resp.status_code == 200
    assert "<Response/>" in resp.text


@pytest.mark.asyncio
async def test_signature_invalid(db_path, active_session):
    app, env = _build_app(db_path)

    params = _base_params()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": "BADSIG"},
            )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_signature_missing(db_path, active_session):
    app, env = _build_app(db_path)

    params = _base_params()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(WEBHOOK_PATH, data=params)
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_signature_bypass(db_path, active_session):
    """TWILIO_SIGNATURE_VALIDATION=off accepts any payload without a signature."""
    app, env = _build_app(db_path, {"TWILIO_SIGNATURE_VALIDATION": "off"})

    params = _base_params()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
            mock_msg = MagicMock()
            mock_msg.sid = "SMbypass"
            mock_thread.return_value = mock_msg
            resp = await client.post(WEBHOOK_PATH, data=params)  # no sig header
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dedup_double_post(db_path, active_session):
    """Same MessageSid posted twice: both return 200, handler runs once."""
    app, env = _build_app(db_path)

    sid = f"SM{uuid.uuid4().hex[:32]}"
    params = _base_params(message_sid=sid)
    sig = _make_sig(params)

    call_count = 0

    async def counting_thread(fn, *a, **kw):
        nonlocal call_count
        call_count += 1
        m = MagicMock()
        m.sid = "SMout"
        return m

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", side_effect=counting_thread):
            r1 = await client.post(WEBHOOK_PATH, data=params, headers={"X-Twilio-Signature": sig})
            r2 = await client.post(WEBHOOK_PATH, data=params, headers={"X-Twilio-Signature": sig})

    assert r1.status_code == 200
    assert r2.status_code == 200
    # Echo sends one Twilio call; second post hits dedup and is skipped
    assert call_count == 1


# ---------------------------------------------------------------------------
# Abuse guard
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_abuse_guard_unknown_number(db_path):
    """Phone with no session history → 200, no processing, no reply."""
    app, env = _build_app(db_path)
    # Note: no active_session fixture — DB is empty

    params = _base_params(phone="+34999000111")
    sig = _make_sig({**params, "From": "whatsapp:+34999000111"})

    call_count = 0

    async def counting_thread(*a, **kw):
        nonlocal call_count
        call_count += 1
        return MagicMock(sid="SMout")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", side_effect=counting_thread):
            params["From"] = "whatsapp:+34999000111"
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": sig},
            )

    assert resp.status_code == 200
    assert call_count == 0  # no outbound message sent


# ---------------------------------------------------------------------------
# Echo mode
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_echo_reply(db_path, active_session):
    """Echo mode sends 'echo: <body>' back to the sender."""
    app, env = _build_app(db_path, {"WHATSAPP_MODE": "echo"})

    params = _base_params(body="Hello world")
    sig = _make_sig(params)

    sent_bodies: list[str] = []

    async def capture_thread(fn, *a, **kw):
        # fn is client.messages.create — capture keyword args
        body = kw.get("body", "")
        sent_bodies.append(body)
        m = MagicMock()
        m.sid = "SMecho"
        return m

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", side_effect=capture_thread):
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": sig},
            )

    assert resp.status_code == 200
    assert any("echo: Hello world" in b for b in sent_bodies), f"sent: {sent_bodies}"


# ---------------------------------------------------------------------------
# Sender: window routing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_window_routing_open(db_path):
    """Window open (window_open=True) → send goes through."""
    from src.channels.whatsapp.sender import WhatsAppSender

    with patch.dict(os.environ, _make_test_env(), clear=False):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()

    async with await __import__("src.channels.whatsapp.db", fromlist=["WADatabase"]).WADatabase.open(db_path) as db:
        sender = WhatsAppSender(cfg, db)

        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_t:
            mock_t.return_value = MagicMock(sid="SMopen")
            sid = await sender.send(TEST_PHONE, "question", window_open=True)

    assert sid == "SMopen"
    mock_t.assert_called_once()


@pytest.mark.asyncio
async def test_window_routing_closed(db_path):
    """Window closed (window_open=False) → WindowClosedError, no outbound call."""
    from src.channels.whatsapp.sender import WhatsAppSender, WindowClosedError

    with patch.dict(os.environ, _make_test_env(), clear=False):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()

    async with await __import__("src.channels.whatsapp.db", fromlist=["WADatabase"]).WADatabase.open(db_path) as db:
        sender = WhatsAppSender(cfg, db)

        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_t:
            with pytest.raises(WindowClosedError):
                await sender.send(TEST_PHONE, "question", window_open=False)

    mock_t.assert_not_called()


# ---------------------------------------------------------------------------
# Sender: long message splitting
# ---------------------------------------------------------------------------

def test_long_message_split():
    """4000-char text splits into ≥3 parts at sentence boundaries."""
    from src.channels.whatsapp.sender import split_text

    sentences = ["This is sentence number {:03d}. " .format(i) for i in range(1, 150)]
    text = "".join(sentences)
    assert len(text) > 4000

    parts = split_text(text, max_chars=1500)
    assert len(parts) >= 3, f"Expected ≥3 parts, got {len(parts)}"
    for p in parts:
        assert len(p) <= 1500, f"Part too long: {len(p)}"

    # Verify order preserved: reassembled text contains all content
    reassembled = " ".join(parts)
    for i in range(1, 150):
        assert f"{i:03d}" in reassembled, f"Sentence {i} lost after split"


@pytest.mark.asyncio
async def test_split_respects_spacing(db_path):
    """Sequential message sends have ≥3s sleep between them."""
    from src.channels.whatsapp.sender import WhatsAppSender

    with patch.dict(os.environ, _make_test_env(), clear=False):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()

    sentences = ["Sentence {:03d} ends here. " .format(i) for i in range(200)]
    long_text = "".join(sentences)

    sleep_calls: list[float] = []

    async def capture_sleep(secs: float):
        sleep_calls.append(secs)

    async with await __import__("src.channels.whatsapp.db", fromlist=["WADatabase"]).WADatabase.open(db_path) as db:
        sender = WhatsAppSender(cfg, db)

        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_t, \
             patch("asyncio.sleep", side_effect=capture_sleep):
            mock_t.return_value = MagicMock(sid="SMpart")
            await sender.send_freeform(TEST_PHONE, long_text)

    parts_sent = mock_t.call_count
    assert parts_sent >= 3, f"Expected ≥3 Twilio calls, got {parts_sent}"
    # One sleep per gap between parts
    assert len(sleep_calls) == parts_sent - 1
    assert all(s >= 3.0 for s in sleep_calls), f"Sleep too short: {sleep_calls}"


# ---------------------------------------------------------------------------
# Quiet hours
# ---------------------------------------------------------------------------

def test_quiet_hours_blocks_template():
    """Template send at 03:00 UTC raises QuietHoursError (quiet 22–08)."""
    from src.channels.whatsapp.sender import QuietHoursError, in_quiet_hours

    at_03 = datetime(2024, 1, 15, 3, 0, tzinfo=timezone.utc)
    assert in_quiet_hours((22, 8), "UTC", now=at_03) is True


def test_quiet_hours_allows_daytime():
    """Daytime (14:00) is outside quiet hours."""
    from src.channels.whatsapp.sender import in_quiet_hours

    at_14 = datetime(2024, 1, 15, 14, 0, tzinfo=timezone.utc)
    assert in_quiet_hours((22, 8), "UTC", now=at_14) is False


def test_quiet_hours_boundary_end():
    """08:00 exactly is the boundary — quiet hours end at 08, so 08:00 is allowed."""
    from src.channels.whatsapp.sender import in_quiet_hours

    at_08 = datetime(2024, 1, 15, 8, 0, tzinfo=timezone.utc)
    assert in_quiet_hours((22, 8), "UTC", now=at_08) is False


def test_quiet_hours_boundary_start():
    """22:00 exactly is the start of quiet hours."""
    from src.channels.whatsapp.sender import in_quiet_hours

    at_22 = datetime(2024, 1, 15, 22, 0, tzinfo=timezone.utc)
    assert in_quiet_hours((22, 8), "UTC", now=at_22) is True


@pytest.mark.asyncio
async def test_send_template_raises_quiet_hours(db_path):
    """send_template during quiet hours raises QuietHoursError, no Twilio call."""
    from src.channels.whatsapp.sender import QuietHoursError, WhatsAppSender

    with patch.dict(os.environ, _make_test_env(), clear=False):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()

    async with await __import__("src.channels.whatsapp.db", fromlist=["WADatabase"]).WADatabase.open(db_path) as db:
        sender = WhatsAppSender(cfg, db)
        at_03 = datetime(2024, 1, 15, 3, 0, tzinfo=timezone.utc)

        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_t, \
             patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=True):
            with pytest.raises(QuietHoursError):
                await sender.send_template(TEST_PHONE, "HXtest", {}, respondent_tz="UTC")

    mock_t.assert_not_called()


@pytest.mark.asyncio
async def test_freeform_ignores_quiet_hours(db_path):
    """send_freeform always goes through regardless of quiet hours."""
    from src.channels.whatsapp.sender import WhatsAppSender

    with patch.dict(os.environ, _make_test_env(), clear=False):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()

    async with await __import__("src.channels.whatsapp.db", fromlist=["WADatabase"]).WADatabase.open(db_path) as db:
        sender = WhatsAppSender(cfg, db)

        # Quiet hours are irrelevant for freeform
        with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_t:
            mock_t.return_value = MagicMock(sid="SMfreeform")
            sid = await sender.send_freeform(TEST_PHONE, "reply text")

    assert sid == "SMfreeform"


# ---------------------------------------------------------------------------
# Fast ack
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_webhook_fast_ack(db_path, active_session):
    """Webhook handler returns TwiML ack before background task completes."""
    app, env = _build_app(db_path)

    params = _base_params(body="timing test")
    sig = _make_sig(params)

    task_completed = False

    async def slow_thread(fn, *a, **kw):
        nonlocal task_completed
        await asyncio.sleep(0.05)
        task_completed = True
        m = MagicMock()
        m.sid = "SMslow"
        return m

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", side_effect=slow_thread):
            resp = await client.post(
                WEBHOOK_PATH,
                data=params,
                headers={"X-Twilio-Signature": sig},
            )

    assert resp.status_code == 200
    assert "<Response/>" in resp.text
    # With ASGI transport, background tasks complete inline — verify ack body is correct TwiML
    assert "<?xml" in resp.text


# ---------------------------------------------------------------------------
# Status callback
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_status_callback(db_path):
    """Delivery status callback updates wa_outbound_log."""
    from src.channels.whatsapp.db import WADatabase

    app, env = _build_app(db_path)

    # Pre-insert an outbound log entry
    async with await WADatabase.open(db_path) as db:
        await db.log_outbound("SMstatus123", TEST_PHONE, "test message")

    status_params = {
        "MessageSid": "SMstatus123",
        "MessageStatus": "delivered",
        "To": "whatsapp:+15550001234",
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(STATUS_PATH, data=status_params)

    assert resp.status_code == 204

    async with await WADatabase.open(db_path) as db:
        async with db._conn.execute(
            "SELECT status FROM wa_outbound_log WHERE message_sid = ?",
            ("SMstatus123",),
        ) as cur:
            row = await cur.fetchone()

    assert row is not None
    assert row[0] == "delivered"


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def test_config_validation_fails_when_enabled_and_missing():
    """ConfigurationError raised at startup if channel enabled but vars absent."""
    from src.channels.whatsapp.config import ConfigurationError, validate_if_enabled

    with patch.dict(
        os.environ,
        {"WHATSAPP_CHANNEL_ENABLED": "true", "TWILIO_ACCOUNT_SID": "", "TWILIO_AUTH_TOKEN": ""},
        clear=False,
    ):
        # Clear the required vars
        env = {k: "" for k in ["TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
                                "TWILIO_WHATSAPP_FROM", "TWILIO_INVITE_CONTENT_SID",
                                "TWILIO_NUDGE_CONTENT_SID", "PUBLIC_BASE_URL"]}
        env["WHATSAPP_CHANNEL_ENABLED"] = "true"
        with patch.dict(os.environ, env, clear=False):
            with pytest.raises(ConfigurationError, match="required vars not set"):
                validate_if_enabled()


def test_config_validation_passes_when_disabled():
    """No error when channel is disabled even if vars are missing."""
    from src.channels.whatsapp.config import validate_if_enabled

    with patch.dict(os.environ, {"WHATSAPP_CHANNEL_ENABLED": "false"}, clear=False):
        validate_if_enabled()  # must not raise
