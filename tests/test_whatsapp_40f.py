"""
Phase 40f test gate — E2E scenario suite (Layer 5).

Self-contained: zero Twilio dependency, real LM Studio, real SQLite in tmpdir.

Architecture:
  - httpx.AsyncClient + ASGITransport → FastAPI webhook router (no TCP)
  - Real SQLite wa_sessions/dedup/outbound tables (tmpdir)
  - twilio.rest.Client mocked → no real Twilio REST calls go out (asyncio.to_thread is NOT patched so LLM calls work)
  - in_quiet_hours mocked → always daytime in tests
  - LangGraph + LM Studio run for real — _async_input feeds WhatsApp answers
    through listen_and_evaluate_node without any voice I/O

Scenarios:
  test_happy_path                — invited → START → 2 turns, LLM questions verified
  test_restart_midinterview      — 2 turns, singleton reset, 2 more; turn count persists
  test_opt_out_mid_interview     — STOP mid-interview → opted_out, no outbound after
  test_three_concurrent_phones   — 3 phones × 2 turns concurrently, no cross-contamination
  test_duplicate_delivery        — same MessageSid processed once (idempotency)
  test_mixed_modality            — text + voice note turns both advance the counter
  test_turn_budget_exhaustion    — turn_count >= max_turns → closing + completed status
  test_invalid_signature_rejected — bad sig → 403
  test_unknown_phone_dropped     — no active session → 200, no outbound
  test_kickoff_session_state     — kickoff() writes invited session to DB
  test_concurrent_same_phone_serialized — per-phone lock serializes rapid turns
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI

from src.channels.whatsapp.config import load_config
from src.channels.whatsapp.db import WADatabase
from src.persistence.wa_sessions import WASessionRepository

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEST_ACCOUNT_SID = "ACtest00000000000000000000000000"
TEST_AUTH_TOKEN = "aaaabbbbccccddddeeeeffffaaaabbbb"
TEST_FROM = "whatsapp:+14155238886"
TEST_PUBLIC_URL = "https://test.example.com"

WEBHOOK_PATH = "/api/webhooks/twilio/whatsapp"
WEBHOOK_URL = TEST_PUBLIC_URL + WEBHOOK_PATH

PHONE_A = "+34666100001"
PHONE_B = "+34666100002"
PHONE_C = "+34666100003"


# ---------------------------------------------------------------------------
# Test environment and helpers
# ---------------------------------------------------------------------------

def _test_env(overrides: dict | None = None) -> dict:
    e = {
        "TWILIO_ACCOUNT_SID": TEST_ACCOUNT_SID,
        "TWILIO_AUTH_TOKEN": TEST_AUTH_TOKEN,
        "TWILIO_WHATSAPP_FROM": TEST_FROM,
        "TWILIO_INVITE_CONTENT_SID": "HXtest_invite",
        "TWILIO_NUDGE_CONTENT_SID": "HXtest_nudge",
        "PUBLIC_BASE_URL": TEST_PUBLIC_URL,
        "WHATSAPP_CHANNEL_ENABLED": "true",
        "WHATSAPP_MODE": "interview",
        "TWILIO_SIGNATURE_VALIDATION": "on",
        "WHATSAPP_QUIET_HOURS": "22-08",
        "WHATSAPP_ACCEPT_VOICE_NOTES": "true",
        "WHATSAPP_DEBOUNCE_SECONDS": "0",
    }
    if overrides:
        e.update(overrides)
    return e


def _sign(params: dict) -> str:
    from twilio.request_validator import RequestValidator
    return RequestValidator(TEST_AUTH_TOKEN).compute_signature(WEBHOOK_URL, params)


def _params(body: str, phone: str = PHONE_A, num_media: int = 0, sid: str | None = None) -> dict:
    return {
        "MessageSid": sid or f"SM{uuid.uuid4().hex[:32]}",
        "From": f"whatsapp:{phone}",
        "To": TEST_FROM,
        "Body": body,
        "NumMedia": str(num_media),
        "ProfileName": "Test",
    }


class _Outbox:
    """Captures all outbound Twilio messages during a test."""

    def __init__(self):
        self.messages: list[str] = []
        self.call_count = 0

    def mock_create(self, *args, **kwargs):
        body = kwargs.get("body", "")
        if not body:
            body = f"[template:{kwargs.get('content_sid','?')}]"
        self.messages.append(body)
        self.call_count += 1
        m = MagicMock()
        m.sid = f"SMout{uuid.uuid4().hex[:8]}"
        return m

    def make_twilio_client(self):
        """Return a mock twilio.rest.Client whose messages.create is captured."""
        outbox = self
        client = MagicMock()
        client.messages.create.side_effect = outbox.mock_create
        return client


def _noop_twilio_client(*args, **kwargs):
    """Twilio Client mock that silently accepts all sends."""
    client = MagicMock()
    client.messages.create.return_value = MagicMock(sid=f"SMnoop{uuid.uuid4().hex[:6]}")
    return client


def _make_app(db_path: str, env: dict) -> FastAPI:
    """Build a minimal WhatsApp webhook app with overridden dependencies."""
    with patch.dict(os.environ, env, clear=False):
        from src.channels.whatsapp.webhook import router, get_config, get_wa_db, get_wa_sessions

        app = FastAPI()
        app.include_router(router)

        async def _db():
            async with await WADatabase.open(db_path) as db:
                yield db

        async def _sessions():
            async with await WASessionRepository.open(db_path) as repo:
                yield repo

        async def _cfg():
            return load_config()

        app.dependency_overrides[get_wa_db] = _db
        app.dependency_overrides[get_wa_sessions] = _sessions
        app.dependency_overrides[get_config] = _cfg

    return app


async def _post(app: FastAPI, params: dict, *, wait: float = 0.5) -> httpx.Response:
    """Sign and POST one webhook; wait briefly for the background task."""
    sig = _sign(params)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            WEBHOOK_PATH, data=params, headers={"X-Twilio-Signature": sig}
        )
    await asyncio.sleep(wait)
    return resp


async def _setup_active_session(db_path: str, phone: str, max_turns: int = 10) -> str:
    async with await WASessionRepository.open(db_path) as repo:
        iid = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(phone, iid, max_turns=max_turns)
        await repo.transition(iid, "active")
    return iid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "wa_40f.sqlite")


@pytest.fixture
def env(db_path):
    return _test_env({"CHECKPOINT_DB_PATH": db_path})


# ---------------------------------------------------------------------------
# Scenario 1: Happy path — real LLM, full channel flow
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_happy_path(db_path, env):
    """Full interview: invited → START → 2 turns via real LM Studio.

    Assertions are structural: non-empty AI question sent, turn count advances,
    session stays active.
    """
    app = _make_app(db_path, env)
    outbox = _Outbox()

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=outbox.make_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        # 1. Kickoff — create invited session
        async with await WADatabase.open(db_path) as db:
            async with await WASessionRepository.open(db_path) as sessions:
                from src.channels.whatsapp.turn_engine import TurnEngine
                cfg = load_config()
                engine = TurnEngine(cfg, db, sessions)
                result = await engine.kickoff(
                    phone=PHONE_A,
                    topics=["pricing", "brand perception"],
                    max_turns=4,
                )
        iid = result["interview_id"]
        assert result["status"] == "invited"

        # 2. START reply → session activates + first LLM question sent
        resp = await _post(app, _params("START", PHONE_A), wait=5.0)
        assert resp.status_code == 200

        async with await WASessionRepository.open(db_path) as repo:
            s = await repo.get_active_by_phone(PHONE_A)
            assert s is not None
            assert s.status == "active"

        # Outbox should contain at least the first AI question
        assert outbox.call_count >= 1, "Expected at least one outbound message after START"
        first_question = outbox.messages[-1]
        assert isinstance(first_question, str) and len(first_question) > 10, \
            f"Expected a real question, got: {first_question!r}"

        # 3. First real answer
        resp2 = await _post(app, _params("We focus on premium pricing for quality-conscious consumers.", PHONE_A), wait=5.0)
        assert resp2.status_code == 200

        # 4. Second answer
        resp3 = await _post(app, _params("Nike and Adidas are the most trusted brands in our segment.", PHONE_A), wait=5.0)
        assert resp3.status_code == 200

    # Turn count advanced, session still alive or completed
    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s is not None
        assert s.turn_count >= 2
        assert s.status in ("active", "awaiting_respondent", "completed")


# ---------------------------------------------------------------------------
# Scenario 2: Restart mid-interview
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_restart_midinterview(db_path, env):
    """Session turn count survives singleton reset (simulated process restart)."""
    app1 = _make_app(db_path, env)
    iid = await _setup_active_session(db_path, PHONE_A, max_turns=10)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=_noop_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        for body in ["Answer 1: pricing is key.", "Answer 2: brand matters a lot."]:
            await _post(app1, _params(body, PHONE_A), wait=5.0)

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.turn_count == 2, f"Expected 2 turns before restart, got {s.turn_count}"

    # Simulate process restart: reset the checkpointer singleton
    from src.persistence import checkpointer as cp_mod
    await cp_mod.close_async_checkpointer()

    # New app instance pointing at same DB
    app2 = _make_app(db_path, env)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=_noop_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        for body in ["Answer 3: distribution is critical.", "Answer 4: margins need work."]:
            await _post(app2, _params(body, PHONE_A), wait=5.0)

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.turn_count == 4, f"Expected 4 total turns after restart, got {s.turn_count}"
        assert s.status in ("active", "awaiting_respondent", "completed")


# ---------------------------------------------------------------------------
# Scenario 3: Opt-out mid-interview
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_opt_out_mid_interview(db_path, env):
    """STOP keyword → session becomes opted_out, no further outbound message."""
    app = _make_app(db_path, env)
    iid = await _setup_active_session(db_path, PHONE_A, max_turns=10)
    outbox = _Outbox()

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=outbox.make_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        await _post(app, _params("We price based on value to the customer.", PHONE_A), wait=5.0)
        count_after_turn1 = outbox.call_count

        await _post(app, _params("STOP", PHONE_A), wait=0.3)

    # No additional message sent after STOP
    assert outbox.call_count == count_after_turn1, \
        f"Expected no outbound after STOP, got {outbox.call_count - count_after_turn1} extra"

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.status == "opted_out"


# ---------------------------------------------------------------------------
# Scenario 4: Three concurrent respondents
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_three_concurrent_phones(db_path, env):
    """3 phones, 2 turns each concurrently — no cross-contamination of turn counts."""
    app = _make_app(db_path, env)
    phones = [PHONE_A, PHONE_B, PHONE_C]
    iids: dict[str, str] = {}

    for phone in phones:
        iids[phone] = await _setup_active_session(db_path, phone, max_turns=10)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=_noop_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        tasks = [
            _post(app, _params(f"Answer {i} from {phone}", phone), wait=0.0)
            for phone in phones
            for i in (1, 2)
        ]
        await asyncio.gather(*tasks)
        await asyncio.sleep(12.0)  # Wait for all background LLM turns to complete

    async with await WASessionRepository.open(db_path) as repo:
        for phone in phones:
            s = await repo.get_by_interview_id(iids[phone])
            assert s is not None, f"Session for {phone} not found"
            assert s.turn_count == 2, \
                f"Phone {phone}: expected 2 turns, got {s.turn_count}"


# ---------------------------------------------------------------------------
# Scenario 5: Duplicate delivery (idempotency)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_duplicate_delivery(db_path, env):
    """Same MessageSid posted twice — processed exactly once."""
    app = _make_app(db_path, env)
    iid = await _setup_active_session(db_path, PHONE_A, max_turns=10)
    outbox = _Outbox()

    fixed_sid = f"SM{uuid.uuid4().hex[:32]}"
    p = _params("Pricing depends entirely on perceived value.", PHONE_A, sid=fixed_sid)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=outbox.make_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        r1 = await _post(app, p, wait=5.0)   # First delivery
        r2 = await _post(app, p, wait=0.3)   # Twilio retry — same SID

    assert r1.status_code == 200
    assert r2.status_code == 200

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.turn_count == 1, f"Expected 1 turn (dedup), got {s.turn_count}"

    assert outbox.call_count == 1, f"Expected 1 outbound, got {outbox.call_count}"


# ---------------------------------------------------------------------------
# Scenario 6: Mixed modality
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_mixed_modality(db_path, env):
    """Text turn + voice-note turn both advance the turn counter."""
    app = _make_app(db_path, env)
    iid = await _setup_active_session(db_path, PHONE_A, max_turns=10)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=_noop_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False), \
         patch(
             "src.channels.whatsapp.turn_engine.TurnEngine._transcribe_voice_note",
             new=AsyncMock(return_value="Voice note: brand is everything to us."),
         ):

        # Turn 1: text
        await _post(app, _params("Text: we value quality over price.", PHONE_A), wait=5.0)

        # Turn 2: voice note (num_media=1)
        p2 = _params("", PHONE_A, num_media=1)
        p2["MediaUrl0"] = "https://api.twilio.com/fake-media-url"
        await _post(app, p2, wait=5.0)

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.turn_count == 2, f"Expected 2 turns, got {s.turn_count}"


# ---------------------------------------------------------------------------
# Scenario 7: Turn budget exhaustion
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_turn_budget_exhaustion(db_path, env):
    """turn_count >= max_turns → budget-exhausted message sent, session completed."""
    app = _make_app(db_path, env)
    outbox = _Outbox()

    # Set up session already at max_turns
    async with await WASessionRepository.open(db_path) as repo:
        iid = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(PHONE_A, iid, max_turns=1)
        await repo.transition(iid, "active")
        await repo._conn.execute(
            "UPDATE wa_sessions SET turn_count = 1 WHERE interview_id = ?", (iid,)
        )
        await repo._conn.commit()

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=outbox.make_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        await _post(app, _params("One more answer.", PHONE_A), wait=0.5)

    assert outbox.call_count >= 1
    combined = " ".join(outbox.messages).lower()
    assert any(kw in combined for kw in ["thank you", "end", "complete", "record", "interview"]), \
        f"Expected closing message, got: {outbox.messages}"

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.status == "completed"


# ---------------------------------------------------------------------------
# Scenario 8: Invalid signature → 403
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_invalid_signature_rejected(db_path, env):
    app = _make_app(db_path, env)
    p = _params("Hello", PHONE_A)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            WEBHOOK_PATH, data=p, headers={"X-Twilio-Signature": "bad-sig"}
        )
    assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Scenario 9: Unknown phone silently dropped
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_unknown_phone_dropped(db_path, env):
    """Inbound from a phone with no active session → 200, no reply."""
    app = _make_app(db_path, env)
    outbox = _Outbox()

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=outbox.make_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        resp = await _post(app, _params("I want to join.", "+34999000000"), wait=0.3)

    assert resp.status_code == 200
    assert outbox.call_count == 0


# ---------------------------------------------------------------------------
# Scenario 10: Kickoff creates invited session in DB
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_kickoff_session_state(db_path, env):
    """kickoff() creates an invited session with correct fields."""
    mock_twilio = MagicMock()
    mock_twilio.messages.create.return_value = MagicMock(sid="SMinvite")

    with patch.dict(os.environ, env, clear=False), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False), \
         patch("twilio.rest.Client", return_value=mock_twilio):

        async with await WADatabase.open(db_path) as db:
            async with await WASessionRepository.open(db_path) as sessions:
                from src.channels.whatsapp.turn_engine import TurnEngine
                cfg = load_config()
                engine = TurnEngine(cfg, db, sessions)
                result = await engine.kickoff(
                    phone=PHONE_B,
                    topics=["pricing", "distribution", "brand"],
                    max_turns=12,
                )

    assert result["status"] == "invited"
    assert result["phone"] == PHONE_B

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(result["interview_id"])
        assert s is not None
        assert s.status == "invited"
        assert s.max_turns == 12
        assert s.phone_e164 == PHONE_B


# ---------------------------------------------------------------------------
# Scenario 11: Concurrent turns on same phone are serialized
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_same_phone_serialized(db_path, env):
    """3 rapid concurrent posts for the same phone serialize via per-phone lock."""
    app = _make_app(db_path, env)
    iid = await _setup_active_session(db_path, PHONE_A, max_turns=10)

    with patch.dict(os.environ, env, clear=False), \
         patch("twilio.rest.Client", return_value=_noop_twilio_client()), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):

        tasks = [
            _post(app, _params(f"Concurrent message {i}", PHONE_A), wait=0.0)
            for i in range(3)
        ]
        await asyncio.gather(*tasks)
        await asyncio.sleep(15.0)  # Allow all 3 serialized LLM turns to complete

    async with await WASessionRepository.open(db_path) as repo:
        s = await repo.get_by_interview_id(iid)
        assert s.turn_count == 3, f"Expected 3 serialized turns, got {s.turn_count}"
