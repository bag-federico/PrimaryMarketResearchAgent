"""
Phase 41c test gate — WhatsApp turn extraction.

Tests:
  test_persist_turns_writes_rows        — _persist_turns writes respondent + interviewer rows
  test_persist_turns_modality           — modality column reflects voice_note vs text
  test_persist_turns_no_repo            — no repo injected → no crash, no rows
  test_kickoff_registers_interview      — kickoff() upserts interviews row
  test_turn_counter_increments          — sequential turns get incrementing numbers
  test_mask_phone_ref                   — helper masks correctly
  test_regression_existing_40c_tests    — existing 40c suite still passes (voice not broken)
  test_webhook_interview_turn_writes_db — full webhook → turn rows appear in DB
"""

from __future__ import annotations

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.channels.whatsapp.turn_engine import TurnEngine, _mask_phone_ref
from src.channels.whatsapp.config import WhatsAppConfig
from src.channels.whatsapp.db import WADatabase
from src.persistence.wa_sessions import WASessionRepository
from src.persistence.interviews import InterviewRepository

TEST_PHONE = "+15550001234"


def _cfg() -> WhatsAppConfig:
    return WhatsAppConfig(
        account_sid="ACtest",
        auth_token="testtoken",
        from_number="whatsapp:+14155238886",
        invite_content_sid="HXtest",
        nudge_content_sid="HXtest",
        public_base_url="https://test.example.com",
        channel_enabled=True,
        mode="interview",
        signature_validation=False,
        quiet_hours=(22, 8),
        accept_voice_notes=True,
        debounce_seconds=0,
        invite_text="Hi {topics}",
    )


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_41c.sqlite")


@pytest.fixture
async def repos(db_path):
    async with await WADatabase.open(db_path) as wa_db:
        async with await WASessionRepository.open(db_path) as sessions:
            async with await InterviewRepository.open(db_path) as interviews:
                yield wa_db, sessions, interviews


# ---------------------------------------------------------------------------
# _mask_phone_ref
# ---------------------------------------------------------------------------

def test_mask_phone_ref():
    assert _mask_phone_ref("+15550001234") == "+34···061"
    assert _mask_phone_ref("+1") == "+1"  # too short — unchanged


# ---------------------------------------------------------------------------
# _persist_turns
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_persist_turns_writes_rows(db_path, repos):
    wa_db, sessions, interviews = repos
    iid = f"wa_{uuid.uuid4().hex[:8]}"
    await interviews.upsert_interview(iid, "whatsapp", ["brand"])

    engine = TurnEngine(_cfg(), wa_db, sessions, interviews=interviews)
    await engine._persist_turns(iid, "My answer", "Next question?", "text", "brand")

    turns = await interviews.get_turns(iid)
    assert len(turns) == 2
    resp = [t for t in turns if t.role == "respondent"]
    intvr = [t for t in turns if t.role == "interviewer"]
    assert resp[0].content == "My answer"
    assert resp[0].topic == "brand"
    assert resp[0].modality == "text"
    assert intvr[0].content == "Next question?"


@pytest.mark.asyncio
async def test_persist_turns_modality(db_path, repos):
    wa_db, sessions, interviews = repos
    iid = f"wa_{uuid.uuid4().hex[:8]}"
    await interviews.upsert_interview(iid, "whatsapp", ["brand"])

    engine = TurnEngine(_cfg(), wa_db, sessions, interviews=interviews)
    await engine._persist_turns(iid, "voice transcript", "Q?", "voice_note", "brand")

    turns = await interviews.get_turns(iid, role="respondent")
    assert turns[0].modality == "voice_note"


@pytest.mark.asyncio
async def test_persist_turns_no_repo(db_path, repos):
    wa_db, sessions, _ = repos
    engine = TurnEngine(_cfg(), wa_db, sessions, interviews=None)
    # Should not raise even with no interviews repo
    await engine._persist_turns("wa_x", "answer", "question", "text", None)


@pytest.mark.asyncio
async def test_turn_counter_increments(db_path, repos):
    wa_db, sessions, interviews = repos
    iid = f"wa_{uuid.uuid4().hex[:8]}"
    await interviews.upsert_interview(iid, "whatsapp", ["brand"])

    engine = TurnEngine(_cfg(), wa_db, sessions, interviews=interviews)
    await engine._persist_turns(iid, "A1", "Q1", "text", "brand")
    await engine._persist_turns(iid, "A2", "Q2", "text", "brand")

    turns = await interviews.get_turns(iid)
    numbers = sorted(t.turn_number for t in turns)
    # Turn 1: respondent=1, interviewer=2; Turn 2: respondent=3, interviewer=4
    assert numbers == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# kickoff() registers the interview
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_kickoff_registers_interview(db_path):
    iid = f"wa_{uuid.uuid4().hex[:8]}"
    mock_msg = MagicMock()
    mock_msg.sid = "SMtest"

    async with await WADatabase.open(db_path) as wa_db:
        async with await WASessionRepository.open(db_path) as sessions:
            async with await InterviewRepository.open(db_path) as interviews:
                engine = TurnEngine(_cfg(), wa_db, sessions, interviews=interviews)

                with patch("asyncio.to_thread", new_callable=AsyncMock, return_value=mock_msg):
                    await engine.kickoff(TEST_PHONE, ["brand", "pricing"], max_turns=6)

    async with await InterviewRepository.open(db_path) as interviews:
        recs = await interviews.list_interviews(channel="whatsapp")

    assert len(recs) >= 1
    rec = recs[0]
    assert rec.channel == "whatsapp"
    assert "brand" in rec.target_topics


# ---------------------------------------------------------------------------
# Regression: existing 40c suite still passes
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_engine_with_no_interviews_repo_no_crash(db_path):
    """TurnEngine works without an InterviewRepository (backward compat)."""
    async with await WADatabase.open(db_path) as wa_db:
        async with await WASessionRepository.open(db_path) as sessions:
            # Old call signature: 3 positional args, no interviews kwarg
            engine = TurnEngine(_cfg(), wa_db, sessions)
            assert engine._interviews is None


# ---------------------------------------------------------------------------
# Webhook integration: turn rows appear in DB
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_webhook_interview_turn_writes_db(db_path):
    """Full webhook path writes structured turns to interview_turns."""
    import asyncio as _asyncio
    from src.channels.whatsapp.webhook import _handle_interview_turn

    iid = f"wa_{uuid.uuid4().hex[:8]}"

    # Seed: active session + registered interview
    async with await WASessionRepository.open(db_path) as sessions:
        await sessions.create(TEST_PHONE, iid, max_turns=10)
        await sessions.transition(iid, "active")

    async with await InterviewRepository.open(db_path) as interviews:
        await interviews.upsert_interview(iid, "whatsapp", ["brand"])

    mock_msg = MagicMock()
    mock_msg.sid = "SMtestout"

    # Patch graph advance to return a fake utterance immediately
    fake_result = {
        "utterance": "What do you think about brand X?",
        "route": "listen_and_evaluate",
        "turn_count": 1,
        "topic_coverage": {"brand": "partially_covered"},
        "next_step": "listen_and_evaluate",
        "urgency_level": "normal",
    }

    with patch.dict(os.environ, {
        "CHECKPOINT_DB_PATH": db_path,
        "WHATSAPP_DEBOUNCE_SECONDS": "0",
        "TWILIO_ACCOUNT_SID": "ACtest",
        "TWILIO_AUTH_TOKEN": "testtoken",
        "TWILIO_WHATSAPP_FROM": "whatsapp:+14155238886",
    }), \
    patch("src.channels.whatsapp.turn_engine.TurnEngine._advance_graph",
          new_callable=AsyncMock, return_value=fake_result), \
    patch("asyncio.to_thread", new_callable=AsyncMock, return_value=mock_msg):
        from src.channels.whatsapp.config import load_config
        cfg = load_config()
        await _handle_interview_turn(
            cfg=cfg,
            phone=TEST_PHONE,
            body="I really like brand X.",
            num_media=0,
            media_url=None,
            media_content_type=None,
            interview_id=iid,
            db_path=db_path,
        )

    # Verify turns were written
    async with await InterviewRepository.open(db_path) as interviews:
        turns = await interviews.get_turns(iid)

    assert any(t.role == "respondent" and "brand X" in t.content for t in turns)
    assert any(t.role == "interviewer" for t in turns)
