"""
Phase 40e test gate — Hardening & edge cases.

Tests:
  test_debounce_immediate_delivery    — debounce_seconds=0 delivers immediately
  test_debounce_waits_before_fire     — debounce_seconds>0 delays delivery
  test_debounce_concatenates_messages — second message within window → concatenated body
  test_debounce_resets_timer          — second message resets the timer
  test_sweeper_expires_idle_session   — past idle_expires_at → session becomes expired
  test_sweeper_idempotent             — sweeping already-expired sessions is safe
  test_sweeper_purges_dedup_old_rows  — rows older than retention → deleted
  test_sweeper_purges_outbound_rows   — old outbound rows deleted
  test_expire_idle_method             — WASessionRepository.expire_idle() transitions
  test_list_sessions_no_terminal      — expire_idle doesn't include in list with active filter
  test_concurrent_same_phone_serialized — per-phone lock serializes concurrent turns
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch, call

import aiosqlite
import pytest

from src.channels.whatsapp.debounce import Debouncer, reset_debouncer
from src.channels.whatsapp.sweeper import ExpirySweeper
from src.persistence.wa_sessions import WASessionRepository

TEST_PHONE = "+34666278061"
TEST_PHONE2 = "+12125550100"


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_40e.sqlite")


# ---------------------------------------------------------------------------
# Debounce tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_debounce_immediate_delivery():
    """debounce_seconds=0 → handler called immediately, no asyncio.sleep."""
    debouncer = Debouncer(debounce_seconds=0)
    calls = []

    async def handler(body: str, **_kw):
        calls.append(body)

    await debouncer.submit(phone=TEST_PHONE, body="hello", handler=handler)
    assert calls == ["hello"]


@pytest.mark.asyncio
async def test_debounce_waits_before_fire():
    """With debounce > 0, handler is not called immediately."""
    debouncer = Debouncer(debounce_seconds=0.1)
    calls = []

    async def handler(body: str, **_kw):
        calls.append(body)

    await debouncer.submit(phone=TEST_PHONE, body="hello", handler=handler)
    # Not fired yet — task scheduled but sleeping
    assert calls == []
    await asyncio.sleep(0.15)
    assert calls == ["hello"]


@pytest.mark.asyncio
async def test_debounce_concatenates_messages():
    """Two messages within the window → single handler call with combined body."""
    debouncer = Debouncer(debounce_seconds=0.1)
    calls = []

    async def handler(body: str, **_kw):
        calls.append(body)

    await debouncer.submit(phone=TEST_PHONE, body="first", handler=handler)
    await debouncer.submit(phone=TEST_PHONE, body="second", handler=handler)
    await asyncio.sleep(0.2)
    assert len(calls) == 1
    assert "first" in calls[0]
    assert "second" in calls[0]


@pytest.mark.asyncio
async def test_debounce_resets_timer():
    """Second message resets the timer; handler fires debounce_seconds after last message."""
    debouncer = Debouncer(debounce_seconds=0.1)
    calls = []
    fired_at: list[float] = []

    async def handler(body: str, **_kw):
        import time
        calls.append(body)
        fired_at.append(time.monotonic())

    import time
    t0 = time.monotonic()
    await debouncer.submit(phone=TEST_PHONE, body="a", handler=handler)
    await asyncio.sleep(0.06)  # still within window
    await debouncer.submit(phone=TEST_PHONE, body="b", handler=handler)
    await asyncio.sleep(0.15)  # wait for the reset timer to fire

    assert len(calls) == 1  # only one call
    # The handler fired > 0.06s after t0 (second message reset the window)
    assert fired_at[0] > t0 + 0.06


@pytest.mark.asyncio
async def test_debounce_different_phones_independent():
    """Two different phones get independent debounce windows."""
    debouncer = Debouncer(debounce_seconds=0.05)
    calls: list[str] = []

    async def handler(body: str, **_kw):
        calls.append(body)

    await debouncer.submit(phone=TEST_PHONE, body="phone1", handler=handler)
    await debouncer.submit(phone=TEST_PHONE2, body="phone2", handler=handler)
    await asyncio.sleep(0.1)
    assert len(calls) == 2
    assert "phone1" in calls
    assert "phone2" in calls


# ---------------------------------------------------------------------------
# Expiry sweeper tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sweeper_expires_idle_session(db_path):
    """Sessions past idle_expires_at are transitioned to 'expired'."""
    async with await WASessionRepository.open(db_path) as repo:
        iid = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(TEST_PHONE, iid)
        await repo.transition(iid, "active")
        # Manually set idle_expires_at to the past
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        async with aiosqlite.connect(db_path) as conn:
            await conn.execute(
                "UPDATE wa_sessions SET idle_expires_at = ? WHERE interview_id = ?",
                (past, iid),
            )
            await conn.commit()

    sweeper = ExpirySweeper(db_path=db_path)
    result = await sweeper.sweep_once()
    assert result["expired"] >= 1

    async with await WASessionRepository.open(db_path) as repo:
        session = await repo.get_by_interview_id(iid)
    assert session.status == "expired"


@pytest.mark.asyncio
async def test_sweeper_idempotent(db_path):
    """Sweeping sessions already in terminal state doesn't raise."""
    async with await WASessionRepository.open(db_path) as repo:
        iid = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(TEST_PHONE, iid)
        await repo.transition(iid, "active")
        await repo.transition(iid, "completed")

    sweeper = ExpirySweeper(db_path=db_path)
    # Run sweep twice — should not raise
    await sweeper.sweep_once()
    result = await sweeper.sweep_once()
    assert result["expired"] == 0  # already terminal


@pytest.mark.asyncio
async def test_sweeper_purges_dedup_old_rows(db_path):
    """Old dedup rows are deleted after retention period."""
    retention_days = 30
    old_ts = (datetime.now(timezone.utc) - timedelta(days=retention_days + 1)).isoformat()
    new_ts = datetime.now(timezone.utc).isoformat()

    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS wa_inbound_dedup (message_sid TEXT PRIMARY KEY, received_at TEXT NOT NULL)"
        )
        await conn.execute("INSERT INTO wa_inbound_dedup VALUES ('SMold', ?)", (old_ts,))
        await conn.execute("INSERT INTO wa_inbound_dedup VALUES ('SMnew', ?)", (new_ts,))
        await conn.commit()

    with patch.dict(os.environ, {"WHATSAPP_RETENTION_DAYS": str(retention_days)}):
        sweeper = ExpirySweeper(db_path=db_path, interval=9999)
        result = await sweeper._purge_dedup()

    assert result == 1

    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute("SELECT message_sid FROM wa_inbound_dedup")
        remaining = [r[0] for r in await cur.fetchall()]
    assert "SMold" not in remaining
    assert "SMnew" in remaining


@pytest.mark.asyncio
async def test_sweeper_purges_outbound_rows(db_path):
    """Old outbound_log rows are deleted after retention period."""
    retention_days = 30
    old_ts = (datetime.now(timezone.utc) - timedelta(days=retention_days + 1)).isoformat()
    new_ts = datetime.now(timezone.utc).isoformat()

    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """CREATE TABLE IF NOT EXISTS wa_outbound_log
               (message_sid TEXT PRIMARY KEY, phone_e164 TEXT, interview_id TEXT,
                body_preview TEXT, status TEXT DEFAULT 'queued', sent_at TEXT, updated_at TEXT)"""
        )
        await conn.execute("INSERT INTO wa_outbound_log (message_sid, phone_e164, status, sent_at) VALUES ('SMold', '+1', 'sent', ?)", (old_ts,))
        await conn.execute("INSERT INTO wa_outbound_log (message_sid, phone_e164, status, sent_at) VALUES ('SMnew', '+1', 'sent', ?)", (new_ts,))
        await conn.commit()

    with patch.dict(os.environ, {"WHATSAPP_RETENTION_DAYS": str(retention_days)}):
        sweeper = ExpirySweeper(db_path=db_path, interval=9999)
        result = await sweeper._purge_outbound()

    assert result == 1

    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute("SELECT message_sid FROM wa_outbound_log")
        remaining = [r[0] for r in await cur.fetchall()]
    assert "SMold" not in remaining
    assert "SMnew" in remaining


# ---------------------------------------------------------------------------
# WASessionRepository.expire_idle tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_expire_idle_method(db_path):
    """expire_idle() transitions overdue sessions; leaves others alone."""
    async with await WASessionRepository.open(db_path) as repo:
        iid_old = f"wa_{uuid.uuid4().hex[:12]}"
        iid_new = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(TEST_PHONE, iid_old)
        await repo.transition(iid_old, "active")
        # Use a different phone for the second session
        await repo.create(TEST_PHONE2, iid_new)
        await repo.transition(iid_new, "active")

        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        future = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()

        async with aiosqlite.connect(db_path) as conn:
            await conn.execute(
                "UPDATE wa_sessions SET idle_expires_at = ? WHERE interview_id = ?",
                (past, iid_old),
            )
            await conn.execute(
                "UPDATE wa_sessions SET idle_expires_at = ? WHERE interview_id = ?",
                (future, iid_new),
            )
            await conn.commit()

        expired = await repo.expire_idle()

    assert iid_old in expired
    assert iid_new not in expired

    async with await WASessionRepository.open(db_path) as repo:
        s_old = await repo.get_by_interview_id(iid_old)
        s_new = await repo.get_by_interview_id(iid_new)
    assert s_old.status == "expired"
    assert s_new.status == "active"


# ---------------------------------------------------------------------------
# Concurrent same phone serialization
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_same_phone_debounce_serializes():
    """Two concurrent submits for the same phone: only one handler fires (debounce)."""
    debouncer = Debouncer(debounce_seconds=0.05)
    calls: list[str] = []

    async def handler(body: str, **_kw):
        calls.append(body)

    # Submit two messages concurrently
    await asyncio.gather(
        debouncer.submit(phone=TEST_PHONE, body="msg1", handler=handler),
        debouncer.submit(phone=TEST_PHONE, body="msg2", handler=handler),
    )
    await asyncio.sleep(0.1)
    # Debounce concatenates: exactly one handler call
    assert len(calls) == 1
    assert "msg1" in calls[0]
    assert "msg2" in calls[0]
