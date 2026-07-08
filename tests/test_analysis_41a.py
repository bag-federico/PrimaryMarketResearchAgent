"""
Phase 41a test gate — Unified interview registry and turn table.

Tests:
  test_schema_creates_tables            — both tables exist after open()
  test_upsert_interview_insert          — new interview row written correctly
  test_upsert_interview_idempotent      — re-run does not raise, status updated
  test_complete_interview               — completed_at / report_path / turn_count set
  test_get_interview_not_found          — unknown id returns None
  test_list_interviews_channel_filter   — channel filter respected
  test_list_interviews_status_filter    — status filter respected
  test_record_turn                      — turn row written with correct fields
  test_record_turn_idempotent           — OR IGNORE prevents duplicate
  test_get_turns_role_filter            — get_turns(role=) filters correctly
  test_get_turns_for_analysis           — multi-interview fetch, optional topic filter
  test_get_unembedded_turns             — only respondent turns with no embedding
  test_update_embedding                 — blob stored and retrieved correctly
  test_migrate_script_runs              — migration script runs without error on empty DB
  test_migrate_backfill_wa_sessions     — existing wa_sessions backfilled into interviews
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import uuid
from datetime import datetime, timezone

import aiosqlite
import pytest

from src.persistence.interviews import InterviewRepository, TurnRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iid() -> str:
    return f"test_{uuid.uuid4().hex[:8]}"


@pytest.fixture
async def repo(tmp_path):
    db_path = str(tmp_path / "test_41a.sqlite")
    async with await InterviewRepository.open(db_path) as r:
        yield r


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_41a.sqlite")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_schema_creates_tables(db_path):
    async with await InterviewRepository.open(db_path):
        pass
    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('interviews','interview_turns')"
        )
        names = {r[0] for r in await cur.fetchall()}
    assert "interviews" in names
    assert "interview_turns" in names


# ---------------------------------------------------------------------------
# Interview CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upsert_interview_insert(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", ["brand", "pricing"])
    rec = await repo.get_interview(iid)
    assert rec is not None
    assert rec.interview_id == iid
    assert rec.channel == "voice"
    assert rec.target_topics == ["brand", "pricing"]
    assert rec.status == "running"
    assert rec.completed_at is None


@pytest.mark.asyncio
async def test_upsert_interview_idempotent(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", ["brand"], status="running")
    await repo.upsert_interview(iid, "voice", ["brand"], status="completed")
    rec = await repo.get_interview(iid)
    assert rec.status == "completed"


@pytest.mark.asyncio
async def test_complete_interview(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "whatsapp", ["topic1"], respondent_ref="+34···061")
    await repo.complete_interview(iid, report_path="/tmp/rpt.md", time_elapsed_mins=12.5, turn_count=8)
    rec = await repo.get_interview(iid)
    assert rec.status == "completed"
    assert rec.completed_at is not None
    assert rec.report_path == "/tmp/rpt.md"
    assert rec.time_elapsed_mins == pytest.approx(12.5)
    assert rec.turn_count == 8


@pytest.mark.asyncio
async def test_get_interview_not_found(repo):
    assert await repo.get_interview("nonexistent") is None


@pytest.mark.asyncio
async def test_list_interviews_channel_filter(repo):
    v_id, wa_id = _iid(), _iid()
    await repo.upsert_interview(v_id, "voice", [])
    await repo.upsert_interview(wa_id, "whatsapp", [])
    voice = await repo.list_interviews(channel="voice")
    wa = await repo.list_interviews(channel="whatsapp")
    v_ids = [r.interview_id for r in voice]
    wa_ids = [r.interview_id for r in wa]
    assert v_id in v_ids
    assert wa_id not in v_ids
    assert wa_id in wa_ids
    assert v_id not in wa_ids


@pytest.mark.asyncio
async def test_list_interviews_status_filter(repo):
    r_id, c_id = _iid(), _iid()
    await repo.upsert_interview(r_id, "voice", [], status="running")
    await repo.upsert_interview(c_id, "voice", [], status="completed")
    running = await repo.list_interviews(status="running")
    completed = await repo.list_interviews(status="completed")
    assert r_id in [r.interview_id for r in running]
    assert c_id not in [r.interview_id for r in running]
    assert c_id in [r.interview_id for r in completed]


# ---------------------------------------------------------------------------
# Turn CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_record_turn(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "whatsapp", ["brand"])
    await repo.record_turn(iid, 1, "respondent", "I love the brand.", topic="brand", modality="text")
    turns = await repo.get_turns(iid)
    assert len(turns) == 1
    t = turns[0]
    assert t.interview_id == iid
    assert t.turn_number == 1
    assert t.role == "respondent"
    assert t.content == "I love the brand."
    assert t.topic == "brand"
    assert t.modality == "text"
    assert t.embedding is None


@pytest.mark.asyncio
async def test_record_turn_idempotent(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", [])
    await repo.record_turn(iid, 1, "respondent", "Answer A")
    await repo.record_turn(iid, 1, "respondent", "Answer B")  # same (interview_id, turn_number, role)
    turns = await repo.get_turns(iid, role="respondent")
    assert len(turns) == 1
    assert turns[0].content == "Answer A"  # first write wins (INSERT OR IGNORE)


@pytest.mark.asyncio
async def test_get_turns_role_filter(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", [])
    await repo.record_turn(iid, 1, "interviewer", "What do you think?")
    await repo.record_turn(iid, 1, "respondent", "I think it's great.")
    respondents = await repo.get_turns(iid, role="respondent")
    assert len(respondents) == 1
    assert respondents[0].role == "respondent"


@pytest.mark.asyncio
async def test_get_turns_for_analysis(repo):
    id1, id2 = _iid(), _iid()
    for iid in (id1, id2):
        await repo.upsert_interview(iid, "whatsapp", ["brand", "pricing"])
    await repo.record_turn(id1, 1, "respondent", "brand response 1", topic="brand")
    await repo.record_turn(id1, 2, "respondent", "pricing response 1", topic="pricing")
    await repo.record_turn(id2, 1, "respondent", "brand response 2", topic="brand")
    await repo.record_turn(id2, 2, "respondent", "pricing response 2", topic="pricing")

    # All respondent turns across both interviews
    all_turns = await repo.get_turns_for_analysis([id1, id2])
    assert len(all_turns) == 4

    # Only brand turns
    brand_turns = await repo.get_turns_for_analysis([id1, id2], topic="brand")
    assert len(brand_turns) == 2
    assert all(t.topic == "brand" for t in brand_turns)

    # Empty list
    assert await repo.get_turns_for_analysis([]) == []


@pytest.mark.asyncio
async def test_get_unembedded_turns(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", [])
    await repo.record_turn(iid, 1, "respondent", "Needs embedding")
    await repo.record_turn(iid, 2, "respondent", "Also needs embedding")
    await repo.record_turn(iid, 1, "interviewer", "Should NOT be returned")

    unembedded = await repo.get_unembedded_turns(limit=10)
    roles = {t.role for t in unembedded}
    assert "interviewer" not in roles
    assert len([t for t in unembedded if t.interview_id == iid]) == 2


@pytest.mark.asyncio
async def test_update_embedding(repo):
    iid = _iid()
    await repo.upsert_interview(iid, "voice", [])
    await repo.record_turn(iid, 1, "respondent", "Some answer")

    # Get turn id
    async with repo._conn.execute(
        "SELECT id FROM interview_turns WHERE interview_id = ?", (iid,)
    ) as cur:
        row = await cur.fetchone()
    turn_id = row[0]

    # Store a 4-float embedding
    vec = struct.pack("4f", 0.1, 0.2, 0.3, 0.4)
    await repo.update_embedding(turn_id, vec)

    turns = await repo.get_turns(iid)
    assert turns[0].embedding == vec


# ---------------------------------------------------------------------------
# Migration script
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_migrate_script_runs(tmp_path):
    """Migration script completes without error on a fresh DB."""
    db_path = str(tmp_path / "mig_test.sqlite")
    with pytest.MonkeyPatch().context() as mp:
        mp.setenv("CHECKPOINT_DB_PATH", db_path)
        from scripts.migrate_41a import run
        await run(db_path)

    # Tables must exist
    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('interviews','interview_turns')"
        )
        names = {r[0] for r in await cur.fetchall()}
    assert "interviews" in names
    assert "interview_turns" in names


@pytest.mark.asyncio
async def test_migrate_backfill_wa_sessions(tmp_path):
    """Existing wa_sessions are backfilled into interviews table."""
    db_path = str(tmp_path / "mig_wa.sqlite")

    # Seed wa_sessions table
    from src.persistence.wa_sessions import WASessionRepository
    async with await WASessionRepository.open(db_path) as sess_repo:
        iid1 = f"wa_{uuid.uuid4().hex[:12]}"
        iid2 = f"wa_{uuid.uuid4().hex[:12]}"
        await sess_repo.create("+15550001234", iid1, max_turns=8)
        await sess_repo.create("+12125550100", iid2, max_turns=10)
        await sess_repo.transition(iid1, "active")
        await sess_repo.transition(iid1, "completed")

    from scripts.migrate_41a import run
    await run(db_path)

    async with await InterviewRepository.open(db_path) as repo:
        recs = await repo.list_interviews(channel="whatsapp")

    rec_ids = {r.interview_id for r in recs}
    assert iid1 in rec_ids
    assert iid2 in rec_ids

    completed = [r for r in recs if r.interview_id == iid1]
    assert completed[0].status == "completed"
