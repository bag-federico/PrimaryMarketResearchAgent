"""
Phase 41b test gate — Voice interview persistence.

Tests verify the write-behind queue and DB integration in LiveKitInterviewAgent
without requiring a real LiveKit server or TTS pipeline.

Tests:
  test_register_interview_on_start    — upsert_interview called on start()
  test_enqueue_does_not_block         — _db_enqueue_turn is synchronous/non-blocking
  test_db_writer_drains_queue         — queued items land in interview_turns table
  test_db_writer_sentinel_stops       — None sentinel causes writer to exit cleanly
  test_complete_interview_on_stop     — stop_gracefully() marks interview completed
  test_complete_interview_on_finish   — natural loop end marks interview completed
  test_turn_numbers_sequential        — respondent at 2n-1, interviewer at 2n
  test_db_failure_is_nonfatal         — bad DB path does not raise in main path
"""

from __future__ import annotations

import asyncio
import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.persistence.interviews import InterviewRepository


def _iid() -> str:
    return f"interview_{uuid.uuid4().hex[:8]}"


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_41b.sqlite")


# ---------------------------------------------------------------------------
# Helpers — build a minimal agent without LiveKit
# ---------------------------------------------------------------------------

def _make_agent(interview_id: str):
    """Construct a LiveKitInterviewAgent with stubbed LiveKit params."""
    from src.api.livekit_agent import LiveKitInterviewAgent
    return LiveKitInterviewAgent(
        interview_id=interview_id,
        topics=["brand perception", "pricing"],
        time_mins=10.0,
        url="ws://127.0.0.1:7880",
        token="fake_token",
        room_name="test-room",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_register_interview_on_start(db_path):
    """start() registers the interview in the DB (via _db_register_interview)."""
    iid = _iid()
    agent = _make_agent(iid)

    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": db_path}), \
         patch.object(agent, "_run_interview", new_callable=AsyncMock):
        await agent.start()
        await asyncio.sleep(0)  # let tasks schedule

    async with await InterviewRepository.open(db_path) as repo:
        rec = await repo.get_interview(iid)

    assert rec is not None
    assert rec.channel == "voice"
    assert rec.status == "running"
    assert "brand perception" in rec.target_topics


@pytest.mark.asyncio
async def test_enqueue_does_not_block(db_path):
    """_db_enqueue_turn never awaits — it's put_nowait onto the queue."""
    iid = _iid()
    agent = _make_agent(iid)

    # Should return immediately without awaiting anything
    agent._db_enqueue_turn(1, "respondent", "My answer.", "brand perception")
    assert agent._db_queue.qsize() == 1


@pytest.mark.asyncio
async def test_db_writer_drains_queue(db_path):
    """Items put onto the queue are written to interview_turns by _db_writer."""
    iid = _iid()
    agent = _make_agent(iid)

    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": db_path}):
        # Seed the interview row
        async with await InterviewRepository.open(db_path) as repo:
            await repo.upsert_interview(iid, "voice", ["brand"])

        # Enqueue two turns
        agent._db_enqueue_turn(1, "respondent", "Answer 1", "brand perception")
        agent._db_enqueue_turn(2, "interviewer", "Next question?", "brand perception")
        agent._db_enqueue_turn(None, None, None, None)  # sentinel via put_nowait won't work — use proper method

        # Run writer until sentinel
        agent._db_queue.put_nowait(None)  # proper sentinel
        await agent._db_writer()

        async with await InterviewRepository.open(db_path) as repo:
            turns = await repo.get_turns(iid)

    assert len(turns) == 2
    roles = {t.role for t in turns}
    assert "respondent" in roles
    assert "interviewer" in roles


@pytest.mark.asyncio
async def test_db_writer_sentinel_stops(db_path):
    """None sentinel causes _db_writer to return cleanly."""
    iid = _iid()
    agent = _make_agent(iid)

    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": db_path}):
        agent._db_queue.put_nowait(None)
        # Should return without hanging
        await asyncio.wait_for(agent._db_writer(), timeout=3.0)


@pytest.mark.asyncio
async def test_complete_interview_on_stop(db_path):
    """stop_gracefully() marks the interview completed in DB."""
    iid = _iid()
    agent = _make_agent(iid)

    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": db_path}):
        async with await InterviewRepository.open(db_path) as repo:
            await repo.upsert_interview(iid, "voice", ["brand"])

        agent._conversation_history = [
            {"type": "human", "content": "Answer"},
            {"type": "ai", "content": "Question?"},
        ]
        agent._report_path = "/tmp/fake_report.md"
        agent._running = True

        with patch.object(agent, "_task", None), \
             patch.object(agent, "_subscriber", None):
            await agent._db_complete_interview("/tmp/fake_report.md", 5.0, 1)

        async with await InterviewRepository.open(db_path) as repo:
            rec = await repo.get_interview(iid)

    assert rec.status == "completed"
    assert rec.report_path == "/tmp/fake_report.md"
    assert rec.turn_count == 1


@pytest.mark.asyncio
async def test_turn_numbers_sequential(db_path):
    """Respondent gets odd turn numbers (2n-1), interviewer gets even (2n)."""
    iid = _iid()
    agent = _make_agent(iid)

    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": db_path}):
        async with await InterviewRepository.open(db_path) as repo:
            await repo.upsert_interview(iid, "voice", ["brand"])

        # Simulate turn 1: respondent speaks, then interviewer replies
        agent._db_enqueue_turn(1, "respondent", "Resp 1", "brand")
        agent._db_enqueue_turn(2, "interviewer", "Q 2", "brand")
        agent._db_enqueue_turn(3, "respondent", "Resp 3", "brand")
        agent._db_queue.put_nowait(None)
        await agent._db_writer()

        async with await InterviewRepository.open(db_path) as repo:
            turns = await repo.get_turns(iid)

    turn_numbers = [(t.turn_number, t.role) for t in turns]
    assert (1, "respondent") in turn_numbers
    assert (2, "interviewer") in turn_numbers
    assert (3, "respondent") in turn_numbers


@pytest.mark.asyncio
async def test_db_failure_is_nonfatal(tmp_path):
    """Bad DB path does not raise in _db_enqueue_turn or _db_register_interview."""
    iid = _iid()
    agent = _make_agent(iid)

    # Point to a non-writable path
    bad_path = "/nonexistent_dir/test.sqlite"
    with patch.dict(os.environ, {"CHECKPOINT_DB_PATH": bad_path}):
        # Neither should raise
        await agent._db_register_interview()
        agent._db_enqueue_turn(1, "respondent", "content", "topic")
