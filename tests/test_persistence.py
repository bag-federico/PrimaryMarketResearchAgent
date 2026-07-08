"""
Phase 40a test gate — persistence layer.

Tests:
  test_checkpoint_roundtrip           — 3 turns → re-instantiate saver → turn 4; state intact
  test_checkpoint_restart_subprocess  — fresh subprocess reads checkpoint written by this process
  test_registry_one_active_per_phone  — partial unique index prevents duplicate active sessions
  test_registry_illegal_transition    — allowed-transitions guard raises ValueError
  test_voice_regression               — MemorySaver still default; existing graph.py path unchanged

No LLM, no LiveKit, no Twilio required. All I/O uses temp SQLite files.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import textwrap
import uuid
from typing import Annotated, TypedDict

import operator

import aiosqlite
import pytest
from langgraph.graph import StateGraph


# ---------------------------------------------------------------------------
# Counter graph — defined at module level so Annotated resolves operator here
# ---------------------------------------------------------------------------

class _CountState(TypedDict):
    n: Annotated[int, operator.add]


def _make_graph() -> StateGraph:
    """A deterministic counter graph — no LLM, no I/O."""
    builder = StateGraph(_CountState)
    builder.add_node("inc", lambda s: {"n": 1})
    builder.set_entry_point("inc")
    builder.set_finish_point("inc")
    return builder


# ---------------------------------------------------------------------------
# test_checkpoint_roundtrip
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_checkpoint_roundtrip(tmp_path):
    """3 turns via saver-A → re-open saver-B from same file → turn 4 picks up at n=4."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = str(tmp_path / "ckpt.sqlite")
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    graph = _make_graph()

    # Saver A — write 3 turns
    async with aiosqlite.connect(db) as conn_a:
        saver_a = AsyncSqliteSaver(conn_a)
        app_a = graph.compile(checkpointer=saver_a)
        for _ in range(3):
            result = await app_a.ainvoke({"n": 0}, config)
        assert result["n"] == 3

    # Saver B — fresh connection, same file → resume
    async with aiosqlite.connect(db) as conn_b:
        saver_b = AsyncSqliteSaver(conn_b)
        app_b = graph.compile(checkpointer=saver_b)
        result = await app_b.ainvoke({"n": 0}, config)

    assert result["n"] == 4, f"Expected n=4 after resume, got {result['n']}"

    # Verify checkpoint is readable directly
    async with aiosqlite.connect(db) as conn_c:
        saver_c = AsyncSqliteSaver(conn_c)
        ckpt = await saver_c.aget(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        )
    assert ckpt is not None
    assert ckpt["channel_values"]["n"] == 4


# ---------------------------------------------------------------------------
# test_checkpoint_restart_subprocess
# ---------------------------------------------------------------------------

_READER_SCRIPT = textwrap.dedent("""\
    import asyncio, sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async def main():
        db_path, thread_id = sys.argv[1], sys.argv[2]
        async with aiosqlite.connect(db_path) as conn:
            saver = AsyncSqliteSaver(conn)
            ckpt = await saver.aget(
                {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
            )
        if ckpt and "channel_values" in ckpt:
            print("n=" + str(ckpt["channel_values"].get("n", "MISSING")))
        else:
            print("EMPTY")

    asyncio.run(main())
""")


@pytest.mark.asyncio
async def test_checkpoint_restart_subprocess(tmp_path):
    """A fresh subprocess reads checkpoints written by this process — no shared memory."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = str(tmp_path / "ckpt_sub.sqlite")
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    graph = _make_graph()

    # Write 3 turns in-process
    async with aiosqlite.connect(db) as conn:
        saver = AsyncSqliteSaver(conn)
        app = graph.compile(checkpointer=saver)
        for _ in range(3):
            await app.ainvoke({"n": 0}, config)

    # Spawn subprocess reader
    script_path = str(tmp_path / "_reader.py")
    with open(script_path, "w") as f:
        f.write(_READER_SCRIPT)

    proc = subprocess.run(
        [sys.executable, script_path, db, thread_id],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
    output = proc.stdout.strip()
    assert output == "n=3", f"Expected 'n=3', got {output!r}"


# ---------------------------------------------------------------------------
# test_registry_one_active_per_phone
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_registry_one_active_per_phone(tmp_path):
    """Partial unique index prevents a second active session for the same phone."""
    from src.persistence.wa_sessions import WASessionRepository

    db = str(tmp_path / "wa.sqlite")
    async with await WASessionRepository.open(db) as repo:
        phone = "+15550001234"
        iid_1 = str(uuid.uuid4())
        iid_2 = str(uuid.uuid4())
        iid_3 = str(uuid.uuid4())

        # First session — should succeed
        s1 = await repo.create(phone, iid_1)
        assert s1.status == "invited"

        # Second active session for same phone — must fail
        with pytest.raises(aiosqlite.IntegrityError):
            await repo.create(phone, iid_2)

        # Complete the first session via valid transition path
        await repo.transition(iid_1, "active")
        await repo.transition(iid_1, "completed")

        # Now a new session for the same phone is allowed (no active row)
        s3 = await repo.create(phone, iid_3)
        assert s3.status == "invited"

        # Different phone always works regardless
        other_phone = "+34999000111"
        s_other = await repo.create(other_phone, str(uuid.uuid4()))
        assert s_other.phone_e164 == other_phone


# ---------------------------------------------------------------------------
# test_registry_illegal_transition
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_registry_illegal_transition(tmp_path):
    """Allowed-transitions map raises ValueError on illegal moves."""
    from src.persistence.wa_sessions import WASessionRepository

    db = str(tmp_path / "wa_trans.sqlite")
    async with await WASessionRepository.open(db) as repo:
        phone = "+34111222333"
        iid = str(uuid.uuid4())

        await repo.create(phone, iid)

        # Valid path: invited → active → completed
        await repo.transition(iid, "active")
        await repo.transition(iid, "completed")

        # completed is terminal — any further transition must raise
        with pytest.raises(ValueError, match="Illegal transition"):
            await repo.transition(iid, "active")

        with pytest.raises(ValueError, match="Illegal transition"):
            await repo.transition(iid, "opted_out")

        # invited → awaiting_respondent is also invalid (not in the map)
        phone2 = "+34444555666"
        iid2 = str(uuid.uuid4())
        await repo.create(phone2, iid2)
        with pytest.raises(ValueError, match="Illegal transition"):
            await repo.transition(iid2, "awaiting_respondent")


# ---------------------------------------------------------------------------
# test_registry_turn_tracking
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_registry_turn_tracking(tmp_path):
    """increment_turn, touch_inbound, touch_outbound update correctly."""
    from src.persistence.wa_sessions import WASessionRepository

    db = str(tmp_path / "wa_turns.sqlite")
    async with await WASessionRepository.open(db) as repo:
        iid = str(uuid.uuid4())
        await repo.create("+34700000001", iid, max_turns=5)
        await repo.transition(iid, "active")

        assert await repo.increment_turn(iid) == 1
        assert await repo.increment_turn(iid) == 2
        assert await repo.increment_turn(iid) == 3

        session = await repo.get_by_interview_id(iid)
        assert session is not None
        assert session.turn_count == 3
        assert session.max_turns == 5

        await repo.touch_inbound(iid)
        await repo.touch_outbound(iid)

        session = await repo.get_by_interview_id(iid)
        assert session.last_inbound_at is not None
        assert session.last_outbound_at is not None
        assert session.window_open  # just refreshed


# ---------------------------------------------------------------------------
# test_voice_regression
# ---------------------------------------------------------------------------

def test_voice_regression():
    """MemorySaver is still the default — _build_checkpointer() unchanged for voice path."""
    from langgraph.checkpoint.memory import MemorySaver

    from src.graph import _build_checkpointer

    ckpt = _build_checkpointer()
    assert isinstance(ckpt, MemorySaver), (
        "_build_checkpointer() must return MemorySaver by default "
        "(voice regression: WhatsApp migration behind env var is a separate commit)"
    )


def test_checkpointer_module_importable():
    """Persistence modules import cleanly — no side-effects at import time."""
    from src.persistence import checkpointer  # noqa: F401
    from src.persistence import wa_sessions   # noqa: F401
