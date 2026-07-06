"""
Durable LangGraph checkpointer backed by SQLite (Phase 40a).

Thread identity convention: thread_id = interview_id (UUID).

Voice channel continues using MemorySaver (src/graph.py:_build_checkpointer).
The WhatsApp channel uses get_async_checkpointer() from this module.
Voice migration behind CHECKPOINTER=sqlite is a separate commit, pending 40a test gate.

The singleton holds one aiosqlite connection per process with WAL mode enabled so
concurrent readers (researcher dashboard) never block the write path (turn engine).
"""

from __future__ import annotations

import asyncio
import os

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

_saver: AsyncSqliteSaver | None = None
_conn: aiosqlite.Connection | None = None
_lock: asyncio.Lock | None = None


def _get_lock() -> asyncio.Lock:
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


async def get_async_checkpointer() -> AsyncSqliteSaver:
    """Return (and lazily initialise) the process-wide AsyncSqliteSaver.

    Uses CHECKPOINT_DB_PATH env var (default ./data/checkpoints.sqlite).
    setup() runs PRAGMA journal_mode=WAL and creates tables on first call.
    """
    global _saver, _conn

    if _saver is not None:
        return _saver

    async with _get_lock():
        if _saver is not None:
            return _saver

        db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

        _conn = await aiosqlite.connect(db_path)
        _saver = AsyncSqliteSaver(_conn)
        await _saver.setup()

    return _saver


async def close_async_checkpointer() -> None:
    """Close the singleton connection (call on app shutdown or in tests)."""
    global _saver, _conn
    if _conn is not None:
        await _conn.close()
        _conn = None
        _saver = None
