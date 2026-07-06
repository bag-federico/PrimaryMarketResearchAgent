"""
WhatsApp-specific database tables (Phase 40b).

Tables managed here (same SQLite file as wa_sessions / LangGraph checkpoints):
  wa_inbound_dedup  — idempotency: MessageSid PRIMARY KEY prevents double-processing
  wa_outbound_log   — delivery tracking: one row per outbound MessageSid
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import aiosqlite

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS wa_inbound_dedup (
    message_sid  TEXT PRIMARY KEY,
    received_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wa_outbound_log (
    message_sid  TEXT PRIMARY KEY,
    phone_e164   TEXT NOT NULL,
    interview_id TEXT,
    body_preview TEXT,
    status       TEXT NOT NULL DEFAULT 'queued',
    sent_at      TEXT NOT NULL,
    updated_at   TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WADatabase:
    """Manages wa_inbound_dedup and wa_outbound_log tables."""

    def __init__(self, conn: aiosqlite.Connection, path: str | None = None) -> None:
        self._conn = conn
        self._path = path

    @classmethod
    async def open(cls, db_path: str | None = None) -> "WADatabase":
        path = db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.executescript(_DDL)
        await conn.commit()
        return cls(conn, path=path)

    async def close(self) -> None:
        await self._conn.close()

    async def __aenter__(self) -> "WADatabase":
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Idempotency
    # ------------------------------------------------------------------

    async def claim_inbound(self, message_sid: str) -> bool:
        """Insert message_sid. Returns True if new (first time seen), False if duplicate."""
        try:
            await self._conn.execute(
                "INSERT INTO wa_inbound_dedup (message_sid, received_at) VALUES (?, ?)",
                (message_sid, _now()),
            )
            await self._conn.commit()
            return True
        except aiosqlite.IntegrityError:
            return False

    # ------------------------------------------------------------------
    # Outbound log
    # ------------------------------------------------------------------

    async def log_outbound(
        self,
        message_sid: str,
        phone_e164: str,
        body_preview: str,
        interview_id: str | None = None,
    ) -> None:
        await self._conn.execute(
            """INSERT OR IGNORE INTO wa_outbound_log
               (message_sid, phone_e164, interview_id, body_preview, status, sent_at)
               VALUES (?, ?, ?, ?, 'queued', ?)""",
            (message_sid, phone_e164, interview_id, body_preview[:200], _now()),
        )
        await self._conn.commit()

    async def update_delivery_status(self, message_sid: str, status: str) -> None:
        await self._conn.execute(
            "UPDATE wa_outbound_log SET status = ?, updated_at = ? WHERE message_sid = ?",
            (status, _now(), message_sid),
        )
        await self._conn.commit()
