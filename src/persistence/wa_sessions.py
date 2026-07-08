"""
Session registry for WhatsApp async interviews (Phase 40a).

Table wa_sessions enforces at most one active row per phone via a partial unique index
(SQLite partial indexes supported since 3.8.0). Historical rows (completed / expired /
opted_out) are kept for audit; only the active row is constrained.

Allowed status transitions (all others raise ValueError):
  invited           → active, expired, opted_out
  active            → awaiting_respondent, completed, opted_out, expired
  awaiting_respondent → active, completed, opted_out, expired
  expired           → (terminal)
  opted_out         → (terminal)
  completed         → (terminal)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

import aiosqlite

WaStatus = Literal[
    "invited", "active", "awaiting_respondent", "expired", "opted_out", "completed"
]

_ALLOWED: dict[str, frozenset[str]] = {
    "invited":              frozenset({"active", "expired", "opted_out"}),
    "active":               frozenset({"awaiting_respondent", "completed", "opted_out", "expired"}),
    "awaiting_respondent":  frozenset({"active", "completed", "opted_out", "expired"}),
    "expired":              frozenset(),
    "opted_out":            frozenset(),
    "completed":            frozenset(),
}

_ACTIVE_STATUSES = ("invited", "active", "awaiting_respondent")

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS wa_sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    phone_e164      TEXT NOT NULL,
    interview_id    TEXT NOT NULL UNIQUE,
    status          TEXT NOT NULL DEFAULT 'invited',
    turn_count      INTEGER NOT NULL DEFAULT 0,
    max_turns       INTEGER NOT NULL DEFAULT 10,
    last_inbound_at TEXT,
    last_outbound_at TEXT,
    window_expires_at TEXT,
    idle_expires_at TEXT,
    respondent_tz   TEXT NOT NULL DEFAULT 'UTC',
    created_at      TEXT NOT NULL,
    target_topics   TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_per_phone
    ON wa_sessions (phone_e164)
    WHERE status IN ('invited', 'active', 'awaiting_respondent');
"""

_SELECT_COLS = """
    phone_e164, interview_id, status, turn_count, max_turns,
    created_at, last_inbound_at, last_outbound_at,
    window_expires_at, idle_expires_at, respondent_tz, target_topics
"""


@dataclass
class WaSession:
    phone_e164: str
    interview_id: str
    status: str
    turn_count: int
    max_turns: int
    created_at: str
    last_inbound_at: str | None
    last_outbound_at: str | None
    window_expires_at: str | None
    idle_expires_at: str | None
    respondent_tz: str
    target_topics: list[str] = None  # type: ignore[assignment]

    @property
    def is_active(self) -> bool:
        return self.status in _ACTIVE_STATUSES

    @property
    def window_open(self) -> bool:
        if not self.window_expires_at:
            return False
        return datetime.fromisoformat(self.window_expires_at) > datetime.now(timezone.utc)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _in_hours(h: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=h)).isoformat()


class WASessionRepository:
    """Async repository for wa_sessions. One connection per instance."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    async def open(cls, db_path: str | None = None) -> "WASessionRepository":
        """Open a connection and ensure the schema exists."""
        path = db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.executescript(_DDL)
        await conn.commit()
        # Migrate: add target_topics column to existing tables
        try:
            await conn.execute("ALTER TABLE wa_sessions ADD COLUMN target_topics TEXT")
            await conn.commit()
        except Exception:
            pass  # Column already exists
        return cls(conn)

    async def close(self) -> None:
        await self._conn.close()

    async def __aenter__(self) -> "WASessionRepository":
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def _row(self, row: aiosqlite.Row) -> WaSession:
        import json as _json
        raw_topics = row["target_topics"]
        try:
            topics = _json.loads(raw_topics) if raw_topics else []
        except Exception:
            topics = []
        return WaSession(
            phone_e164=row["phone_e164"],
            interview_id=row["interview_id"],
            status=row["status"],
            turn_count=row["turn_count"],
            max_turns=row["max_turns"],
            created_at=row["created_at"],
            last_inbound_at=row["last_inbound_at"],
            last_outbound_at=row["last_outbound_at"],
            window_expires_at=row["window_expires_at"],
            idle_expires_at=row["idle_expires_at"],
            respondent_tz=row["respondent_tz"],
            target_topics=topics,
        )

    async def get_active_by_phone(self, phone_e164: str) -> WaSession | None:
        sql = f"SELECT {_SELECT_COLS} FROM wa_sessions WHERE phone_e164 = ? AND status IN ('invited','active','awaiting_respondent')"
        async with self._conn.execute(sql, (phone_e164,)) as cur:
            row = await cur.fetchone()
        return self._row(row) if row else None

    async def get_by_interview_id(self, interview_id: str) -> WaSession | None:
        sql = f"SELECT {_SELECT_COLS} FROM wa_sessions WHERE interview_id = ?"
        async with self._conn.execute(sql, (interview_id,)) as cur:
            row = await cur.fetchone()
        return self._row(row) if row else None

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    async def create(
        self,
        phone_e164: str,
        interview_id: str,
        max_turns: int = 10,
        respondent_tz: str = "UTC",
        idle_expiry_hours: int = 48,
        target_topics: list[str] | None = None,
    ) -> WaSession:
        """Insert an invited session. Raises IntegrityError if phone already active."""
        import json as _json
        topics_json = _json.dumps(target_topics or [])
        await self._conn.execute(
            """INSERT INTO wa_sessions
               (phone_e164, interview_id, status, turn_count, max_turns,
                window_expires_at, idle_expires_at, respondent_tz, created_at, target_topics)
               VALUES (?, ?, 'invited', 0, ?, ?, ?, ?, ?, ?)""",
            (
                phone_e164, interview_id, max_turns,
                _in_hours(24), _in_hours(idle_expiry_hours),
                respondent_tz, _now(), topics_json,
            ),
        )
        await self._conn.commit()
        return (await self.get_by_interview_id(interview_id))  # type: ignore[return-value]

    async def transition(self, interview_id: str, new_status: str) -> WaSession:
        """Advance status via the allowed-transitions map. Raises ValueError on illegal move."""
        session = await self.get_by_interview_id(interview_id)
        if session is None:
            raise ValueError(f"Session not found: {interview_id!r}")
        allowed = _ALLOWED.get(session.status, frozenset())
        if new_status not in allowed:
            raise ValueError(
                f"Illegal transition {session.status!r} → {new_status!r} "
                f"for interview {interview_id!r}"
            )
        await self._conn.execute(
            "UPDATE wa_sessions SET status = ? WHERE interview_id = ?",
            (new_status, interview_id),
        )
        await self._conn.commit()
        return (await self.get_by_interview_id(interview_id))  # type: ignore[return-value]

    async def touch_inbound(self, interview_id: str, at: str | None = None) -> None:
        """Record inbound timestamp and renew the 24h Twilio messaging window."""
        ts = at or _now()
        await self._conn.execute(
            "UPDATE wa_sessions SET last_inbound_at = ?, window_expires_at = ? WHERE interview_id = ?",
            (ts, _in_hours(24), interview_id),
        )
        await self._conn.commit()

    async def touch_outbound(self, interview_id: str, at: str | None = None) -> None:
        ts = at or _now()
        await self._conn.execute(
            "UPDATE wa_sessions SET last_outbound_at = ? WHERE interview_id = ?",
            (ts, interview_id),
        )
        await self._conn.commit()

    async def increment_turn(self, interview_id: str) -> int:
        """Atomically increment turn_count and return the new value."""
        await self._conn.execute(
            "UPDATE wa_sessions SET turn_count = turn_count + 1 WHERE interview_id = ?",
            (interview_id,),
        )
        await self._conn.commit()
        session = await self.get_by_interview_id(interview_id)
        return session.turn_count if session else 0

    async def list_sessions(
        self,
        status_filter: list[str] | None = None,
        limit: int = 200,
    ) -> list[WaSession]:
        """List sessions most-recent-first. Optionally filter by status list."""
        if status_filter:
            placeholders = ",".join("?" * len(status_filter))
            sql = (
                f"SELECT {_SELECT_COLS} FROM wa_sessions "
                f"WHERE status IN ({placeholders}) "
                f"ORDER BY created_at DESC LIMIT ?"
            )
            async with self._conn.execute(sql, (*status_filter, limit)) as cur:
                rows = await cur.fetchall()
        else:
            sql = (
                f"SELECT {_SELECT_COLS} FROM wa_sessions "
                f"ORDER BY created_at DESC LIMIT ?"
            )
            async with self._conn.execute(sql, (limit,)) as cur:
                rows = await cur.fetchall()
        return [self._row(row) for row in rows]

    async def expire_idle(self) -> list[str]:
        """Transition sessions past idle_expires_at to 'expired'. Returns list of interview_ids."""
        now = _now()
        sql = (
            "SELECT interview_id FROM wa_sessions "
            "WHERE status IN ('invited','active','awaiting_respondent') "
            "AND idle_expires_at IS NOT NULL AND idle_expires_at < ?"
        )
        async with self._conn.execute(sql, (now,)) as cur:
            rows = await cur.fetchall()
        expired_ids = [row["interview_id"] for row in rows]
        for iid in expired_ids:
            try:
                await self.transition(iid, "expired")
            except ValueError:
                pass  # already terminal
        return expired_ids
