"""
Unified interview registry and turn-level storage (Phase 41a / 42a).

Tables:
  interviews          — one row per interview, all channels
  interview_turns     — one row per interviewer/respondent exchange
  interview_fragments — sub-turn semantic units used for embedding + clustering
                        (Phase 42a: replaces interview_turns.embedding as the
                        canonical embedding source)

Design goals:
  - Single queryable source of truth across voice and WhatsApp channels
  - Turn-level content stored as plain TEXT (not inside checkpoint blobs)
  - Fragment-level embeddings: WhatsApp turns → 1 fragment; voice turns >25 words → N sentences
  - Content quality gate: empty / noise turns marked quality_pass=0 and never fragmented
  - Never blocks the hot path — callers use fire-and-forget or write-behind queue
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import aiosqlite

Channel = Literal["voice", "whatsapp"]
Role = Literal["interviewer", "respondent"]
Modality = Literal["voice", "text", "voice_note"]

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS interviews (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id        TEXT NOT NULL UNIQUE,
    channel             TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'running',
    target_topics       TEXT NOT NULL DEFAULT '[]',
    turn_count          INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    completed_at        TEXT,
    report_path         TEXT,
    respondent_ref      TEXT,
    time_allocated_mins REAL,
    time_elapsed_mins   REAL
);

CREATE TABLE IF NOT EXISTS interview_turns (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id TEXT NOT NULL,
    turn_number  INTEGER NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    topic        TEXT,
    modality     TEXT,
    created_at   TEXT NOT NULL,
    embedding    BLOB,
    quality_pass INTEGER NOT NULL DEFAULT 1,
    UNIQUE(interview_id, turn_number, role)
);

CREATE TABLE IF NOT EXISTS interview_fragments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id      INTEGER NOT NULL,
    interview_id TEXT NOT NULL,
    fragment_idx INTEGER NOT NULL,
    content      TEXT NOT NULL,
    embedding    BLOB,
    created_at   TEXT NOT NULL,
    UNIQUE(turn_id, fragment_idx)
);

CREATE INDEX IF NOT EXISTS idx_turns_interview
    ON interview_turns(interview_id);
CREATE INDEX IF NOT EXISTS idx_turns_topic
    ON interview_turns(topic);
CREATE INDEX IF NOT EXISTS idx_turns_no_embedding
    ON interview_turns(id)
    WHERE embedding IS NULL AND role = 'respondent';
CREATE INDEX IF NOT EXISTS idx_fragments_interview
    ON interview_fragments(interview_id);
CREATE INDEX IF NOT EXISTS idx_fragments_no_emb
    ON interview_fragments(id)
    WHERE embedding IS NULL;
"""

# -----------------------------------------------------------------------
# Content quality gate constants (Phase 42a)
# -----------------------------------------------------------------------

MIN_FRAGMENT_WORDS = 5
VOICE_SPLIT_THRESHOLD_WORDS = 25  # turns longer than this are sentence-split

# Patterns that indicate session artefacts, not substantive answers
_NOISE_PATTERNS = frozenset({
    "quit", "stop", "salir", "baja", "exit", "adios", "goodbye", "fin",
    "can you hear me", "can you hear me now", "hello", "hi", "hey",
})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def passes_quality_gate(content: str) -> bool:
    """Return True if content meets minimum quality for embedding/clustering."""
    stripped = content.strip()
    if not stripped:
        return False
    words = stripped.split()
    if len(words) < MIN_FRAGMENT_WORDS:
        return False
    if stripped.lower() in _NOISE_PATTERNS:
        return False
    return True


def split_into_fragments(content: str, modality: str | None) -> list[str]:
    """Split a turn into embeddable fragment strings.

    WhatsApp / short turns (≤ VOICE_SPLIT_THRESHOLD_WORDS): return as single fragment.
    Voice turns (> VOICE_SPLIT_THRESHOLD_WORDS): sentence-split, keep fragments ≥ MIN_FRAGMENT_WORDS.
    """
    import re
    words = content.split()
    if len(words) <= VOICE_SPLIT_THRESHOLD_WORDS or modality != "voice":
        return [content] if passes_quality_gate(content) else []
    sentences = re.split(r"(?<=[.!?])\s+", content.strip())
    result = []
    for s in sentences:
        s = s.strip()
        if passes_quality_gate(s):
            result.append(s)
    return result if result else ([content] if passes_quality_gate(content) else [])


@dataclass
class InterviewRecord:
    interview_id: str
    channel: str
    status: str
    target_topics: list[str]
    turn_count: int
    created_at: str
    completed_at: str | None
    report_path: str | None
    respondent_ref: str | None
    time_allocated_mins: float | None
    time_elapsed_mins: float | None


@dataclass
class TurnRecord:
    interview_id: str
    turn_number: int
    role: str
    content: str
    topic: str | None
    modality: str | None
    created_at: str
    embedding: bytes | None = None
    quality_pass: int = 1


@dataclass
class FragmentRecord:
    id: int
    turn_id: int
    interview_id: str
    fragment_idx: int
    content: str
    embedding: bytes | None
    created_at: str


class InterviewRepository:
    """Async repository for interviews and interview_turns tables."""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    async def open(cls, db_path: str | None = None) -> "InterviewRepository":
        path = db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        conn = await aiosqlite.connect(path)
        conn.row_factory = aiosqlite.Row
        await conn.executescript(_DDL)
        await conn.commit()
        # Idempotent schema migrations for columns added after initial schema creation.
        # SQLite has no IF NOT EXISTS for ALTER TABLE, so we catch the error silently.
        for migration in (
            "ALTER TABLE interview_turns ADD COLUMN quality_pass INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE interview_turns ADD COLUMN embedding BLOB",
            # Phase 45 — paralinguistic + dimensional emotion columns
            "ALTER TABLE interview_turns ADD COLUMN pitch_mean_hz REAL",
            "ALTER TABLE interview_turns ADD COLUMN pitch_std_hz REAL",
            "ALTER TABLE interview_turns ADD COLUMN speaking_rate_wpm REAL",
            "ALTER TABLE interview_turns ADD COLUMN energy_rms REAL",
            "ALTER TABLE interview_turns ADD COLUMN voice_quality_hnr REAL",
            "ALTER TABLE interview_turns ADD COLUMN duration_ms INTEGER",
            "ALTER TABLE interview_turns ADD COLUMN pause_before_ms INTEGER",
            "ALTER TABLE interview_turns ADD COLUMN response_latency_ms INTEGER",
            "ALTER TABLE interview_turns ADD COLUMN hesitation_count INTEGER",
            "ALTER TABLE interview_turns ADD COLUMN message_word_count INTEGER",
            "ALTER TABLE interview_turns ADD COLUMN acoustic_valence REAL",
            "ALTER TABLE interview_turns ADD COLUMN acoustic_arousal REAL",
            "ALTER TABLE interview_turns ADD COLUMN acoustic_dominance REAL",
            "ALTER TABLE interview_turns ADD COLUMN text_valence REAL",
            "ALTER TABLE interview_turns ADD COLUMN text_acoustic_divergence REAL",
            "ALTER TABLE interview_turns ADD COLUMN sme_review_flag INTEGER DEFAULT 0",
            "ALTER TABLE interview_turns ADD COLUMN sme_flag_reason TEXT",
        ):
            try:
                await conn.execute(migration)
                await conn.commit()
            except Exception:
                pass  # column already exists
        return cls(conn)

    async def close(self) -> None:
        await self._conn.close()

    async def __aenter__(self) -> "InterviewRepository":
        return self

    async def __aexit__(self, *_) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Interviews
    # ------------------------------------------------------------------

    async def upsert_interview(
        self,
        interview_id: str,
        channel: Channel,
        target_topics: list[str],
        status: str = "running",
        respondent_ref: str | None = None,
        time_allocated_mins: float | None = None,
    ) -> None:
        await self._conn.execute(
            """INSERT INTO interviews
               (interview_id, channel, status, target_topics, created_at,
                respondent_ref, time_allocated_mins)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(interview_id) DO UPDATE SET
                 status = excluded.status""",
            (
                interview_id, channel, status,
                json.dumps(target_topics), _now(),
                respondent_ref, time_allocated_mins,
            ),
        )
        await self._conn.commit()

    async def complete_interview(
        self,
        interview_id: str,
        report_path: str | None = None,
        time_elapsed_mins: float | None = None,
        turn_count: int | None = None,
        status: str = "completed",
    ) -> None:
        updates: list[str] = ["status = ?", "completed_at = ?"]
        params: list = [status, _now()]
        if report_path is not None:
            updates.append("report_path = ?")
            params.append(report_path)
        if time_elapsed_mins is not None:
            updates.append("time_elapsed_mins = ?")
            params.append(time_elapsed_mins)
        if turn_count is not None:
            updates.append("turn_count = ?")
            params.append(turn_count)
        params.append(interview_id)
        await self._conn.execute(
            f"UPDATE interviews SET {', '.join(updates)} WHERE interview_id = ?",
            params,
        )
        await self._conn.commit()

    async def get_interview(self, interview_id: str) -> InterviewRecord | None:
        async with self._conn.execute(
            "SELECT * FROM interviews WHERE interview_id = ?", (interview_id,)
        ) as cur:
            row = await cur.fetchone()
        return self._row_to_interview(row) if row else None

    async def list_interviews(
        self,
        channel: str | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[InterviewRecord]:
        conditions, params = [], []
        if channel:
            conditions.append("channel = ?")
            params.append(channel)
        if status:
            conditions.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)
        async with self._conn.execute(
            f"SELECT * FROM interviews {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_interview(r) for r in rows]

    def _row_to_interview(self, row: aiosqlite.Row) -> InterviewRecord:
        topics = row["target_topics"]
        try:
            topics = json.loads(topics) if isinstance(topics, str) else (topics or [])
        except Exception:
            topics = []
        return InterviewRecord(
            interview_id=row["interview_id"],
            channel=row["channel"],
            status=row["status"],
            target_topics=topics,
            turn_count=row["turn_count"],
            created_at=row["created_at"],
            completed_at=row["completed_at"],
            report_path=row["report_path"],
            respondent_ref=row["respondent_ref"],
            time_allocated_mins=row["time_allocated_mins"],
            time_elapsed_mins=row["time_elapsed_mins"],
        )

    # ------------------------------------------------------------------
    # Turns
    # ------------------------------------------------------------------

    async def record_turn(
        self,
        interview_id: str,
        turn_number: int,
        role: Role,
        content: str,
        topic: str | None = None,
        modality: Modality | None = None,
        created_at: str | None = None,
    ) -> int | None:
        """Insert a turn. Returns the row id (or None if already exists).

        Also evaluates the quality gate for respondent turns and creates
        interview_fragments rows accordingly.
        """
        qp = 1 if passes_quality_gate(content) else 0
        # For non-respondent roles quality gate doesn't apply
        if role != "respondent":
            qp = 1
        await self._conn.execute(
            """INSERT OR IGNORE INTO interview_turns
               (interview_id, turn_number, role, content, topic, modality, created_at, quality_pass)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                interview_id, turn_number, role, content,
                topic, modality, created_at or _now(), qp,
            ),
        )
        await self._conn.commit()

        # Fetch the row id (None if it was a duplicate — already existed)
        async with self._conn.execute(
            "SELECT id FROM interview_turns WHERE interview_id=? AND turn_number=? AND role=?",
            (interview_id, turn_number, role),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        turn_id = row[0]

        # Build fragments for quality-passing respondent turns
        if role == "respondent" and qp == 1:
            await self._build_fragments(turn_id, interview_id, content, modality, created_at)

        return turn_id

    async def get_turns(
        self,
        interview_id: str,
        role: Role | None = None,
    ) -> list[TurnRecord]:
        if role:
            sql = "SELECT * FROM interview_turns WHERE interview_id = ? AND role = ? ORDER BY turn_number"
            params = (interview_id, role)
        else:
            sql = "SELECT * FROM interview_turns WHERE interview_id = ? ORDER BY turn_number, role"
            params = (interview_id,)
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_turn(r) for r in rows]

    async def get_turns_for_analysis(
        self,
        interview_ids: list[str],
        topic: str | None = None,
        role: Role = "respondent",
    ) -> list[TurnRecord]:
        """Fetch turns across multiple interviews, optionally filtered by topic."""
        if not interview_ids:
            return []
        placeholders = ",".join("?" * len(interview_ids))
        conditions = [f"interview_id IN ({placeholders})", f"role = ?"]
        params: list = list(interview_ids) + [role]
        if topic:
            conditions.append("topic = ?")
            params.append(topic)
        sql = (
            f"SELECT * FROM interview_turns WHERE {' AND '.join(conditions)} "
            f"ORDER BY interview_id, turn_number"
        )
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_turn(r) for r in rows]

    async def get_turns_with_metadata(self, interview_id: str) -> list[dict]:
        """Return all turns for an interview including Phase 45 voice/emotion columns."""
        async with self._conn.execute(
            "SELECT * FROM interview_turns WHERE interview_id = ? ORDER BY turn_number, role",
            (interview_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_unembedded_turns(self, limit: int = 50) -> list[TurnRecord]:
        """Return respondent turns that have no embedding yet."""
        async with self._conn.execute(
            "SELECT * FROM interview_turns WHERE role = 'respondent' AND embedding IS NULL LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_turn(r) for r in rows]

    async def update_embedding(self, turn_id: int, embedding: bytes) -> None:
        await self._conn.execute(
            "UPDATE interview_turns SET embedding = ? WHERE id = ?",
            (embedding, turn_id),
        )
        await self._conn.commit()

    async def update_turn_voice_metadata(self, turn_id: int, meta: "VoiceMetadata") -> None:
        """Persist Phase 45 paralinguistic + emotion metadata for one turn."""
        await self._conn.execute(
            """UPDATE interview_turns SET
               pitch_mean_hz=?, pitch_std_hz=?, speaking_rate_wpm=?,
               energy_rms=?, voice_quality_hnr=?, duration_ms=?,
               pause_before_ms=?, response_latency_ms=?,
               hesitation_count=?, message_word_count=?,
               acoustic_valence=?, acoustic_arousal=?, acoustic_dominance=?,
               text_valence=?, text_acoustic_divergence=?,
               sme_review_flag=?, sme_flag_reason=?
               WHERE id=?""",
            (
                meta.pitch_mean_hz, meta.pitch_std_hz, meta.speaking_rate_wpm,
                meta.energy_rms, meta.voice_quality_hnr, meta.duration_ms,
                meta.pause_before_ms, meta.response_latency_ms,
                meta.hesitation_count, meta.message_word_count,
                meta.acoustic_valence, meta.acoustic_arousal, meta.acoustic_dominance,
                meta.text_valence, meta.text_acoustic_divergence,
                1 if meta.sme_review_flag else 0, meta.sme_flag_reason,
                turn_id,
            ),
        )
        await self._conn.commit()

    async def get_sme_flagged_turns(
        self,
        interview_ids: list[str] | None = None,
    ) -> list[dict]:
        """Return turns flagged for SME review, ordered by divergence descending."""
        if interview_ids:
            placeholders = ",".join("?" * len(interview_ids))
            sql = (
                f"SELECT id, interview_id, turn_number, role, content, topic, "
                f"acoustic_valence, acoustic_arousal, text_valence, "
                f"text_acoustic_divergence, sme_flag_reason, created_at "
                f"FROM interview_turns "
                f"WHERE sme_review_flag=1 AND interview_id IN ({placeholders}) "
                f"ORDER BY text_acoustic_divergence DESC"
            )
            params: tuple = tuple(interview_ids)
        else:
            sql = (
                "SELECT id, interview_id, turn_number, role, content, topic, "
                "acoustic_valence, acoustic_arousal, text_valence, "
                "text_acoustic_divergence, sme_flag_reason, created_at "
                "FROM interview_turns "
                "WHERE sme_review_flag=1 "
                "ORDER BY text_acoustic_divergence DESC"
            )
            params = ()
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    def _row_to_turn(self, row: aiosqlite.Row) -> TurnRecord:
        qp = row["quality_pass"] if "quality_pass" in row.keys() else 1
        return TurnRecord(
            interview_id=row["interview_id"],
            turn_number=row["turn_number"],
            role=row["role"],
            content=row["content"],
            topic=row["topic"],
            modality=row["modality"],
            created_at=row["created_at"],
            embedding=row["embedding"],
            quality_pass=qp,
        )

    # ------------------------------------------------------------------
    # Fragments (Phase 42a)
    # ------------------------------------------------------------------

    async def _build_fragments(
        self,
        turn_id: int,
        interview_id: str,
        content: str,
        modality: str | None,
        created_at: str | None,
    ) -> None:
        """Split a respondent turn into embeddable fragments and store them."""
        fragments = split_into_fragments(content, modality)
        ts = created_at or _now()
        for idx, frag in enumerate(fragments):
            await self._conn.execute(
                """INSERT OR IGNORE INTO interview_fragments
                   (turn_id, interview_id, fragment_idx, content, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (turn_id, interview_id, idx, frag, ts),
            )
        await self._conn.commit()

    async def record_fragment(
        self,
        turn_id: int,
        interview_id: str,
        fragment_idx: int,
        content: str,
        created_at: str | None = None,
    ) -> int | None:
        """Directly insert a fragment (used by migration backfill)."""
        await self._conn.execute(
            """INSERT OR IGNORE INTO interview_fragments
               (turn_id, interview_id, fragment_idx, content, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (turn_id, interview_id, fragment_idx, content, created_at or _now()),
        )
        await self._conn.commit()
        async with self._conn.execute(
            "SELECT id FROM interview_fragments WHERE turn_id=? AND fragment_idx=?",
            (turn_id, fragment_idx),
        ) as cur:
            row = await cur.fetchone()
        return row[0] if row else None

    async def get_fragments(
        self,
        interview_id: str,
        only_embedded: bool = False,
    ) -> list[FragmentRecord]:
        sql = "SELECT * FROM interview_fragments WHERE interview_id = ?"
        params: list = [interview_id]
        if only_embedded:
            sql += " AND embedding IS NOT NULL"
        sql += " ORDER BY turn_id, fragment_idx"
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fragment(r) for r in rows]

    async def get_fragments_for_analysis(
        self,
        interview_ids: list[str],
        topic: str | None = None,
    ) -> list[FragmentRecord]:
        """Fetch fragments across interviews, optionally filtered by parent turn topic.

        Quality gate is enforced at record_turn time: only passing turns have fragments.
        """
        if not interview_ids:
            return []
        placeholders = ",".join("?" * len(interview_ids))
        if topic:
            sql = f"""
                SELECT f.* FROM interview_fragments f
                JOIN interview_turns t ON t.id = f.turn_id
                WHERE f.interview_id IN ({placeholders})
                  AND t.topic = ?
                ORDER BY f.interview_id, f.turn_id, f.fragment_idx
            """
            params: list = list(interview_ids) + [topic]
        else:
            sql = f"""
                SELECT f.* FROM interview_fragments f
                WHERE f.interview_id IN ({placeholders})
                ORDER BY f.interview_id, f.turn_id, f.fragment_idx
            """
            params = list(interview_ids)
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fragment(r) for r in rows]

    async def get_unembedded_fragments(self, limit: int = 50) -> list[FragmentRecord]:
        """Return fragments that have no embedding yet."""
        async with self._conn.execute(
            "SELECT * FROM interview_fragments WHERE embedding IS NULL LIMIT ?",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
        return [self._row_to_fragment(r) for r in rows]

    async def update_fragment_embedding(self, fragment_id: int, embedding: bytes) -> None:
        await self._conn.execute(
            "UPDATE interview_fragments SET embedding = ? WHERE id = ?",
            (embedding, fragment_id),
        )
        await self._conn.commit()

    def _row_to_fragment(self, row: aiosqlite.Row) -> FragmentRecord:
        return FragmentRecord(
            id=row["id"],
            turn_id=row["turn_id"],
            interview_id=row["interview_id"],
            fragment_idx=row["fragment_idx"],
            content=row["content"],
            embedding=row["embedding"],
            created_at=row["created_at"],
        )

    async def backfill_quality_pass(self) -> int:
        """Backfill quality_pass on existing interview_turns rows."""
        async with self._conn.execute(
            "SELECT id, role, content FROM interview_turns"
        ) as cur:
            rows = await cur.fetchall()
        updated = 0
        for row in rows:
            if row["role"] != "respondent":
                continue
            qp = 1 if passes_quality_gate(row["content"]) else 0
            await self._conn.execute(
                "UPDATE interview_turns SET quality_pass = ? WHERE id = ?",
                (qp, row["id"]),
            )
            updated += 1
        await self._conn.commit()
        return updated

    # ------------------------------------------------------------------
    # Analysis runs (Phase 42b)
    # ------------------------------------------------------------------

    async def save_analysis_run(
        self,
        run_id: str,
        topic_focus: str,
        interview_ids: list[str],
        k: int,
        silhouette: float,
        fragment_count: int,
        llm_available: bool = True,
    ) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO analysis_runs
               (run_id, created_at, topic_focus, interview_ids, k, silhouette,
                fragment_count, llm_available)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id, _now(), topic_focus, json.dumps(interview_ids),
                k, silhouette, fragment_count, int(llm_available),
            ),
        )
        await self._conn.commit()

    async def save_analysis_cluster(
        self,
        run_id: str,
        cluster_id: int,
        label: str | None,
        summary: str | None,
        centroid: bytes,
        size: int,
    ) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO analysis_clusters
               (run_id, cluster_id, label, summary, centroid, size)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, cluster_id, label, summary, centroid, size),
        )
        await self._conn.commit()

    async def get_analysis_run(self, run_id: str) -> dict | None:
        async with self._conn.execute(
            "SELECT * FROM analysis_runs WHERE run_id = ?", (run_id,)
        ) as cur:
            row = await cur.fetchone()
        if not row:
            return None
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "topic_focus": row["topic_focus"],
            "interview_ids": json.loads(row["interview_ids"]),
            "k": row["k"],
            "silhouette": row["silhouette"],
            "fragment_count": row["fragment_count"],
            "llm_available": bool(row["llm_available"]),
        }

    async def get_analysis_clusters(self, run_id: str) -> list[dict]:
        async with self._conn.execute(
            "SELECT * FROM analysis_clusters WHERE run_id = ? ORDER BY cluster_id",
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "cluster_id": r["cluster_id"],
                "label": r["label"],
                "summary": r["summary"],
                "centroid": r["centroid"],
                "size": r["size"],
            }
            for r in rows
        ]

    async def save_fragment_assignments(
        self,
        run_id: str,
        assignments: list[dict],
    ) -> None:
        """Persist fragment→cluster assignment rows. Each dict: {fragment_id, cluster_id, distance, is_fringe}."""
        for a in assignments:
            await self._conn.execute(
                """INSERT OR REPLACE INTO fragment_cluster_assignments
                   (fragment_id, run_id, cluster_id, distance, is_fringe)
                   VALUES (?, ?, ?, ?, ?)""",
                (a["fragment_id"], run_id, a["cluster_id"], a["distance"], int(a.get("is_fringe", False))),
            )
        await self._conn.commit()

    async def get_assignments_for_run(self, run_id: str) -> list[dict]:
        async with self._conn.execute(
            "SELECT * FROM fragment_cluster_assignments WHERE run_id = ? ORDER BY cluster_id",
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "fragment_id": r["fragment_id"],
                "cluster_id": r["cluster_id"],
                "distance": r["distance"],
                "is_fringe": bool(r["is_fringe"]),
            }
            for r in rows
        ]

    async def get_fragments_with_interview_context(
        self,
        run_id: str,
        cluster_id: int | None = None,
    ) -> list[dict]:
        """Return fragments assigned to a run (optionally filtered by cluster) with interview created_at."""
        if cluster_id is not None:
            sql = """
                SELECT f.id, f.interview_id, f.content, f.embedding,
                       a.cluster_id, a.distance, a.is_fringe,
                       i.created_at as interview_created_at
                FROM fragment_cluster_assignments a
                JOIN interview_fragments f ON f.id = a.fragment_id
                JOIN interviews i ON i.interview_id = f.interview_id
                WHERE a.run_id = ? AND a.cluster_id = ?
                ORDER BY a.distance
            """
            params = (run_id, cluster_id)
        else:
            sql = """
                SELECT f.id, f.interview_id, f.content, f.embedding,
                       a.cluster_id, a.distance, a.is_fringe,
                       i.created_at as interview_created_at
                FROM fragment_cluster_assignments a
                JOIN interview_fragments f ON f.id = a.fragment_id
                JOIN interviews i ON i.interview_id = f.interview_id
                WHERE a.run_id = ?
                ORDER BY a.cluster_id, a.distance
            """
            params = (run_id,)
        async with self._conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def backfill_fragments_from_turns(self) -> int:
        """Build fragment rows for existing quality-passing respondent turns."""
        async with self._conn.execute(
            """SELECT t.id, t.interview_id, t.content, t.modality, t.created_at
               FROM interview_turns t
               WHERE t.role = 'respondent' AND t.quality_pass = 1
                 AND NOT EXISTS (
                     SELECT 1 FROM interview_fragments f WHERE f.turn_id = t.id
                 )"""
        ) as cur:
            rows = await cur.fetchall()
        count = 0
        for row in rows:
            await self._build_fragments(
                row["id"], row["interview_id"], row["content"],
                row["modality"], row["created_at"],
            )
            count += 1
        return count
