"""
Migration script for Phase 41a — creates interviews + interview_turns tables,
backfills existing WhatsApp sessions, and discovers voice reports on disk.

Safe to re-run: uses INSERT OR IGNORE / ON CONFLICT DO UPDATE.

Usage:
    python scripts/migrate_41a.py [--db PATH]
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Checkpoint deserializer — LangGraph uses msgpack via JsonPlusSerializer
# ---------------------------------------------------------------------------

def _deserialize_checkpoint(blob: bytes | str, type_tag: str | None) -> dict | None:
    """Deserialize a LangGraph checkpoint blob to a plain dict."""
    if not blob:
        return None
    try:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        s = JsonPlusSerializer()
        return s.loads_typed((type_tag or "json", blob))
    except Exception:
        pass
    # fallback: raw json
    try:
        raw = blob.decode() if isinstance(blob, bytes) else blob
        return json.loads(raw)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mask_phone(phone: str) -> str:
    if len(phone) <= 6:
        return phone
    return phone[:3] + "···" + phone[-3:]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_voice_report(path: str) -> dict | None:
    """Extract metadata from a voice interview .md report file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        # Extract interview_id from "**Interview ID:** ..." line
        iid_match = re.search(r'\*\*Interview ID:\*\*\s*(\S+)', text)
        interview_id = iid_match.group(1) if iid_match else None

        # Derive a synthetic ID from filename timestamp if missing
        if not interview_id:
            ts_match = re.search(r'interview_report_(\d{8}_\d{6})', path)
            interview_id = f"voice_{ts_match.group(1)}" if ts_match else f"voice_{hash(path) & 0xffffff:06x}"

        # Topics
        topics_match = re.search(r'\*\*Topics:\*\*\s*(.+)', text)
        topics = [t.strip() for t in topics_match.group(1).split(',')] if topics_match else []

        # Turn count — count Respondent: lines
        turn_count = len(re.findall(r'^\*\*Respondent\*\*:', text, re.MULTILINE))
        if not turn_count:
            turn_count = len(re.findall(r'^Interviewee:', text, re.MULTILINE))

        # Created at — from filename timestamp
        ts_match = re.search(r'(\d{8}_\d{6})', path)
        if ts_match:
            ts_raw = ts_match.group(1)
            created_at = datetime.strptime(ts_raw, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).isoformat()
        else:
            created_at = _now()

        return {
            "interview_id": interview_id,
            "target_topics": topics,
            "turn_count": turn_count,
            "report_path": os.path.abspath(path),
            "created_at": created_at,
        }
    except Exception as e:
        logger.debug("Could not parse report %s: %s", path, e)
        return None


# ---------------------------------------------------------------------------
# Main migration
# ---------------------------------------------------------------------------

async def run(db_path: str) -> dict:
    """Run the full migration. Returns a summary dict."""
    import aiosqlite
    from src.persistence.interviews import InterviewRepository

    summary = {"sessions_backfilled": 0, "turns_backfilled": 0, "voice_reports": 0, "voice_turns": 0}
    print(f"[migrate_41a] DB: {db_path}")

    async with await InterviewRepository.open(db_path) as repo:
        print("[migrate_41a] Tables created / verified.")

        # ------------------------------------------------------------------
        # 1. Backfill WhatsApp sessions from wa_sessions
        # ------------------------------------------------------------------
        try:
            async with aiosqlite.connect(db_path) as raw:
                raw.row_factory = aiosqlite.Row
                async with raw.execute("SELECT * FROM wa_sessions") as cur:
                    sessions = await cur.fetchall()
        except Exception:
            sessions = []
            print("[migrate_41a] wa_sessions table not found — skipping WA backfill.")

        print(f"[migrate_41a] Found {len(sessions)} WhatsApp sessions.")

        status_map = {
            "invited": "running",
            "active": "running",
            "awaiting_respondent": "running",
            "completed": "completed",
            "expired": "stopped",
            "opted_out": "stopped",
        }

        for sess in sessions:
            iid = sess["interview_id"]
            status = status_map.get(sess["status"], "stopped")

            # Recover topics from the latest checkpoint for this session
            topics = await _recover_topics_from_checkpoint(db_path, iid)

            await repo.upsert_interview(
                interview_id=iid,
                channel="whatsapp",
                target_topics=topics,
                status=status,
                respondent_ref=_mask_phone(sess["phone_e164"]),
            )
            if status in ("completed", "stopped"):
                await repo.complete_interview(
                    interview_id=iid,
                    turn_count=sess["turn_count"],
                    status=status,
                )
            summary["sessions_backfilled"] += 1

        print(f"[migrate_41a] Backfilled {summary['sessions_backfilled']} WA sessions.")

        # ------------------------------------------------------------------
        # 2. Backfill interview_turns from checkpoints
        # ------------------------------------------------------------------
        turns = await _backfill_turns_from_checkpoints(db_path, repo)
        summary["turns_backfilled"] = turns
        print(f"[migrate_41a] Backfilled {turns} turns from checkpoints.")

        # ------------------------------------------------------------------
        # 3. Discover voice interview reports on disk + extract turns
        # ------------------------------------------------------------------
        voice_count = await _discover_voice_reports(repo)
        summary["voice_reports"] = voice_count
        print(f"[migrate_41a] Registered {voice_count} voice report files.")

        # ------------------------------------------------------------------
        # 4. Phase 42: create analysis schema tables
        # ------------------------------------------------------------------
        await _ensure_analysis_schema(repo)
        print("[migrate_41a] Phase 42 analysis schema verified.")

    print(f"[migrate_41a] Done: {summary}")
    return summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _recover_topics_from_checkpoint(db_path: str, interview_id: str) -> list[str]:
    """Read target_topics from the latest checkpoint for a WA session."""
    import aiosqlite
    thread_id = f"wa_{interview_id}"
    try:
        async with aiosqlite.connect(db_path) as raw:
            async with raw.execute(
                "SELECT type, checkpoint FROM checkpoints WHERE thread_id=? ORDER BY checkpoint_id DESC LIMIT 1",
                (thread_id,)
            ) as cur:
                row = await cur.fetchone()
        if not row:
            return []
        data = _deserialize_checkpoint(row[1], row[0])
        if not data:
            return []
        cv = data.get("channel_values", {})
        return cv.get("target_topics", [])
    except Exception:
        return []


async def _backfill_turns_from_checkpoints(
    db_path: str,
    repo: "InterviewRepository",
) -> int:
    """Extract conversation history from LangGraph checkpoints into interview_turns."""
    import aiosqlite
    turns_written = 0

    try:
        async with aiosqlite.connect(db_path) as raw:
            raw.row_factory = aiosqlite.Row
            # Only process wa_ sessions that exist in interviews table
            async with raw.execute(
                "SELECT DISTINCT thread_id, type, checkpoint FROM checkpoints "
                "WHERE thread_id LIKE 'wa_wa_%' "
                "ORDER BY checkpoint_id DESC"
            ) as cur:
                rows = await cur.fetchall()
    except Exception as e:
        print(f"[migrate_41a] Could not read checkpoints: {e}")
        return 0

    # Keep only the latest checkpoint per thread
    seen: set[str] = set()
    latest_rows = []
    for row in rows:
        if row["thread_id"] not in seen:
            seen.add(row["thread_id"])
            latest_rows.append(row)

    for row in latest_rows:
        thread_id: str = row["thread_id"]
        # thread_id = "wa_wa_{interview_id}" → interview_id = "wa_{hex}"
        interview_id = thread_id[3:]  # strip leading "wa_"

        try:
            data = _deserialize_checkpoint(row["checkpoint"], row["type"])
            if not data:
                continue

            cv = data.get("channel_values", {})
            history = cv.get("conversation_history", [])
            if not history:
                continue

            # Use current_topic from the final checkpoint as the topic label for
            # all turns (best-effort — we can't know per-turn topic from the final
            # checkpoint alone, but this is better than NULL for analysis filtering).
            topic_label = cv.get("current_topic") or None

            turn_number = 0
            for msg in history:
                if isinstance(msg, dict):
                    msg_type = (msg.get("type") or "").lower()
                    content = msg.get("content", "")
                else:
                    msg_type = type(msg).__name__.lower()
                    content = getattr(msg, "content", str(msg))

                if "human" in msg_type:
                    role = "respondent"
                elif "ai" in msg_type:
                    role = "interviewer"
                else:
                    continue

                turn_number += 1
                await repo.record_turn(
                    interview_id=interview_id,
                    turn_number=turn_number,
                    role=role,
                    content=str(content)[:4000],
                    topic=topic_label,
                    modality="text",
                )
                # Also update topic on existing rows that were inserted as NULL
                if topic_label:
                    await repo._conn.execute(
                        "UPDATE interview_turns SET topic = ? "
                        "WHERE interview_id = ? AND turn_number = ? AND role = ? AND topic IS NULL",
                        (topic_label, interview_id, turn_number, role),
                    )
                    await repo._conn.commit()
                turns_written += 1

        except Exception as e:
            print(f"[migrate_41a] Skipping {thread_id}: {e}")
            continue

    return turns_written


async def _discover_voice_reports(repo: "InterviewRepository") -> int:
    """Find interview_report_*.md files on disk, register them, and extract turns."""
    count = 0
    patterns = [
        "./data/reports/*.md",
        "./data/reports/interview_report_*.md",
        "./data/interview_report_*.md",
        # Legacy: root-level reports (before the reports folder was added)
        "./interview_report_*.md",
    ]
    found: set[str] = set()
    for pattern in patterns:
        for path in glob.glob(pattern):
            found.add(os.path.abspath(path))

    for path in sorted(found):
        meta = _parse_voice_report(path)
        if not meta:
            continue
        existing = await repo.get_interview(meta["interview_id"])
        if not existing:
            await repo._conn.execute(
                """INSERT OR IGNORE INTO interviews
                   (interview_id, channel, status, target_topics, turn_count,
                    created_at, completed_at, report_path)
                   VALUES (?, 'voice', 'completed', ?, ?, ?, ?, ?)""",
                (
                    meta["interview_id"],
                    json.dumps(meta["target_topics"]),
                    meta["turn_count"],
                    meta["created_at"],
                    meta["created_at"],
                    meta["report_path"],
                ),
            )
            await repo._conn.commit()
            count += 1

        # Always attempt turn extraction (idempotent — INSERT OR IGNORE)
        await _extract_voice_report_turns(repo, path, meta)

    return count


async def _extract_voice_report_turns(
    repo: "InterviewRepository",
    path: str,
    meta: dict,
) -> int:
    """Parse the transcript section of a voice .md report and write interview_turns rows."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except Exception as e:
        logger.debug("Could not read %s: %s", path, e)
        return 0

    interview_id = meta["interview_id"]
    created_at = meta.get("created_at", _now())
    turns_written = 0
    turn_number = 0

    # Three format variants produced by different versions of _write_report():
    #
    # Format A (plain prefix): "Interviewer: text" / "Interviewee: text"
    # Format B (bold inline):  "**Interviewer**: text" / "**Respondent**: text"
    # Format C (bold newline): "**Interviewer**:\n  text..." (multi-line)
    #
    # Try the most specific regex first (covers A and B as single-line patterns).

    # Combined single-line pattern: optional ** wrapping, optional Interviewee alias
    pattern_inline = re.compile(
        r'^\*{0,2}(Interviewer|Interviewee|Respondent)\*{0,2}:\s*(.+)$',
        re.MULTILINE,
    )
    matches_inline = pattern_inline.findall(text)

    if matches_inline:
        for prefix, content in matches_inline:
            role = "respondent" if prefix in ("Interviewee", "Respondent") else "interviewer"
            content = content.strip()
            if not content:
                continue
            turn_number += 1
            await repo.record_turn(
                interview_id=interview_id,
                turn_number=turn_number,
                role=role,
                content=content,
                topic=None,
                modality="voice",
                created_at=created_at,
            )
            turns_written += 1
        return turns_written

    # Format C fallback — bold prefix followed by content on subsequent line(s)
    pattern_block = re.compile(
        r'\*\*(Interviewer|Respondent)\*\*:\s*\n(.+?)(?=\n\*\*(?:Interviewer|Respondent)\*\*:|\Z)',
        re.DOTALL,
    )
    for m in pattern_block.finditer(text):
        prefix, content = m.group(1), m.group(2).strip()
        role = "interviewer" if prefix == "Interviewer" else "respondent"
        if not content:
            continue
        turn_number += 1
        await repo.record_turn(
            interview_id=interview_id,
            turn_number=turn_number,
            role=role,
            content=content,
            topic=None,
            modality="voice",
            created_at=created_at,
        )
        turns_written += 1

    return turns_written


# ---------------------------------------------------------------------------
# Phase 42 schema additions
# ---------------------------------------------------------------------------

_ANALYSIS_SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id          TEXT NOT NULL PRIMARY KEY,
    created_at      TEXT NOT NULL,
    topic_focus     TEXT NOT NULL,
    interview_ids   TEXT NOT NULL,
    k               INTEGER NOT NULL,
    silhouette      REAL NOT NULL,
    fragment_count  INTEGER NOT NULL DEFAULT 0,
    llm_available   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS analysis_clusters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL REFERENCES analysis_runs(run_id),
    cluster_id  INTEGER NOT NULL,
    label       TEXT,
    summary     TEXT,
    centroid    BLOB NOT NULL,
    size        INTEGER NOT NULL,
    UNIQUE(run_id, cluster_id)
);

CREATE TABLE IF NOT EXISTS fragment_cluster_assignments (
    fragment_id INTEGER NOT NULL,
    run_id      TEXT NOT NULL,
    cluster_id  INTEGER NOT NULL,
    distance    REAL NOT NULL,
    is_fringe   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (fragment_id, run_id)
);

CREATE INDEX IF NOT EXISTS idx_assignments_run_cluster
    ON fragment_cluster_assignments(run_id, cluster_id);

CREATE INDEX IF NOT EXISTS idx_asgn_run_fringe
    ON fragment_cluster_assignments(run_id, is_fringe);
"""


async def _ensure_analysis_schema(repo: "InterviewRepository") -> None:
    await repo._conn.executescript(_ANALYSIS_SCHEMA)
    await repo._conn.commit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 41a migration")
    parser.add_argument("--db", default=None, help="Path to checkpoints.sqlite")
    args = parser.parse_args()
    db_path = args.db or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
    asyncio.run(run(db_path))


if __name__ == "__main__":
    main()
