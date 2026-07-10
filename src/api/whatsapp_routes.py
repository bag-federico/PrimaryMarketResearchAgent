"""
WhatsApp dashboard REST API (Phase 40d-1).

Mounted at /api/whatsapp by server.py.

Routes:
  GET  /api/whatsapp/sessions             — list sessions (filter by ?status=)
  POST /api/whatsapp/kickoff              — create session + send invite
  POST /api/whatsapp/sessions/{id}/nudge  — re-engagement nudge
  GET  /api/whatsapp/sessions/{id}        — full session detail + transcript
  GET  /api/whatsapp/sessions/{id}/report — report markdown
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, field_validator

from src.channels.whatsapp.config import WhatsAppConfig, load_config
from src.channels.whatsapp.db import WADatabase
from src.channels.whatsapp.sender import QuietHoursError, WhatsAppSender, in_quiet_hours
from src.persistence.wa_sessions import WASessionRepository, WaSession

router = APIRouter(prefix="/api/whatsapp", tags=["whatsapp-dashboard"])


# ---------------------------------------------------------------------------
# Phone masking
# ---------------------------------------------------------------------------

def _mask_phone(phone: str) -> str:
    """Mask E.164 phone: keep +CC (first 3 chars) and last 3 digits."""
    if len(phone) <= 6:
        return phone
    return phone[:3] + "···" + phone[-3:]


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class WaSessionSummary(BaseModel):
    interview_id: str
    phone_masked: str
    status: str
    turn_count: int
    max_turns: int
    last_activity: str | None
    modality_last: str | None
    topic_coverage: dict[str, str]


class WaSessionDetail(WaSessionSummary):
    transcript: list[dict[str, Any]]
    report_available: bool


class KickoffRequest(BaseModel):
    phone: str
    topics: list[str]
    max_turns: int = 10
    respondent_tz: str = "UTC"
    force: bool = False  # expire existing active session and start fresh

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        if not re.match(r"^\+\d{7,15}$", v):
            raise ValueError("phone must be E.164 format: +<digits>, 7-15 digits after +")
        return v

    @field_validator("topics")
    @classmethod
    def validate_topics(cls, v: list[str]) -> list[str]:
        v = [t.strip() for t in v if t.strip()]
        if not v:
            raise ValueError("topics must not be empty")
        return v


class KickoffResponse(BaseModel):
    interview_id: str
    status: str


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

async def _sessions_dep():
    async with await WASessionRepository.open() as sessions:
        yield sessions


async def _db_dep():
    async with await WADatabase.open() as db:
        yield db


def _cfg_dep() -> WhatsAppConfig:
    return load_config()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _session_to_summary(session: WaSession) -> WaSessionSummary:
    last_activity = (
        session.last_inbound_at
        or session.last_outbound_at
        or session.created_at
    )
    return WaSessionSummary(
        interview_id=session.interview_id,
        phone_masked=_mask_phone(session.phone_e164),
        status=session.status,
        turn_count=session.turn_count,
        max_turns=session.max_turns,
        last_activity=last_activity,
        modality_last=None,
        topic_coverage={},
    )


def _report_path(interview_id: str) -> Path:
    db_dir = os.path.dirname(os.path.abspath(
        os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
    ))
    return Path(db_dir) / "reports" / f"{interview_id}.md"


async def _get_topic_coverage(interview_id: str) -> dict[str, str]:
    try:
        from src.persistence.checkpointer import get_async_checkpointer
        checkpointer = await get_async_checkpointer()
        cfg = {"configurable": {"thread_id": f"wa_{interview_id}"}}
        checkpoint = await checkpointer.aget(cfg)
        if checkpoint and checkpoint.get("channel_values"):
            raw = checkpoint["channel_values"].get("topic_coverage", {})
            return {k: str(v) for k, v in raw.items()}
    except Exception:
        pass
    return {}


async def _get_transcript(interview_id: str) -> list[dict[str, Any]]:
    """Return interview transcript from the LangGraph checkpoint, enriched with
    voice/emotion metadata from interview_turns where available.

    The checkpoint is the authoritative source for all messages (it always has the
    complete history). The DB enriches respondent turns with voice_meta fields.
    """
    now = time.time()
    result: list[dict[str, Any]] = []

    # --- Primary: LangGraph checkpoint (complete history) ---
    try:
        from src.persistence.checkpointer import get_async_checkpointer
        checkpointer = await get_async_checkpointer()
        cfg = {"configurable": {"thread_id": f"wa_{interview_id}"}}
        checkpoint = await checkpointer.aget(cfg)
        if checkpoint and checkpoint.get("channel_values"):
            messages = checkpoint["channel_values"].get("conversation_history", [])
            for msg in messages[-20:]:
                cls_name = type(msg).__name__
                msg_type = "human" if "Human" in cls_name else "ai"
                content = getattr(msg, "content", str(msg))
                result.append({"type": msg_type, "content": content, "timestamp": now})
    except Exception:
        pass

    # --- Enrich respondent turns with voice metadata from interview_turns ---
    if result:
        try:
            db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
            from src.persistence.interviews import InterviewRepository
            async with await InterviewRepository.open(db_path) as repo:
                rows = await repo.get_turns_with_metadata(interview_id)
            # Build content → voice_meta lookup
            meta_by_content: dict[str, dict[str, Any]] = {}
            for row in rows:
                if row.get("role") != "respondent":
                    continue
                content = row.get("content") or ""
                if not content:
                    continue
                new_vm = {
                    "acoustic_valence":         row.get("acoustic_valence"),
                    "acoustic_arousal":         row.get("acoustic_arousal"),
                    "text_valence":             row.get("text_valence"),
                    "text_acoustic_divergence": row.get("text_acoustic_divergence"),
                    "sme_review_flag":          bool(row.get("sme_review_flag", 0)),
                    "sme_flag_reason":          row.get("sme_flag_reason"),
                    "hesitation_count":         row.get("hesitation_count") or 0,
                    "message_word_count":       row.get("message_word_count") or 0,
                    "speaking_rate_wpm":        row.get("speaking_rate_wpm"),
                    "pause_before_ms":          row.get("pause_before_ms"),
                    "response_latency_ms":      row.get("response_latency_ms"),
                    "energy_rms":               row.get("energy_rms"),
                }
                # When the same content appears in multiple DB rows (e.g. a voice-note
                # transcript also inserted by the migration as a plain-text row),
                # prefer the richest row: acoustic data > text-only > null.
                existing = meta_by_content.get(content)
                if existing is None:
                    meta_by_content[content] = new_vm
                else:
                    existing_has_acoustic = existing.get("acoustic_valence") is not None
                    new_has_acoustic = row.get("acoustic_valence") is not None
                    new_has_any = (
                        row.get("text_valence") is not None
                        or new_has_acoustic
                        or (row.get("message_word_count") or 0) > 0
                    )
                    # Only overwrite if new row has acoustic data (richest) and
                    # existing does not, or if new has any data and existing has none.
                    if (new_has_acoustic and not existing_has_acoustic) or (
                        new_has_any and not existing_has_acoustic and existing.get("text_valence") is None
                    ):
                        meta_by_content[content] = new_vm
            # Attach to matching human turns
            for item in result:
                if item["type"] == "human" and item["content"] in meta_by_content:
                    item["voice_meta"] = meta_by_content[item["content"]]
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/sessions", response_model=list[WaSessionSummary])
async def list_sessions(
    status: Annotated[str | None, Query(description="Comma-separated statuses, e.g. active,invited")] = None,
    sessions: Annotated[WASessionRepository, Depends(_sessions_dep)] = None,
):
    status_filter = [s.strip() for s in status.split(",")] if status else None
    wa_sessions = await sessions.list_sessions(status_filter=status_filter)
    return [_session_to_summary(s) for s in wa_sessions]


@router.post("/kickoff", response_model=KickoffResponse, status_code=201)
async def kickoff_interview(
    body: KickoffRequest,
    sessions: Annotated[WASessionRepository, Depends(_sessions_dep)] = None,
    db: Annotated[WADatabase, Depends(_db_dep)] = None,
    cfg: Annotated[WhatsAppConfig, Depends(_cfg_dep)] = None,
):
    from src.channels.whatsapp.turn_engine import TurnEngine
    engine = TurnEngine(cfg, db, sessions)
    try:
        result = await engine.kickoff(
            phone=body.phone,
            topics=body.topics,
            max_turns=body.max_turns,
            respondent_tz=body.respondent_tz,
            force=body.force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return KickoffResponse(interview_id=result["interview_id"], status=result["status"])


@router.post("/sessions/{interview_id}/nudge")
async def nudge_session(
    interview_id: str,
    sessions: Annotated[WASessionRepository, Depends(_sessions_dep)] = None,
    db: Annotated[WADatabase, Depends(_db_dep)] = None,
    cfg: Annotated[WhatsAppConfig, Depends(_cfg_dep)] = None,
):
    session = await sessions.get_by_interview_id(interview_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if session.window_open:
        raise HTTPException(status_code=409, detail={"reason": "window_open"})

    if in_quiet_hours(cfg.quiet_hours, session.respondent_tz):
        raise HTTPException(status_code=409, detail={"reason": "quiet_hours"})

    sender = WhatsAppSender(cfg, db)
    try:
        await sender.send_template(
            phone=session.phone_e164,
            content_sid=cfg.nudge_content_sid,
            variables={"1": str(session.turn_count)},
            respondent_tz=session.respondent_tz,
            interview_id=interview_id,
        )
    except QuietHoursError:
        raise HTTPException(status_code=409, detail={"reason": "quiet_hours"})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Nudge send failed: {exc}")

    await sessions.touch_outbound(interview_id)
    return {"status": "nudge_sent"}


@router.get("/sessions/{interview_id}", response_model=WaSessionDetail)
async def get_session(
    interview_id: str,
    sessions: Annotated[WASessionRepository, Depends(_sessions_dep)] = None,
):
    session = await sessions.get_by_interview_id(interview_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    summary = _session_to_summary(session)
    topic_coverage = await _get_topic_coverage(interview_id)
    transcript = await _get_transcript(interview_id)
    report_available = _report_path(interview_id).exists()

    data = summary.model_dump()
    data["topic_coverage"] = topic_coverage
    return WaSessionDetail(**data, transcript=transcript, report_available=report_available)


@router.get("/sessions/{interview_id}/report")
async def get_report(interview_id: str):
    path = _report_path(interview_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not yet available")
    return PlainTextResponse(content=path.read_text(), media_type="text/markdown")
