"""
Twilio WhatsApp webhook endpoints (Phase 40b).

POST /api/webhooks/twilio/whatsapp  — inbound message (form-encoded)
POST /api/webhooks/twilio/status    — delivery status callback

Security model:
  - X-Twilio-Signature validated against PUBLIC_BASE_URL + path + sorted form params.
  - Bypass available ONLY via TWILIO_SIGNATURE_VALIDATION=off (local dev / unit tests).
  - Idempotency: wa_inbound_dedup rejects duplicate MessageSids (Twilio retries on non-2xx).
  - Abuse guard: phones with no session history are silently dropped (200, no reply).
  - Fast ack: signature + dedup checks happen inline (<1ms each); processing is a
    background task. Twilio webhooks must receive 2xx within 15 seconds.

Echo mode (WHATSAPP_MODE=echo): background task replies "echo: {body}" — used for
40b live acceptance testing before interview logic is wired (Phase 40c).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, AsyncIterator

from fastapi import APIRouter, BackgroundTasks, Depends, Form, Request, Response

from src.channels.whatsapp.config import WhatsAppConfig, load_config
from src.channels.whatsapp.db import WADatabase
from src.persistence.wa_sessions import WASessionRepository

logger = logging.getLogger(__name__)

router = APIRouter(tags=["whatsapp"])

_EMPTY_TWIML = "<?xml version='1.0' encoding='UTF-8'?><Response/>"

# ---------------------------------------------------------------------------
# Dependencies — overrideable in tests via app.dependency_overrides
# ---------------------------------------------------------------------------

async def get_config() -> WhatsAppConfig:
    return load_config()


async def get_wa_db() -> AsyncIterator[WADatabase]:
    async with await WADatabase.open() as db:
        yield db


async def get_wa_sessions() -> AsyncIterator[WASessionRepository]:
    async with await WASessionRepository.open() as repo:
        yield repo


def _get_db_path(db: WADatabase) -> str | None:
    """Return the DB path used by a WADatabase instance, or None for default."""
    return getattr(db, "_path", None)


# ---------------------------------------------------------------------------
# Signature validation
# ---------------------------------------------------------------------------

def _validate_signature(
    cfg: WhatsAppConfig,
    request: Request,
    form_params: dict[str, str],
) -> bool:
    """Return True if signature valid (or validation disabled)."""
    if not cfg.signature_validation:
        return True

    sig = request.headers.get("X-Twilio-Signature", "")
    if not sig:
        return False

    from twilio.request_validator import RequestValidator
    validator = RequestValidator(cfg.auth_token)
    # URL must match exactly what Twilio calls (PUBLIC_BASE_URL + path)
    url = cfg.public_base_url + str(request.url.path)
    return validator.validate(url, form_params, sig)


# ---------------------------------------------------------------------------
# Inbound webhook
# ---------------------------------------------------------------------------

@router.post("/api/webhooks/twilio/whatsapp")
async def handle_inbound(
    request: Request,
    background_tasks: BackgroundTasks,
    cfg: Annotated[WhatsAppConfig, Depends(get_config)],
    db: Annotated[WADatabase, Depends(get_wa_db)],
    sessions: Annotated[WASessionRepository, Depends(get_wa_sessions)],
    # Core Twilio form fields
    MessageSid: Annotated[str, Form()] = "",
    From: Annotated[str, Form(alias="From")] = "",
    To: Annotated[str, Form(alias="To")] = "",
    Body: Annotated[str, Form(alias="Body")] = "",
    NumMedia: Annotated[str, Form()] = "0",
    ProfileName: Annotated[str, Form()] = "",
):
    # ---- 1. Signature validation ----------------------------------------
    form_data = dict(await request.form())
    form_params = {k: str(v) for k, v in form_data.items()}

    if not _validate_signature(cfg, request, form_params):
        logger.warning("WhatsApp webhook: invalid signature from %s sid=%s", From, MessageSid)
        return Response(status_code=403, content="Forbidden")

    # ---- 2. Idempotency -------------------------------------------------
    is_new = await db.claim_inbound(MessageSid)
    if not is_new:
        logger.info("WhatsApp webhook: duplicate sid=%s — acking without processing", MessageSid)
        return Response(content=_EMPTY_TWIML, media_type="text/xml")

    # ---- 3. Abuse guard — phones with no session history are silently dropped
    phone = From.replace("whatsapp:", "")
    session = await sessions.get_active_by_phone(phone)
    if session is None:
        logger.info("WhatsApp webhook: no active session for %s — dropping", phone)
        return Response(content=_EMPTY_TWIML, media_type="text/xml")

    # ---- 4. Dispatch to background task (fast ack) ----------------------
    # MediaUrl0 is in form_params (already parsed for signature validation).
    # Twilio sends MediaUrl0 / MediaContentType0 for voice notes and images.
    media_url = form_params.get("MediaUrl0") or None
    media_content_type = form_params.get("MediaContentType0") or None

    background_tasks.add_task(
        _process_inbound,
        cfg=cfg,
        phone=phone,
        body=Body,
        num_media=int(NumMedia),
        media_url=media_url,
        media_content_type=media_content_type,
        message_sid=MessageSid,
        interview_id=session.interview_id,
        db_path=_get_db_path(db),  # pass test-aware DB path
    )

    logger.info(
        "WhatsApp inbound: phone=%s sid=%s body_len=%d media=%s content_type=%s mode=%s",
        phone, MessageSid, len(Body), NumMedia, media_content_type, cfg.mode,
    )
    return Response(content=_EMPTY_TWIML, media_type="text/xml")


# ---------------------------------------------------------------------------
# Status callback
# ---------------------------------------------------------------------------

@router.post("/api/webhooks/twilio/status")
async def handle_status_callback(
    request: Request,
    db: Annotated[WADatabase, Depends(get_wa_db)],
    MessageSid: Annotated[str, Form()] = "",
    MessageStatus: Annotated[str, Form()] = "",
    To: Annotated[str, Form(alias="To")] = "",
):
    if MessageSid and MessageStatus:
        await db.update_delivery_status(MessageSid, MessageStatus)
        logger.debug("WhatsApp status: sid=%s status=%s to=%s", MessageSid, MessageStatus, To)
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Background processing
# ---------------------------------------------------------------------------

async def _process_inbound(
    *,
    cfg: WhatsAppConfig,
    phone: str,
    body: str,
    num_media: int,
    media_url: str | None,
    media_content_type: str | None,
    message_sid: str,
    interview_id: str,
    db_path: str | None,
) -> None:
    """Process one inbound turn. Runs after the HTTP response is sent."""
    try:
        if cfg.mode == "echo":
            await _handle_echo(cfg, phone, body, interview_id, db_path)
        elif cfg.mode == "interview":
            await _handle_interview_turn(
                cfg, phone, body, num_media, media_url, media_content_type, interview_id, db_path
            )
    except Exception:
        logger.exception(
            "WhatsApp processing error: phone=%s sid=%s", phone, message_sid
        )


async def _handle_echo(
    cfg: WhatsAppConfig,
    phone: str,
    body: str,
    interview_id: str,
    db_path: str | None,
) -> None:
    """Echo mode: reflect the inbound body back for sandbox acceptance testing."""
    async with await WADatabase.open(db_path) as db:
        from src.channels.whatsapp.sender import WhatsAppSender
        sender = WhatsAppSender(cfg, db)
        reply = f"echo: {body}" if body.strip() else "echo: (empty message)"
        await sender.send_freeform(phone, reply, interview_id)
        logger.info("WhatsApp echo sent to %s", phone)


async def _handle_interview_turn(
    cfg: WhatsAppConfig,
    phone: str,
    body: str,
    num_media: int,
    media_url: str | None,
    media_content_type: str | None,
    interview_id: str,
    db_path: str | None,
) -> None:
    """Interview mode: advance the graph one turn via the turn engine."""
    from src.channels.whatsapp.turn_engine import TurnEngine
    from src.persistence.interviews import InterviewRepository

    # Check if this is a START reply to an invited session
    async with await WASessionRepository.open(db_path) as _sessions_check:
        session = await _sessions_check.get_active_by_phone(phone)
        is_start = (
            session is not None
            and session.status == "invited"
            and body.strip().upper() in ("START", "INICIAR", "BEGIN")
        )

    if is_start:
        async with await WADatabase.open(db_path) as db:
            async with await WASessionRepository.open(db_path) as sessions:
                async with await InterviewRepository.open(db_path) as interviews:
                    engine = TurnEngine(cfg, db, sessions, interviews=interviews)
                    await engine.handle_start(phone, interview_id)
        return

    # Normal turn — debounce then advance.
    # _do_advance opens its own connections so the debounced asyncio task
    # does not use connections that were already closed by the time it fires.
    from src.channels.whatsapp.debounce import get_debouncer

    async def _do_advance(body: str, **_kw: object) -> None:
        async with await WADatabase.open(db_path) as db:
            async with await WASessionRepository.open(db_path) as sessions:
                async with await InterviewRepository.open(db_path) as interviews:
                    engine = TurnEngine(cfg, db, sessions, interviews=interviews)
                    await engine.handle_inbound(
                        phone=phone,
                        body=body,
                        interview_id=interview_id,
                        num_media=num_media,
                        voice_note_url=media_url,
                        media_content_type=media_content_type,
                    )

    debouncer = get_debouncer(float(cfg.debounce_seconds))
    await debouncer.submit(phone=phone, body=body, handler=_do_advance)
