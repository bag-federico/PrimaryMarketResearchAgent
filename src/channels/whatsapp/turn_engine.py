"""
WhatsApp turn engine (Phase 40c).

Each inbound message advances the shared LangGraph interview by exactly one turn.
Turn budgets replace elapsed-time urgency for WhatsApp respondents.

Key differences from voice channel:
  - No real-time audio pipeline; messages arrive asynchronously
  - Turn count (not elapsed time) drives urgency and termination
  - Message shaping: shorter, plain-text responses (no markdown, one ?)
  - Re-engagement recap after >4h gaps
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.channels.base import InterviewChannel
from src.channels.whatsapp.config import WhatsAppConfig
from src.channels.whatsapp.db import WADatabase
from src.channels.whatsapp.shaping import WhatsAppShaper
from src.channels.whatsapp.sender import WhatsAppSender, WindowClosedError
from src.persistence.wa_sessions import WaSession, WASessionRepository

logger = logging.getLogger(__name__)

# Opt-out keywords (ES + EN)
# Opt-out keywords handled by our turn engine.
# NOTE: STOP, STOPALL, UNSUBSCRIBE, CANCEL, END, QUIT are also intercepted by
# Twilio/carriers at the TCPA compliance layer — Twilio unsubscribes the number
# before our webhook fires. Our handler for these is therefore redundant in
# production, but harmless (we mark the session opted_out as expected).
# For sandbox testing: avoid typing STOP/CANCEL/END/QUIT — they will
# unsubscribe you from the sandbox sender and require rejoining via
# "join <sandbox-keyword>". Use "salir" or "baja" to test opt-out instead.
_OPT_OUT_KEYWORDS = frozenset({
    "stop", "stop interview", "leave", "exit", "out",
    "baja", "baje", "no quiero", "ya no", "dejar",
    "parar", "fin", "adios", "goodbye", "salir",
})

# Re-engagement gap threshold (hours)
_REENGAGEMENT_GAP_HOURS = 4

# Turn budget defaults
_DEFAULT_MAX_TURNS = 10


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mask_phone_ref(phone: str) -> str:
    if len(phone) <= 6:
        return phone
    return phone[:3] + "···" + phone[-3:]


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except (ValueError, TypeError):
        return None


class TurnEngine:
    """Advances the interview graph one turn per inbound WhatsApp message."""

    def __init__(
        self,
        config: WhatsAppConfig,
        db: WADatabase,
        sessions: WASessionRepository,
        interviews: Any = None,  # InterviewRepository | None — injected for Phase 41c
    ) -> None:
        self._config = config
        self._db = db
        self._sessions = sessions
        self._interviews = interviews  # may be None; turn writes are best-effort
        self._shaper = WhatsAppShaper()
        # interview_id -> compiled graph app (lazy, per-session)
        self._graph_apps: dict[str, Any] = {}
        # interview_id -> initial state (lazy, per-session)
        self._initial_states: dict[str, dict] = {}
        # interview_id -> thread_id (for LangGraph checkpointing)
        self._thread_ids: dict[str, str] = {}
        # Per-phone asyncio lock (prevents concurrent turns on same phone)
        self._phone_locks: dict[str, asyncio.Lock] = {}
        # interview_id -> research topics (set at kickoff, used for initial state)
        self._session_topics: dict[str, list[str]] = {}

    @property
    def config(self) -> WhatsAppConfig:
        return self._config

    def _get_lock(self, phone: str) -> asyncio.Lock:
        if phone not in self._phone_locks:
            self._phone_locks[phone] = asyncio.Lock()
        return self._phone_locks[phone]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def handle_inbound(
        self,
        phone: str,
        body: str,
        interview_id: str,
        num_media: int = 0,
        voice_note_url: str | None = None,
        media_content_type: str | None = None,
    ) -> str | None:
        """Process one inbound turn. Returns the AI utterance to send back.

        Handles:
          - Keyword opt-out (STOP/BAJA)
          - Voice note download + Whisper transcription
          - One graph step per turn
          - Turn budget enforcement
          - Re-engagement recap after long gaps
          - Modality + latency recording

        Returns the AI utterance text (to be sent via sender), or None if
        the interview is over / respondent opted out.
        """
        async with self._get_lock(phone):
            return await self._handle_inbound_locked(
                phone=phone,
                body=body,
                interview_id=interview_id,
                num_media=num_media,
                voice_note_url=voice_note_url,
                media_content_type=media_content_type,
            )

    async def _handle_inbound_locked(
        self,
        phone: str,
        body: str,
        interview_id: str,
        num_media: int = 0,
        voice_note_url: str | None = None,
        media_content_type: str | None = None,
    ) -> str | None:
        # 1. Check session
        session = await self._sessions.get_active_by_phone(phone)
        if session is None:
            logger.warning("No active session for phone=%s interview=%s", phone, interview_id)
            return None

        # 2. Keyword opt-out
        if self._is_opt_out(body):
            await self._handle_opt_out(session)
            return None

        # 3. Voice note transcription + Phase 45 paralinguistic analysis
        respondent_input = body
        modality = "voice_note" if (num_media > 0 and self._config.accept_voice_notes) else "text"
        _voice_meta = None   # populated below for both voice notes and text

        if modality == "voice_note" and voice_note_url:
            respondent_input, _voice_meta = await self._transcribe_and_analyse_voice_note(
                voice_note_url, media_content_type=media_content_type
            )
            if not respondent_input:
                sender = WhatsAppSender(self._config, self._db)
                try:
                    await sender.send_freeform(
                        phone,
                        "Sorry, I couldn't make out that voice note. Could you send your answer as a text message?",
                        interview_id,
                    )
                except Exception:
                    pass
                logger.warning("Voice note transcription failed for phone=%s — asked to resend as text", phone)
                return None
        else:
            # Text message — compute response latency + text sentiment (no audio)
            try:
                from src.analysis.voice_features import analyse_text_only
                latency_ms = None
                if session.last_outbound_at:
                    last_out = _parse_iso(session.last_outbound_at)
                    if last_out:
                        latency_ms = int(
                            (datetime.now(timezone.utc) - last_out).total_seconds() * 1000
                        )
                _voice_meta = analyse_text_only(body, response_latency_ms=latency_ms)
            except Exception as _vex:
                logger.debug("Text analysis failed (non-fatal): %s", _vex)

        # Build voice signal text for LLM prompt injection (WhatsApp path via graph state)
        _voice_signal = ""
        if _voice_meta is not None:
            try:
                from src.analysis.voice_features import build_voice_signal_text
                _voice_signal = build_voice_signal_text(_voice_meta)
            except Exception:
                pass

        # 4. Check turn budget
        if session.turn_count >= session.max_turns:
            logger.info("Turn budget reached: phone=%s turns=%d/%d", phone, session.turn_count, session.max_turns)
            return await self._send_budget_exhausted(phone, interview_id)

        # 5. Re-engagement recap check
        gap_seconds = self._gap_seconds(session)
        if gap_seconds > _REENGAGEMENT_GAP_HOURS * 3600:
            body = await self._inject_recap(body, session, interview_id)

        # 6. Advance graph one turn (inject voice_signal into state for interviewer_node)
        sender = WhatsAppSender(self._config, self._db)
        try:
            result = await self._advance_graph(
                interview_id=interview_id,
                respondent_input=respondent_input,
                modality=modality,
                session=session,
                voice_signal=_voice_signal,
            )
        except Exception:
            logger.exception("Graph advance failed for phone=%s", phone)
            return "We're having trouble connecting — please try again in a moment."

        # 7. Update session
        await self._sessions.increment_turn(interview_id)
        await self._sessions.touch_inbound(interview_id)

        # 8. Send response
        if result.get("next_step") == "end" or result.get("route") == "end":
            # Interview over — send closing then mark completed
            closing = result.get("utterance", "Thank you for your time. Our interview is complete.")
            try:
                await sender.send_freeform(phone, closing, interview_id)
            except WindowClosedError:
                pass
            await self._sessions.transition(interview_id, "completed")
            return None

        # 9. Shape and send the utterance
        utterance = result.get("utterance", "")
        if not utterance:
            return None

        shaped = self._shaper.shape(utterance)
        try:
            await sender.send_freeform(phone, shaped, interview_id)
        except WindowClosedError:
            await self._sessions.transition(interview_id, "awaiting_respondent")
            logger.info("Messaging window closed for phone=%s — status set to awaiting_respondent", phone)
            return None

        await self._sessions.touch_outbound(interview_id)

        # Persist structured turn rows (best-effort, non-blocking)
        # Use current_topic from the graph state — it reflects what was actually
        # being discussed this turn, not a guess derived from coverage order.
        topic = result.get("current_topic") or next(
            (k for k, v in result.get("topic_coverage", {}).items() if v != "unaddressed"),
            None,
        )
        await self._persist_turns(
            interview_id=interview_id,
            respondent_text=respondent_input,
            interviewer_text=shaped,
            modality=modality,
            topic=topic,
            voice_meta=_voice_meta,
        )

        return utterance

    async def kickoff(
        self,
        phone: str,
        topics: list[str],
        max_turns: int = _DEFAULT_MAX_TURNS,
        respondent_tz: str = "UTC",
        force: bool = False,
    ) -> dict[str, Any]:
        """Create a new WhatsApp interview session and send the invite.

        Args:
            force: If True and an active session already exists for this phone,
                   expire it before creating the new one. If False (default),
                   raises ValueError when an active session exists.

        Returns dict with session_id, interview_id, phone, status.
        """
        import sqlite3 as _sqlite3

        # Check for existing active session
        existing = await self._sessions.get_active_by_phone(phone)
        if existing:
            if not force:
                raise ValueError(
                    f"Phone {phone} already has an active session "
                    f"({existing.interview_id}, status={existing.status}, "
                    f"turns={existing.turn_count}/{existing.max_turns}). "
                    f"Pass force=True to expire it and start fresh."
                )
            logger.info(
                "force=True: expiring existing session %s for phone=%s",
                existing.interview_id, phone,
            )
            try:
                await self._sessions.transition(existing.interview_id, "expired")
            except ValueError:
                pass  # already terminal

        interview_id = f"wa_{uuid.uuid4().hex[:12]}"
        sender = WhatsAppSender(self._config, self._db)

        # Store topics for graph initial state (used by _build_graph_session on first call)
        self._session_topics[interview_id] = topics

        # Create session in invited state using the injected repo
        try:
            session = await self._sessions.create(
                phone, interview_id, max_turns=max_turns, respondent_tz=respondent_tz,
                target_topics=topics,
            )
        except _sqlite3.IntegrityError:
            raise ValueError(
                f"Phone {phone} already has an active session. "
                f"Pass force=True to replace it."
            )

        # Send invite — freeform if WHATSAPP_INVITE_TEXT is set (overrides template).
        # Template path kept for production (outside 24-hour window).
        topics_str = ", ".join(topics[:3])
        if self._config.invite_text:
            invite_body = self._config.invite_text.replace("{topics}", topics_str)
            try:
                await sender.send_freeform(phone, invite_body, interview_id)
            except Exception:
                logger.exception("Failed to send freeform invite for phone=%s", phone)
        else:
            try:
                await sender.send_template(
                    phone,
                    self._config.invite_content_sid,
                    {"1": topics_str},
                    respondent_tz=respondent_tz,
                    interview_id=interview_id,
                )
            except Exception:
                logger.exception("Failed to send invite template for phone=%s", phone)

        # Register in unified interview registry (best-effort)
        if self._interviews:
            try:
                await self._interviews.upsert_interview(
                    interview_id=interview_id,
                    channel="whatsapp",
                    target_topics=topics,
                    status="running",
                    respondent_ref=_mask_phone_ref(phone),
                )
            except Exception as e:
                logger.debug("Failed to register WA interview %s: %s", interview_id, e)

        return {
            "session_id": session.interview_id,
            "interview_id": interview_id,
            "phone": phone,
            "status": "invited",
        }

    async def handle_start(self, phone: str, interview_id: str) -> bool:
        """Handle respondent's 'START' reply to activate the session."""
        session = await self._sessions.get_active_by_phone(phone)
        if session is None:
            session = await self._sessions.get_by_interview_id(interview_id)
        if session is None:
            return False

        if session.status == "invited":
            await self._sessions.transition(interview_id, "active")
            # Kick off the first interviewer question
            result = await self._advance_graph(
                interview_id=interview_id,
                respondent_input="(session start)",
                modality="text",
                session=session,
            )
            utterance = result.get("utterance", "Hello! Thank you for joining our interview.")
            sender = WhatsAppSender(self._config, self._db)
            try:
                await sender.send_freeform(phone, utterance, interview_id)
            except WindowClosedError:
                await self._sessions.transition(interview_id, "awaiting_respondent")
            return True
        return False

    async def opt_out(self, phone: str) -> bool:
        session = await self._sessions.get_active_by_phone(phone)
        if session is None:
            return False
        await self._handle_opt_out(session)
        return True

    # ------------------------------------------------------------------
    # Graph integration
    # ------------------------------------------------------------------

    async def _advance_graph(
        self,
        interview_id: str,
        respondent_input: str,
        modality: str,
        session: WaSession,
        voice_signal: str = "",
    ) -> dict[str, Any]:
        """Advance the LangGraph interview by exactly one interviewer turn.

        The graph is compiled with interrupt_after=["interviewer"], so each call:
          - Fresh start (no checkpoint): runs interviewer_node to generate the
            opening question, then pauses. respondent_input is ignored here.
          - Resume (checkpoint exists): injects respondent_input as _async_input,
            runs listen_and_evaluate_node (evaluates the answer) then
            interviewer_node (generates next question), pauses again.

        This guarantees one question per WhatsApp message, with real LLM calls
        and SQLite checkpoint persistence across process restarts.
        """
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core._api")

        # Lazy graph build
        if interview_id not in self._graph_apps:
            app, initial_state = await self._build_graph_session(interview_id, session)
            self._graph_apps[interview_id] = app
            self._initial_states[interview_id] = initial_state

        app = self._graph_apps[interview_id]
        thread_id = f"wa_{interview_id}"
        config = {"configurable": {"thread_id": thread_id}}

        # Detect fresh vs resume via checkpoint presence.
        # Must use aget() — the sync get() raises InvalidStateError from async context.
        from src.persistence.checkpointer import get_async_checkpointer
        checkpointer = await get_async_checkpointer()
        previous = None
        try:
            previous = await checkpointer.aget(config)
        except Exception:
            pass

        is_fresh = not (previous and previous.get("channel_values"))

        try:
            if is_fresh:
                result = await app.ainvoke(dict(self._initial_states[interview_id]), config)
            else:
                # Phase 45: inject voice_signal alongside the respondent answer.
                # listen_and_evaluate_node consumes and clears it.
                resume_input: dict[str, Any] = {
                    "_async_input": respondent_input,
                    "conversation_history": [HumanMessage(content=respondent_input)],
                }
                if voice_signal:
                    resume_input["voice_signal"] = voice_signal
                result = await app.ainvoke(resume_input, config)
        except Exception as e:
            logger.error("Graph ainvoke failed: %s", e)
            raise

        return {
            "utterance": result.get("last_interviewer_utterance", ""),
            "route": result.get("next_step", "listen_and_evaluate"),
            "turn_count": result.get("turn_count", 0),
            "topic_coverage": result.get("topic_coverage", {}),
            "current_topic": result.get("current_topic", ""),
            "next_step": result.get("next_step", "listen_and_evaluate"),
            "urgency_level": result.get("urgency_level", "normal"),
        }

    async def _build_graph_session(
        self,
        interview_id: str,
        session: WaSession,
    ) -> tuple[Any, dict]:
        """Build a compiled LangGraph app and initial state for a WhatsApp interview."""
        import warnings
        from langgraph.graph import StateGraph

        warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core._api")

        from src.graph import _default_state
        from src.nodes import (
            force_topic_switch_node,
            interviewer_node,
            listen_and_evaluate_node,
            route_graph,
        )
        from src.reporter import generate_closing_node, generate_report_node
        from src.schema import InterviewState
        from src.persistence.checkpointer import get_async_checkpointer

        checkpointer = await get_async_checkpointer()

        # Build graph structure
        builder = StateGraph(InterviewState)
        builder.add_node("interviewer", interviewer_node)
        builder.add_node("listen_and_evaluate", listen_and_evaluate_node)
        builder.add_node("force_topic_switch", force_topic_switch_node)
        builder.add_node("generate_closing", generate_closing_node)
        builder.add_node("generate_report", generate_report_node)
        builder.set_entry_point("interviewer")
        builder.add_conditional_edges(
            "interviewer",
            route_graph,
            {"listen_and_evaluate": "listen_and_evaluate", "force_topic_switch": "force_topic_switch", "generate_report": "generate_closing"},
        )
        builder.add_edge("listen_and_evaluate", "interviewer")
        builder.add_edge("force_topic_switch", "interviewer")
        builder.add_edge("generate_closing", "generate_report")
        builder.add_edge("generate_report", "__end__")

        # interrupt_after=["interviewer"]: pause after each interviewer turn.
        # Each ainvoke call does exactly one round: evaluate prior answer →
        # generate next question → pause. Enables per-message WhatsApp turns.
        app = builder.compile(checkpointer=checkpointer, interrupt_after=["interviewer"])

        # Initial state — WhatsApp uses turn-based, not time-based.
        # Priority: DB-persisted topics (set at kickoff) → in-memory cache → hardcoded fallback.
        target_topics = (
            (session.target_topics if session.target_topics else None)
            or self._session_topics.get(interview_id)
            or ["specialty pet food brand perception", "premium pricing willingness", "natural ingredient trust", "purchase decision drivers"]
        )
        # Place report in same directory as the checkpoint DB so tests using a
        # tmpdir don't get FileNotFoundError writing to ./data/reports/
        db_dir = os.path.dirname(os.path.abspath(
            os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        ))
        os.makedirs(os.path.join(db_dir, "reports"), exist_ok=True)
        report_path = os.path.join(db_dir, "reports", f"{interview_id}.md")
        state = _default_state(
            topics=target_topics,
            time_mins=60.0,  # Virtual time for WhatsApp (not actually used)
            report_path=report_path,
        )
        # Override: turn-based urgency, not time-based
        state["max_turns"] = session.max_turns
        state["turn_count"] = 0
        state["time_elapsed_mins"] = 0.0

        return app, state

    # ------------------------------------------------------------------
    # Persistence (Phase 41c)
    # ------------------------------------------------------------------

    async def _persist_turns(
        self,
        interview_id: str,
        respondent_text: str,
        interviewer_text: str,
        modality: str,
        topic: str | None,
        voice_meta: "VoiceMetadata | None" = None,
    ) -> None:
        """Write respondent + interviewer turns to interview_turns (best-effort).
        Phase 45: also writes paralinguistic/emotion metadata for the respondent turn.

        Turn numbers are derived from the DB (MAX existing + 1) rather than an
        in-memory counter so they survive process restarts. The TurnEngine is
        recreated on every webhook call, so _turn_counters would always reset to 0
        and cause duplicate turn_number=1 inserts (silently skipped by INSERT OR IGNORE)
        for every turn after the first.
        """
        if not self._interviews:
            return
        try:
            # Compute next turn slot from DB — resilient to process restarts
            async with self._interviews._conn.execute(
                "SELECT COALESCE(MAX(turn_number), 0) FROM interview_turns WHERE interview_id = ?",
                (interview_id,),
            ) as cur:
                row = await cur.fetchone()
            max_n = row[0] if row else 0
            respondent_n = max_n + 1
            interviewer_n = max_n + 2

            respondent_turn_id = await self._interviews.record_turn(
                interview_id=interview_id,
                turn_number=respondent_n,
                role="respondent",
                content=respondent_text,
                topic=topic,
                modality=modality,
            )
            # Phase 45: write voice/text metadata immediately after the turn row
            if voice_meta is not None and respondent_turn_id is not None:
                try:
                    await self._interviews.update_turn_voice_metadata(respondent_turn_id, voice_meta)
                except Exception as vm_err:
                    logger.debug("Voice metadata write failed (non-fatal): %s", vm_err)

            if interviewer_text:
                await self._interviews.record_turn(
                    interview_id=interview_id,
                    turn_number=interviewer_n,
                    role="interviewer",
                    content=interviewer_text,
                    topic=topic,
                    modality="text",
                )
        except Exception as e:
            logger.debug("Failed to persist WA turns for %s: %s", interview_id, e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_opt_out(self, body: str) -> bool:
        return body.strip().lower() in _OPT_OUT_KEYWORDS

    async def _handle_opt_out(self, session: WaSession) -> None:
        interview_id = session.interview_id
        logger.info("Respondent opted out: phone=%s interview=%s", session.phone_e164, interview_id)
        try:
            await self._sessions.transition(interview_id, "opted_out")
        except ValueError:
            pass  # Already in terminal state

    async def _transcribe_voice_note(
        self, url: str, media_content_type: str | None = None
    ) -> str:
        """Download and transcribe a WhatsApp voice note via Whisper.

        WhatsApp voice notes arrive as OGG/Opus (audio/ogg). Whisper-CLI
        requires WAV input, so we convert via ffmpeg before transcribing.
        Twilio media URLs require Basic Auth (account SID + auth token).
        """
        import tempfile

        # --- 1. Download (Twilio requires Basic Auth) ---
        import aiohttp
        try:
            auth = aiohttp.BasicAuth(
                self._config.account_sid, self._config.auth_token
            )
            async with aiohttp.ClientSession() as http:
                async with http.get(url, auth=auth) as resp:
                    if resp.status != 200:
                        logger.warning(
                            "Voice note download failed: HTTP %d from %s", resp.status, url
                        )
                        return ""
                    audio_bytes = await resp.read()
        except Exception:
            logger.warning("Failed to download voice note from %s", url, exc_info=True)
            return ""

        if not audio_bytes:
            return ""

        # Determine file extension from content type
        # WhatsApp sends audio/ogg (Opus); fallback to .ogg if unknown
        content_type = (media_content_type or "audio/ogg").lower()
        if "mp4" in content_type or "m4a" in content_type:
            src_suffix = ".m4a"
        elif "mp3" in content_type or "mpeg" in content_type:
            src_suffix = ".mp3"
        elif "amr" in content_type:
            src_suffix = ".amr"
        else:
            src_suffix = ".ogg"  # default: WhatsApp OGG/Opus

        temp_src = temp_wav = None
        try:
            # --- 2. Write raw audio to temp file ---
            with tempfile.NamedTemporaryFile(suffix=src_suffix, delete=False) as f:
                f.write(audio_bytes)
                temp_src = f.name

            # --- 3. Convert to 16kHz mono WAV via ffmpeg (required by Whisper) ---
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_wav = f.name

            ffmpeg_proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-i", temp_src,
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                temp_wav,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, ffmpeg_err = await ffmpeg_proc.communicate()
            if ffmpeg_proc.returncode != 0:
                logger.warning(
                    "ffmpeg conversion failed (rc=%d): %s",
                    ffmpeg_proc.returncode,
                    ffmpeg_err.decode()[:300],
                )
                return ""

            # --- 4. Transcribe with Whisper (matches livekit_agent.py approach) ---
            whisper_bin = os.environ.get("WHISPER_BIN", "whisper-cli")
            model = os.environ.get("WHISPER_MODEL", "")
            # Argument order matters: -f <file> first, then -m <model>.
            # Do NOT use --no-timestamps: it suppresses the [time-->time] prefix that
            # frames each output line; without it, stdout may be empty on some builds.
            cmd = [whisper_bin, "-f", temp_wav]
            if model:
                cmd += ["-m", model]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            except asyncio.TimeoutError:
                proc.kill()
                logger.warning("Whisper timed out transcribing voice note")
                return ""

            if proc.returncode != 0:
                logger.warning(
                    "Whisper failed (rc=%d): %s", proc.returncode, stderr.decode()[:300]
                )
                return ""

            # stdout format: "[HH:MM:SS.mmm --> HH:MM:SS.mmm]  transcript text"
            # Strip timestamp prefix from each line; drop whisper internal log lines.
            raw = stdout.decode("utf-8", errors="ignore")
            lines = []
            for line in raw.splitlines():
                line = re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "", line).strip()
                if line and not line.startswith("whisper_"):
                    lines.append(line)
            text = " ".join(lines).strip()

            if text:
                logger.info("Voice note transcribed (%d chars): %s", len(text), text[:120])
            else:
                logger.warning("Whisper returned empty transcript for voice note (raw=%r)", raw[:200])
            return text

        except FileNotFoundError as e:
            logger.warning("Binary not found during voice note transcription: %s", e)
            return ""
        except Exception:
            logger.warning("Voice note transcription error", exc_info=True)
            return ""
        finally:
            for path in (temp_src, temp_wav):
                if path:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    async def _transcribe_and_analyse_voice_note(
        self,
        url: str,
        media_content_type: str | None = None,
    ) -> tuple[str, "VoiceMetadata | None"]:
        """Download, transcribe, and run Phase 45 paralinguistic analysis on a voice note.

        Returns (transcript, VoiceMetadata | None). The WAV bytes are analysed
        before the temp files are deleted so no additional disk I/O is needed.
        """
        from src.analysis.voice_features import analyse_voice

        import tempfile
        import aiohttp

        audio_bytes = b""
        try:
            auth = aiohttp.BasicAuth(self._config.account_sid, self._config.auth_token)
            async with aiohttp.ClientSession() as http:
                async with http.get(url, auth=auth) as resp:
                    if resp.status != 200:
                        logger.warning("Voice note download failed: HTTP %d", resp.status)
                        return "", None
                    audio_bytes = await resp.read()
        except Exception:
            logger.warning("Failed to download voice note from %s", url, exc_info=True)
            return "", None

        if not audio_bytes:
            return "", None

        content_type = (media_content_type or "audio/ogg").lower()
        src_suffix = ".ogg"
        if "mp4" in content_type or "m4a" in content_type:
            src_suffix = ".m4a"
        elif "mp3" in content_type or "mpeg" in content_type:
            src_suffix = ".mp3"
        elif "amr" in content_type:
            src_suffix = ".amr"

        temp_src = temp_wav = None
        transcript = ""
        wav_bytes = b""

        try:
            with tempfile.NamedTemporaryFile(suffix=src_suffix, delete=False) as f:
                f.write(audio_bytes)
                temp_src = f.name

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_wav = f.name

            ffmpeg_proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-i", temp_src,
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                temp_wav,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, ffmpeg_err = await ffmpeg_proc.communicate()
            if ffmpeg_proc.returncode != 0:
                logger.warning("ffmpeg conversion failed: %s", ffmpeg_err.decode()[:300])
                return "", None

            # Read WAV bytes for emotion analysis before Whisper deletes them
            with open(temp_wav, "rb") as wf:
                wav_bytes = wf.read()

            whisper_bin = os.environ.get("WHISPER_BIN", "whisper-cli")
            model = os.environ.get("WHISPER_MODEL", "")
            cmd = [whisper_bin, "-f", temp_wav]
            if model:
                cmd += ["-m", model]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            except asyncio.TimeoutError:
                proc.kill()
                logger.warning("Whisper timed out transcribing voice note")
                return "", None

            if proc.returncode != 0:
                logger.warning("Whisper failed (rc=%d)", proc.returncode)
                return "", None

            raw = stdout.decode("utf-8", errors="ignore")
            lines = []
            for line in raw.splitlines():
                line = re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "", line).strip()
                if line and not line.startswith("whisper_"):
                    lines.append(line)
            transcript = " ".join(lines).strip()
            logger.info("Voice note transcribed (%d chars)", len(transcript))

        except Exception:
            logger.warning("Voice note transcription error", exc_info=True)
            return "", None
        finally:
            for path in (temp_src, temp_wav):
                if path:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

        # Phase 45: run paralinguistic + emotion analysis on the WAV
        voice_meta = None
        if wav_bytes and transcript:
            try:
                voice_meta = await asyncio.to_thread(analyse_voice, wav_bytes, transcript, None)
            except Exception as exc:
                logger.debug("Voice analysis on note failed (non-fatal): %s", exc)

        return transcript, voice_meta

    def _gap_seconds(self, session: WaSession) -> float:
        """Seconds since last inbound activity."""
        last_inbound = _parse_iso(session.last_inbound_at)
        if not last_inbound:
            return float("inf")
        return (datetime.now(timezone.utc) - last_inbound).total_seconds()

    async def _inject_recap(
        self,
        body: str,
        session: WaSession,
        interview_id: str,
    ) -> str:
        """Prepend a brief recap before forwarding to the graph."""
        topics_covered = []
        try:
            checkpointer = await get_async_checkpointer()
            checkpoint = checkpointer.get({"configurable": {"thread_id": f"wa_{interview_id}"}})
            if checkpoint and checkpoint.get("channel_values"):
                coverage = checkpoint["channel_values"].get("topic_coverage", {})
                topics_covered = [t for t, s in coverage.items() if s in ("partially_covered", "fully_covered")]
        except Exception:
            pass

        recap = ""
        if topics_covered:
            recap = f"[Recap: We've discussed {', '.join(topics_covered[:2])}. ] "
        return recap + body

    async def _send_budget_exhausted(self, phone: str, interview_id: str) -> str:
        """Send a polite message that the turn budget is exhausted."""
        sender = WhatsAppSender(self._config, self._db)
        try:
            await sender.send_freeform(
                phone,
                "Thank you for your time! We've reached the end of our interview. "
                "Your responses have been recorded.",
                interview_id,
            )
        except WindowClosedError:
            pass
        await self._sessions.transition(interview_id, "completed")
        return ""
