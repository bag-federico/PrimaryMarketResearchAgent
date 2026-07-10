"""
WebSocket state broadcaster for real-time interview state updates (Phase 35a).

Provides two WebSocket endpoints (both on port 8000 via FastAPI):
- `/ws/researcher/{interview_id}` — pushes full state snapshots to researcher clients
- `/ws/respondent/{session_id}` — pushes lightweight VAD/topic updates to respondents

The researcher WS previously ran on a separate port (8001) via raw websockets.serve
to work around a ping/pong issue with older Starlette versions. With modern FastAPI
(0.115+) and asyncio.wait_for-based receive loops the issue no longer applies, so
both endpoints live here on port 8000 — no separate server, no Vite proxy split.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src import logger
from src.schema import InterviewState

router = APIRouter()

# Registry: interview_id -> set of FastAPI WebSocket connections (researcher)
_researcher_clients: dict[str, set[WebSocket]] = {}
_researcher_lock = asyncio.Lock()

# Registry: session_id -> set of FastAPI WebSocket connections (respondent)
_respondent_clients: dict[str, set[WebSocket]] = {}


def _state_to_snapshot(state: InterviewState) -> dict[str, Any]:
    """Serialize InterviewState to a JSON snapshot for the researcher dashboard."""
    conversation_history = state.get("conversation_history", [])
    recent_history = []
    for msg in conversation_history[-50:]:
        if hasattr(msg, "type"):
            msg_type = (
                msg.type()
                if callable(getattr(msg, "type", None))
                else getattr(msg, "type", "")
            )
        elif isinstance(msg, dict):
            msg_type = msg.get("type", "")
        else:
            msg_type = type(msg).__name__

        content = ""
        if hasattr(msg, "content"):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
        elif isinstance(msg, dict):
            content = msg.get("content", "")

        entry: dict = {"type": msg_type, "content": content[:500]}
        # Phase 45: preserve voice_meta from livekit_agent conversation_history entries
        if isinstance(msg, dict) and msg.get("voice_meta"):
            entry["voice_meta"] = msg["voice_meta"]
        recent_history.append(entry)

    return {
        "topic_coverage": state.get("topic_coverage", {}),
        "urgency_level": state.get("urgency_level"),
        "time_elapsed_mins": state.get("time_elapsed_mins", 0.0),
        "turn_count": state.get("turn_count", 0),
        "current_topic": state.get("current_topic"),
        "conversation_summary": state.get("conversation_summary", "")[:500],
        "completeness_score": state.get("completeness_score", 0.0),
        "last_user_response": (state.get("last_user_response") or "")[:200],
        "last_interviewer_utterance": (state.get("last_interviewer_utterance") or "")[:200],
        "previous_topic": state.get("previous_topic"),
        "topic_transition_text": state.get("topic_transition_text"),
        "topic_confidence": state.get("topic_confidence", {}),
        "topic_turn_counts": state.get("topic_turn_counts", {}),
        "conversation_history": recent_history,
        "time_allocated_mins": state.get("time_allocated_mins", 0.0),
        "timestamp": time.time(),
    }


class StateBroadcaster:
    """Broadcasts interview state to all connected researcher WebSocket clients."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def broadcast_state(self, interview_id: str, state: Any) -> None:
        """Send a state snapshot to all researcher clients watching this interview."""
        snapshot = _state_to_snapshot(state)
        msg = json.dumps({"type": "state", "data": snapshot})

        async with _researcher_lock:
            clients = _researcher_clients.get(interview_id, set())
            dead: set[WebSocket] = set()
            for ws in list(clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.add(ws)
            for ws in dead:
                clients.discard(ws)
            if not clients:
                _researcher_clients.pop(interview_id, None)

    async def broadcast_agent_status(self, interview_id: str, status: str) -> None:
        """Send a lightweight agent-status-only message — does NOT overwrite the
        researcher's full state snapshot. Handled separately in useResearcherWS."""
        msg = json.dumps({"type": "agent_status", "status": status})
        async with _researcher_lock:
            clients = _researcher_clients.get(interview_id, set())
            dead: set[WebSocket] = set()
            for ws in list(clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.add(ws)
            for ws in dead:
                clients.discard(ws)

    async def connect_respondent(self, session_id: str, ws: WebSocket) -> None:
        """Register a respondent WebSocket for a session."""
        await ws.accept()
        async with self._lock:
            if session_id not in _respondent_clients:
                _respondent_clients[session_id] = set()
            _respondent_clients[session_id].add(ws)
        await ws.send_text(
            json.dumps({"type": "connected", "session_id": session_id, "timestamp": time.time()})
        )

    async def broadcast_respondent(self, session_id: str, data: dict) -> None:
        """Push lightweight updates to respondent clients."""
        async with self._lock:
            clients = _respondent_clients.get(session_id, set())
            for ws in list(clients):
                try:
                    await ws.send_text(json.dumps(data))
                except Exception:
                    clients.discard(ws)


# Global broadcaster instance used by livekit_agent.py and graph.py
broadcaster = StateBroadcaster()


# ---------------------------------------------------------------------------
# WebSocket routes
# ---------------------------------------------------------------------------

@router.websocket("/ws/researcher/{interview_id}")
async def researcher_ws(interview_id: str, ws: WebSocket) -> None:
    """Researcher WebSocket — streams full state snapshots in real time."""
    await ws.accept()

    async with _researcher_lock:
        if interview_id not in _researcher_clients:
            _researcher_clients[interview_id] = set()
        _researcher_clients[interview_id].add(ws)

    await ws.send_text(
        json.dumps({"type": "initial", "interview_id": interview_id, "timestamp": time.time()})
    )
    logger.info("Researcher connected to interview %s", interview_id)

    # Send pings on a timer via a separate task so the receive loop is never
    # wrapped in asyncio.wait_for — wait_for injects CancelledError into
    # ws.receive() on timeout, which corrupts Starlette's WebSocket state
    # machine in Python 3.12+ (asyncio.timeout() internals).
    async def _ping() -> None:
        while True:
            await asyncio.sleep(20)
            try:
                await ws.send_text(json.dumps({"type": "ping"}))
            except Exception:
                return

    ping_task = asyncio.create_task(_ping())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                logger.info(
                    "Researcher WS disconnect (code=%s) for interview %s",
                    msg.get("code"), interview_id,
                )
                break
    except WebSocketDisconnect as exc:
        logger.info(
            "Researcher WS WebSocketDisconnect (code=%s) for interview %s",
            exc.code, interview_id,
        )
    except Exception:
        logger.exception("Error in researcher WS handler for interview %s", interview_id)
    finally:
        ping_task.cancel()
        async with _researcher_lock:
            _researcher_clients.get(interview_id, set()).discard(ws)
            if not _researcher_clients.get(interview_id):
                _researcher_clients.pop(interview_id, None)
        logger.info("Researcher disconnected from interview %s", interview_id)


@router.websocket("/ws/respondent/{session_id}")
async def respondent_ws(session_id: str, ws: WebSocket) -> None:
    """Respondent WebSocket — receives lightweight status updates."""
    await broadcaster.connect_respondent(session_id, ws)
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        _respondent_clients.get(session_id, set()).discard(ws)
        logger.info("Respondent disconnected from session %s", session_id)
