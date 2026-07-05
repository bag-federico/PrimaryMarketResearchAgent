"""
LiveKit room and token management for the respondent interview flow (Phase 36-livekit).

Provides endpoints for:
- Creating a LiveKit room for an interview session
- Generating JWT tokens for the frontend respondent (publish + subscribe)
- Generating JWT tokens for the backend agent participant

Tokens are scoped to the room and expire after the interview duration + buffer.

Note: Uses the livekit-api >= 0.10.0 API (AccessToken.with_grants/with_ttl chain).
"""

from __future__ import annotations

import os
import time
from datetime import timedelta

from fastapi import APIRouter, HTTPException
from livekit.api import AccessToken, VideoGrants

from src import logger

router = APIRouter()


def _get_livekit_config() -> tuple[str, str, str]:
    """Return (url, api_key, api_secret) from environment."""
    url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
    api_key = os.environ.get("LIVEKIT_API_KEY", "")
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "")
    if not api_key or not api_secret:
        raise HTTPException(status_code=500, detail="LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set")
    return url, api_key, api_secret


def _build_respondent_grants(interview_id: str) -> VideoGrants:
    """Build VideoGrants for the frontend respondent participant."""
    raw_id = interview_id.removeprefix("interview_")
    room_name = f"interview-{raw_id}"
    return VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )


def _build_agent_grants(interview_id: str) -> VideoGrants:
    """Build VideoGrants for the backend agent participant."""
    raw_id = interview_id.removeprefix("interview_")
    room_name = f"interview-{raw_id}"
    return VideoGrants(
        room_join=True,
        room=room_name,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
        room_admin=True,
        # hidden=True removed: hidden participants don't trigger ParticipantJoined
        # events on other clients, so livekit-client can't attach the agent's
        # published TTS track to a participant record, and RoomAudioRenderer
        # never creates the <audio> element — respondent hears nothing.
    )


@router.post("/livekit/room")
async def create_interview_room(interview_id: str) -> dict:
    """Create a LiveKit room and return connection details for the frontend respondent.

    Args:
        interview_id: The interview session identifier.

    Returns:
        {
            "url": "ws://127.0.0.1:7880",
            "room_name": "interview-{interview_id}",
            "token": "<JWT for frontend respondent>",
            "interview_id": "<interview_id>"
        }
    """
    url, api_key, api_secret = _get_livekit_config()
    raw_id = interview_id.removeprefix("interview_")
    room_name = f"interview-{raw_id}"

    # Build JWT token for the frontend respondent
    token = (
        AccessToken(api_key, api_secret)
        .with_identity(f"respondent-{raw_id}")
        .with_name("respondent")
        .with_metadata(f"interview_id={interview_id};role=respondent")
        .with_ttl(timedelta(seconds=7200))  # 2-hour expiry
        .with_grants(_build_respondent_grants(interview_id))
    )

    signed_token = token.to_jwt()

    logger.info("Created LiveKit room=%s for interview=%s", room_name, interview_id)

    return {
        "url": url,
        "room_name": room_name,
        "token": signed_token,
        "interview_id": interview_id,
    }


@router.post("/livekit/agent-token")
async def create_agent_token(interview_id: str) -> dict:
    """Generate a JWT token for the backend LiveKit agent participant.

    The agent joins the room as a system participant:
    - Subscribes to the respondent's audio track (for STT)
    - Publishes TTS audio back to the room

    Args:
        interview_id: The interview session identifier.

    Returns:
        {
            "url": "ws://127.0.0.1:7880",
            "room_name": "interview-{interview_id}",
            "token": "<JWT for backend agent>"
        }
    """
    url, api_key, api_secret = _get_livekit_config()
    raw_id = interview_id.removeprefix("interview_")
    room_name = f"interview-{raw_id}"

    # Build JWT token for the backend agent
    token = (
        AccessToken(api_key, api_secret)
        .with_identity(f"agent-{interview_id}")
        .with_name("livekit-agent")
        .with_metadata(f"interview_id={interview_id};role=agent")
        .with_ttl(timedelta(seconds=7200))
        .with_grants(_build_agent_grants(interview_id))
    )

    signed_token = token.to_jwt()

    logger.info("Created agent token for room=%s, interview=%s", room_name, interview_id)

    return {
        "url": url,
        "room_name": room_name,
        "token": signed_token,
    }
