"""
REST API endpoints for interview management (Phase 35a).

Endpoints:
    GET    /api/health              — Health check
    GET    /api/interviews          — List all interviews
    GET    /api/interviews/{id}     — Get interview state
    POST   /api/interviews          — Start a new interview
    POST   /api/interviews/{id}/stop — Stop a running interview
    GET    /api/reports             — List generated reports
    GET    /api/reports/{id}        — Get report content
    POST   /api/aggregate           — Trigger aggregation
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src import logger
from src.schema import InterviewState

router = APIRouter()

# In-memory store for running interviews: interview_id -> asyncio.Task
_running_interviews: dict[str, asyncio.Task] = {}


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class StartInterviewRequest(BaseModel):
    topics: list[str] = []
    time_allocated_mins: float = 10.0
    template_path: str | None = None


class InterviewSummary(BaseModel):
    id: str
    status: str  # "running", "completed", "stopped"
    topics: list[str]
    turn_count: int = 0
    time_elapsed_mins: float = 0.0
    topic_coverage: dict[str, str] = {}


class TopicOverrideRequest(BaseModel):
    topic: str


class StartLiveKitInterviewRequest(BaseModel):
    interview_id: str | None = None
    topics: list[str] = []
    time_allocated_mins: float = 10.0


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check endpoint — returns server status and running interview count."""
    return {
        "status": "ok",
        "interviews_running": len(_running_interviews),
    }


@router.get("/agent-status/{interview_id}")
async def agent_status(interview_id: str) -> dict[str, Any]:
    """Debug endpoint — returns the live agent room state for an interview.

    Open in browser: http://127.0.0.1:8000/api/agent-status/test_123
    """
    from src.api.livekit_agent import _running_livekit_agents
    from livekit import rtc as lk_rtc

    agent = _running_livekit_agents.get(interview_id)
    if not agent:
        return {"error": "agent not found", "running_ids": list(_running_livekit_agents.keys())}

    # Try to inspect the agent's room (if accessible via the task)
    task = agent._task
    result: dict[str, Any] = {
        "interview_id": interview_id,
        "agent_running": agent._running,
        "task_done": task.done() if task else None,
        "task_exception": str(task.exception()) if (task and task.done() and not task.cancelled()
                                                      and task.exception()) else None,
        "room_name": agent._room_name,
        "respondent_identity": f"respondent-{agent._raw_id}",
    }
    return result


# ---------------------------------------------------------------------------
# Interview endpoints
# ---------------------------------------------------------------------------

@router.get("/interviews", response_model=list[InterviewSummary])
async def list_interviews() -> list[InterviewSummary]:
    """List all interviews (running + completed from checkpoints/reports)."""
    results: list[InterviewSummary] = []
    seen_ids: set[str] = set()

    # Add asyncio-task-tracked interviews
    for iid, task in _running_interviews.items():
        seen_ids.add(iid)
        results.append(InterviewSummary(
            id=iid,
            status="running" if not task.done() else "completed",
            topics=[],
        ))

    # Add LiveKit agent interviews (present even when inner task has already completed)
    try:
        from src.api.livekit_agent import _running_livekit_agents
        for iid, agent in _running_livekit_agents.items():
            if iid not in seen_ids:
                seen_ids.add(iid)
                results.append(InterviewSummary(
                    id=iid,
                    status="running" if agent._running else "completed",
                    topics=agent._topics,
                ))
    except ImportError:
        pass

    # Scan for completed interviews (report files + state files)
    report_dirs = [Path("reports"), Path("."), Path.cwd() / "reports"]
    for base_dir in report_dirs:
        if not base_dir.is_dir():
            continue
        for f in base_dir.glob("interview_report_*.md"):
            iid = f.stem.replace("interview_report_", "")
            if iid not in seen_ids:
                seen_ids.add(iid)
                results.append(InterviewSummary(
                    id=iid,
                    status="completed",
                    topics=[],
                ))
        for f in base_dir.glob("interview_state_*.json"):
            iid = f.stem.replace("interview_state_", "")
            if iid not in seen_ids:
                seen_ids.add(iid)
                results.append(InterviewSummary(
                    id=iid,
                    status="completed",
                    topics=[],
                ))

    return results


@router.get("/interviews/{interview_id}")
async def get_interview(interview_id: str) -> dict[str, Any]:
    """Get interview state and report if available."""
    # Check LiveKit agent registry FIRST — it is authoritative for LiveKit interviews.
    # The agent object persists even when the inner asyncio task has finished (e.g.
    # when the LiveKit server is unavailable in dev), so checking it before the task
    # dict avoids a false "completed" when the task is done but the agent is still alive.
    try:
        from src.api.livekit_agent import _running_livekit_agents
        if interview_id in _running_livekit_agents:
            agent = _running_livekit_agents[interview_id]
            return {
                "id": interview_id,
                "status": "running" if agent._running else "completed",
            }
    except ImportError:
        pass

    # Fallback: asyncio-task-tracked standard interviews
    if interview_id in _running_interviews:
        task = _running_interviews[interview_id]
        return {
            "id": interview_id,
            "status": "running" if not task.done() else "completed",
        }

    # Try to load state from JSON file (completed interviews)
    state_file = Path(f"interview_state_{interview_id}.json")
    if state_file.is_file():
        state = json.loads(state_file.read_text())
        return {
            "id": interview_id,
            "status": "completed",
            "state": state,
        }

    raise HTTPException(status_code=404, detail=f"Interview {interview_id} not found")


@router.post("/interviews", response_model=dict[str, str])
async def start_interview(req: StartInterviewRequest) -> dict[str, str]:
    """Start a new interview session.

    Launches `run_interview_async()` as a background asyncio.Task and
    tracks it by interview ID for lifecycle management.
    """
    if not req.topics:
        topics_str = os.environ.get("DEFAULT_TOPICS", "market entry strategy,pricing sensitivity,brand perception")
        topics = [t.strip() for t in topics_str.split(",") if t.strip()]
    else:
        topics = req.topics

    interview_id = f"interview_{int(time.time())}"

    # Import here to avoid circular imports
    from src.graph import run_interview_async

    # Launch as background task
    task = asyncio.create_task(
        run_interview_async(
            topics=topics,
            time_mins=req.time_allocated_mins,
            report_path=f"reports/interview_report_{interview_id}.md",
        )
    )
    _running_interviews[interview_id] = task
    task.add_done_callback(lambda t: _running_interviews.pop(interview_id, None))

    logger.info("Interview %s started with topics: %s", interview_id, topics)
    return {"interview_id": interview_id, "status": "running"}


@router.post("/interviews/{interview_id}/stop")
async def stop_interview(interview_id: str) -> dict[str, str]:
    """Stop a running interview.

    Calls `stop_interview()` from nodes.py which triggers the stop signal,
    causing the graph to route to closing + report generation.
    """
    from src.nodes import stop_interview as _stop_interview

    if interview_id not in _running_interviews:
        raise HTTPException(status_code=404, detail=f"Interview {interview_id} not found")

    task = _running_interviews[interview_id]
    if task.done():
        return {"interview_id": interview_id, "status": "already_completed"}

    # Trigger the stop signal
    _stop_interview()
    logger.info("Interview %s stopped via API", interview_id)
    return {"interview_id": interview_id, "status": "stopping"}


# ---------------------------------------------------------------------------
# LiveKit interview endpoints (Phase 36-livekit)
# ---------------------------------------------------------------------------

@router.post("/interviews/livekit", response_model=dict[str, str])
async def start_livekit_interview(req: StartLiveKitInterviewRequest) -> dict[str, str]:
    """Start a new interview session using the LiveKit E2E audio pipeline.

    Unlike the standard POST /api/interviews endpoint, this creates a
    LiveKit room and starts the LiveKit agent as a background task.
    The frontend respondent connects to the LiveKit room for audio I/O,
    while the researcher monitors via the existing WebSocket channel.

    Returns:
        {
            "interview_id": "<id>",
            "status": "running",
            "livekit_room": "interview-<id>"
        }
    """
    if not req.topics:
        topics_str = os.environ.get("DEFAULT_TOPICS", "market entry strategy,pricing sensitivity,brand perception")
        topics = [t.strip() for t in topics_str.split(",") if t.strip()]
    else:
        topics = req.topics

    # Idempotency: reuse existing interview if the same ID is provided
    if req.interview_id and req.interview_id in _running_interviews:
        task = _running_interviews[req.interview_id]
        raw_id = req.interview_id.removeprefix("interview_")
        return {
            "interview_id": req.interview_id,
            "status": "running" if not task.done() else "completed",
            "livekit_room": f"interview-{raw_id}",
        }

    interview_id = req.interview_id or f"interview_{int(time.time())}"
    # Strip the "interview_" prefix for room/participant naming to avoid double prefix
    raw_id = interview_id.removeprefix("interview_")
    room_name = f"interview-{raw_id}"

    # Start the LiveKit agent as a background task
    try:
        from src.api.livekit_agent import start_livekit_interview as _start_livekit

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        token_resp = await _create_agent_token(room_name, url)

        # start_livekit_interview() creates the agent and calls agent.start(), which
        # internally does asyncio.create_task(agent._run_interview()). The outer
        # coroutine returns quickly. We need to track the *inner* long-running task,
        # not the outer coroutine wrapper. We do this by awaiting the starter and then
        # grabbing the agent's internal task reference.
        from src.api.livekit_agent import _running_livekit_agents

        agent = await _start_livekit(
            interview_id=interview_id,
            raw_id=raw_id,
            topics=topics,
            time_mins=req.time_allocated_mins,
            url=url,
            token=token_resp["token"],
            room_name=room_name,
        )

        # Store the inner task for legacy compatibility with GET /api/interviews.
        # Do NOT add a done-callback: if LiveKit is unavailable the inner task fails
        # immediately, but the agent is still in _running_livekit_agents and
        # get_interview() checks that registry as a fallback.
        inner_task = agent._task
        if inner_task:
            _running_interviews[interview_id] = inner_task

        logger.info("LiveKit interview %s started with topics: %s", interview_id, topics)
        return {
            "interview_id": interview_id,
            "status": "running",
            "livekit_room": room_name,
        }

    except Exception as e:
        logger.error("Failed to start LiveKit interview: %s", e)
        raise HTTPException(status_code=500, detail=f"LiveKit interview start failed: {e}")


async def _create_agent_token(room_name: str, url: str) -> dict:
    """Helper to create a LiveKit agent token."""
    from datetime import timedelta
    from livekit.api import AccessToken, VideoGrants

    api_key = os.environ.get("LIVEKIT_API_KEY", "")
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "")

    # Extract interview_id from room_name (e.g. "interview-123" → "123")
    interview_id_from_room = room_name.removeprefix("interview-")
    full_interview_id = f"interview_{interview_id_from_room}"

    token = (
        AccessToken(api_key, api_secret)
        .with_identity(f"agent-{full_interview_id}")
        .with_name("livekit-agent")
        .with_metadata(f"interview_id={full_interview_id};role=agent")
        .with_ttl(timedelta(seconds=7200))
        .with_grants(VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
            room_admin=True,
            # hidden omitted — same reason as livekit_endpoint.py
        ))
    )

    return {"token": token.to_jwt(), "url": url, "room_name": room_name}


@router.post("/interviews/livekit/{interview_id}/stop")
async def stop_livekit_interview(interview_id: str) -> dict:
    """Stop a running LiveKit interview gracefully (plays closing, writes report)."""
    from src.api.livekit_agent import _running_livekit_agents

    agent = _running_livekit_agents.get(interview_id)
    in_tasks = interview_id in _running_interviews

    if not agent and not in_tasks:
        raise HTTPException(status_code=404, detail=f"Interview {interview_id} not found")

    report_path = None
    if agent:
        # Graceful stop: exit loop → play closing → write report
        report_path = await agent.stop_gracefully(timeout=90.0)
        _running_livekit_agents.pop(interview_id, None)

    _running_interviews.pop(interview_id, None)
    logger.info("LiveKit interview %s stopped gracefully, report=%s", interview_id, report_path)
    return {"interview_id": interview_id, "status": "stopped", "report_path": report_path}


@router.post("/interviews/{interview_id}/override-topic")
async def override_topic(interview_id: str, req: TopicOverrideRequest) -> dict[str, str]:
    """Force the interviewer to focus on a specific topic (Phase 37).

    Sets the `current_topic` in the running interview's state, which the
    interviewer node checks before generating its next utterance.
    """
    if interview_id not in _running_interviews:
        raise HTTPException(status_code=404, detail=f"Interview {interview_id} not found")

    task = _running_interviews[interview_id]
    if task.done():
        return {"interview_id": interview_id, "status": "already_completed"}

    # Store the override in a global dict that the interviewer node checks
    from src.nodes import _topic_override

    _topic_override["__current__"] = req.topic
    logger.info("Interview %s topic overridden to: %s", interview_id, req.topic)
    return {"interview_id": interview_id, "status": "topic_overridden", "topic": req.topic}


# ---------------------------------------------------------------------------
# Report endpoints
# ---------------------------------------------------------------------------

@router.get("/reports")
async def list_reports() -> list[dict[str, str]]:
    """List generated interview reports."""
    results = []
    for d in [Path("reports"), Path(".")]:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("interview_report_*.md")):
            results.append({
                "id": f.stem.replace("interview_report_", ""),
                "path": str(f),
                "filename": f.name,
            })
    return results


@router.get("/reports/{report_id}")
async def get_report(report_id: str) -> dict[str, Any]:
    """Get a report by ID — returns both .md and .json if available."""
    md_path = Path(f"reports/interview_report_{report_id}.md")
    json_path = Path(f"reports/interview_report_{report_id}.json")

    result: dict[str, Any] = {"id": report_id}

    if md_path.is_file():
        result["md"] = md_path.read_text()
    elif (Path("reports") / f"{report_id}.md").is_file():
        result["md"] = (Path("reports") / f"{report_id}.md").read_text()

    if json_path.is_file():
        result["json"] = json.loads(json_path.read_text())
    elif (Path("reports") / f"{report_id}.json").is_file():
        result["json"] = json.loads((Path("reports") / f"{report_id}.json").read_text())

    if "md" not in result and "json" not in result:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")

    return result


# ---------------------------------------------------------------------------
# Aggregation endpoints
# ---------------------------------------------------------------------------

@router.post("/aggregate")
async def trigger_aggregation(directory: str = "reports") -> dict[str, str]:
    """Trigger aggregation on a directory of interview reports."""
    from src.aggregator import (
        _collect_interviews,
        generate_aggregated_report,
        write_aggregated_report,
    )

    interviews = _collect_interviews(directory)
    if not interviews:
        raise HTTPException(status_code=404, detail=f"No interviews found in {directory}")

    target_topics = list(interviews[0][1].coverage.keys())
    aggregated = generate_aggregated_report(interviews, target_topics=target_topics)

    output_path = f"aggregated_report_{int(time.time())}.md"
    write_aggregated_report(output_path, interviews, aggregated, target_topics=target_topics)

    return {"status": "aggregated", "output": output_path, "interviews": len(interviews)}
