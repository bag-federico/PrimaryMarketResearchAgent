"""
Phase 40d test gate — WhatsApp Researcher Dashboard API.

Tests:
  test_list_sessions_empty           — empty DB returns []
  test_list_sessions_returns_summary — sessions returned with correct schema
  test_phone_masking                 — E.164 phone masked: +CC···XXX
  test_phone_masking_short           — very short phone not mangled
  test_list_sessions_status_filter   — ?status= filter respected
  test_kickoff_creates_session       — POST /kickoff creates invited session
  test_kickoff_invalid_phone_no_plus — E.164 without + rejected 422
  test_kickoff_invalid_phone_letters — letters in phone rejected 422
  test_kickoff_empty_topics          — empty topics rejected 422
  test_kickoff_conflict_active       — second kickoff same phone returns 409
  test_nudge_window_open             — nudge while window open → 409 window_open
  test_nudge_quiet_hours             — nudge during quiet hours → 409 quiet_hours
  test_nudge_sends_template          — nudge with window closed, daytime → 200
  test_get_session_not_found         — unknown id → 404
  test_get_session_detail            — known id → full detail schema
  test_get_report_not_found          — no report file → 404
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from src.channels.whatsapp.config import WhatsAppConfig
from src.channels.whatsapp.db import WADatabase
from src.channels.whatsapp.sender import in_quiet_hours
from src.persistence.wa_sessions import WASessionRepository
from src.api.whatsapp_routes import _mask_phone

# ---------------------------------------------------------------------------
# Test credentials
# ---------------------------------------------------------------------------

TEST_ACCOUNT_SID = "ACtest00000000000000000000000000"
TEST_AUTH_TOKEN = "aaaabbbbccccddddeeeeffffaaaabbbb"
TEST_FROM = "whatsapp:+14155238886"
TEST_PHONE = "+34666278061"
TEST_PHONE2 = "+12125550100"


def _make_test_env(overrides: dict | None = None) -> dict:
    env = {
        "TWILIO_ACCOUNT_SID": TEST_ACCOUNT_SID,
        "TWILIO_AUTH_TOKEN": TEST_AUTH_TOKEN,
        "TWILIO_WHATSAPP_FROM": TEST_FROM,
        "TWILIO_INVITE_CONTENT_SID": "HXtest_invite",
        "TWILIO_NUDGE_CONTENT_SID": "HXtest_nudge",
        "PUBLIC_BASE_URL": "https://test.example.com",
        "WHATSAPP_CHANNEL_ENABLED": "true",
        "WHATSAPP_MODE": "interview",
        "TWILIO_SIGNATURE_VALIDATION": "off",
        "WHATSAPP_QUIET_HOURS": "22-08",
        "WHATSAPP_ACCEPT_VOICE_NOTES": "true",
        "WHATSAPP_DEBOUNCE_SECONDS": "0",
        "WHATSAPP_INVITE_TEXT": "Hi! Research about {topics}. Reply START.",
    }
    if overrides:
        env.update(overrides)
    return env


def _build_app(db_path: str, env: dict | None = None) -> tuple[FastAPI, dict]:
    merged_env = _make_test_env(env)

    with patch.dict(os.environ, merged_env, clear=False):
        from src.api.whatsapp_routes import (
            _sessions_dep,
            _db_dep,
            _cfg_dep,
            router,
        )

        app = FastAPI()
        app.include_router(router)

        async def _test_db() -> AsyncIterator:
            async with await WADatabase.open(db_path) as db:
                yield db

        async def _test_sessions() -> AsyncIterator:
            async with await WASessionRepository.open(db_path) as repo:
                yield repo

        def _test_cfg() -> WhatsAppConfig:
            from src.channels.whatsapp.config import load_config
            return load_config()

        app.dependency_overrides[_db_dep] = _test_db
        app.dependency_overrides[_sessions_dep] = _test_sessions
        app.dependency_overrides[_cfg_dep] = _test_cfg

    return app, merged_env


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_40d.sqlite")


@pytest.fixture
async def invited_session(db_path):
    async with await WASessionRepository.open(db_path) as repo:
        iid = f"wa_{uuid.uuid4().hex[:12]}"
        await repo.create(TEST_PHONE, iid, max_turns=8, respondent_tz="Europe/Madrid")
        return iid


@pytest.fixture
async def active_session(db_path, invited_session):
    async with await WASessionRepository.open(db_path) as repo:
        await repo.transition(invited_session, "active")
        return invited_session


# ---------------------------------------------------------------------------
# Phone masking unit tests
# ---------------------------------------------------------------------------

def test_phone_masking():
    assert _mask_phone("+34666278061") == "+34···061"


def test_phone_masking_us():
    assert _mask_phone("+14155238886") == "+14···886"


def test_phone_masking_short():
    short = "+123"
    assert _mask_phone(short) == short  # too short to mask


# ---------------------------------------------------------------------------
# GET /api/whatsapp/sessions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_sessions_empty(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get("/api/whatsapp/sessions")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_list_sessions_returns_summary(db_path, invited_session):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get("/api/whatsapp/sessions")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    s = data[0]
    assert s["interview_id"] == invited_session
    assert s["phone_masked"] == "+34···061"
    assert s["status"] == "invited"
    assert s["turn_count"] == 0
    assert s["max_turns"] == 8
    assert "last_activity" in s
    assert "topic_coverage" in s


@pytest.mark.asyncio
async def test_list_sessions_status_filter_active(db_path, invited_session):
    # invited session, filter by active → empty
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get("/api/whatsapp/sessions?status=active")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_list_sessions_status_filter_invited(db_path, invited_session):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get("/api/whatsapp/sessions?status=invited")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


# ---------------------------------------------------------------------------
# POST /api/whatsapp/kickoff
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_kickoff_creates_session(db_path):
    app, env = _build_app(db_path)

    mock_msg = MagicMock()
    mock_msg.sid = "SMtest_kickoff"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", new_callable=AsyncMock, return_value=mock_msg):
            resp = await client.post(
                "/api/whatsapp/kickoff",
                json={"phone": TEST_PHONE, "topics": ["brand", "pricing"], "max_turns": 6},
            )

    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["status"] == "invited"
    assert data["interview_id"].startswith("wa_")

    # Verify session in DB
    async with await WASessionRepository.open(db_path) as repo:
        session = await repo.get_active_by_phone(TEST_PHONE)
    assert session is not None
    assert session.max_turns == 6
    assert session.status == "invited"


@pytest.mark.asyncio
async def test_kickoff_invalid_phone_no_plus(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(
                "/api/whatsapp/kickoff",
                json={"phone": "34666278061", "topics": ["brand"]},
            )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_kickoff_invalid_phone_letters(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(
                "/api/whatsapp/kickoff",
                json={"phone": "+34abc", "topics": ["brand"]},
            )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_kickoff_empty_topics(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(
                "/api/whatsapp/kickoff",
                json={"phone": TEST_PHONE, "topics": []},
            )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_kickoff_conflict_active(db_path, active_session):
    # Phone already has an active session → 409
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False), \
             patch("asyncio.to_thread", new_callable=AsyncMock, return_value=MagicMock(sid="SMtest")):
            resp = await client.post(
                "/api/whatsapp/kickoff",
                json={"phone": TEST_PHONE, "topics": ["x"]},
            )
    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# POST /api/whatsapp/sessions/{id}/nudge
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_nudge_window_open(db_path, active_session):
    # Touch inbound to open the 24h window
    async with await WASessionRepository.open(db_path) as repo:
        await repo.touch_inbound(active_session)

    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post(f"/api/whatsapp/sessions/{active_session}/nudge")

    assert resp.status_code == 409
    assert resp.json()["detail"]["reason"] == "window_open"


@pytest.mark.asyncio
async def test_nudge_quiet_hours(db_path, active_session):
    # Expire the messaging window so we get past the window_open check
    past = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            "UPDATE wa_sessions SET window_expires_at = ? WHERE interview_id = ?",
            (past, active_session),
        )
        await conn.commit()

    app, env = _build_app(db_path)
    with patch("src.api.whatsapp_routes.in_quiet_hours", return_value=True):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            with patch.dict(os.environ, env, clear=False):
                resp = await client.post(f"/api/whatsapp/sessions/{active_session}/nudge")

    assert resp.status_code == 409
    assert resp.json()["detail"]["reason"] == "quiet_hours"


@pytest.mark.asyncio
async def test_nudge_sends_template(db_path, active_session):
    # Expire the window; daytime (no quiet hours) → 200
    past = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            "UPDATE wa_sessions SET window_expires_at = ? WHERE interview_id = ?",
            (past, active_session),
        )
        await conn.commit()

    app, env = _build_app(db_path)
    mock_msg = MagicMock()
    mock_msg.sid = "SMnudge123"

    with patch("src.api.whatsapp_routes.in_quiet_hours", return_value=False), \
         patch("src.channels.whatsapp.sender.in_quiet_hours", return_value=False):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            with patch.dict(os.environ, env, clear=False), \
                 patch("asyncio.to_thread", new_callable=AsyncMock, return_value=mock_msg):
                resp = await client.post(f"/api/whatsapp/sessions/{active_session}/nudge")

    assert resp.status_code == 200
    assert resp.json()["status"] == "nudge_sent"


@pytest.mark.asyncio
async def test_nudge_not_found(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.post("/api/whatsapp/sessions/wa_nonexistent/nudge")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /api/whatsapp/sessions/{id}
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_session_not_found(db_path):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get("/api/whatsapp/sessions/wa_doesnotexist")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_session_detail(db_path, active_session):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get(f"/api/whatsapp/sessions/{active_session}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["interview_id"] == active_session
    assert data["phone_masked"] == "+34···061"
    assert data["status"] == "active"
    assert "transcript" in data
    assert "report_available" in data
    assert "topic_coverage" in data
    assert data["report_available"] is False


# ---------------------------------------------------------------------------
# GET /api/whatsapp/sessions/{id}/report
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_report_not_found(db_path, active_session):
    app, env = _build_app(db_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get(f"/api/whatsapp/sessions/{active_session}/report")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_get_report_returns_markdown(db_path, active_session, tmp_path):
    # Write a fake report file
    db_dir = tmp_path
    report_dir = db_dir / "reports"
    report_dir.mkdir()
    (report_dir / f"{active_session}.md").write_text("# Interview Report\n\nAll good.")

    app, env = _build_app(db_path, {"CHECKPOINT_DB_PATH": str(tmp_path / "test_40d.sqlite")})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch.dict(os.environ, env, clear=False):
            resp = await client.get(f"/api/whatsapp/sessions/{active_session}/report")
    assert resp.status_code == 200
    assert "Interview Report" in resp.text
