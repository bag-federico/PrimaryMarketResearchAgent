"""
Phase 41f test gate — Analysis tab UI (backend integration).

Frontend rendering cannot be tested in pytest, so these tests verify:
  - The analysis routes are correctly mounted and reachable in the full app
  - The /analysis path is defined in the frontend router (static check)
  - The ResearcherNav exports the correct tabs (static check)
  - The full server starts with all analysis routes registered

Tests:
  test_analysis_routes_registered       — /api/analysis/* routes present in app
  test_list_interviews_via_full_app     — GET /api/analysis/interviews returns 200
  test_list_topics_via_full_app         — GET /api/analysis/topics returns 200
  test_run_analysis_via_full_app        — POST /api/analysis/run returns 200 (mocked LLM)
  test_frontend_analysis_route_defined  — /analysis route in App.tsx
  test_researcher_nav_has_analysis_tab  — ResearcherNav.tsx contains analysis tab
"""

from __future__ import annotations

import os
import uuid
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from src.persistence.interviews import InterviewRepository


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_41f.sqlite")


def _full_app(db_path: str):
    """Build the full production FastAPI app with all routers."""
    # Don't use patch.dict here — the context would expire before HTTP requests run.
    # Instead, callers set env vars directly and reset afterwards.
    os.environ["CHECKPOINT_DB_PATH"] = db_path
    os.environ["TWILIO_SIGNATURE_VALIDATION"] = "off"
    os.environ["WHATSAPP_CHANNEL_ENABLED"] = "false"
    os.environ["WHATSAPP_MODE"] = "echo"
    from src.api.server import create_app
    return create_app()


# ---------------------------------------------------------------------------
# Route registration
# ---------------------------------------------------------------------------

def test_analysis_routes_registered():
    """All /api/analysis/* routes appear in the app."""
    import os
    with patch.dict(os.environ, {
        "WHATSAPP_CHANNEL_ENABLED": "false",
        "WHATSAPP_MODE": "echo",
        "TWILIO_SIGNATURE_VALIDATION": "off",
    }):
        from src.api.server import create_app
        app = create_app()
    paths = {r.path for r in app.routes}
    assert "/api/analysis/interviews" in paths
    assert "/api/analysis/topics" in paths
    assert "/api/analysis/run" in paths


# ---------------------------------------------------------------------------
# HTTP integration via full app
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_interviews_via_full_app(db_path):
    app = _full_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/interviews")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_list_topics_via_full_app(db_path):
    async with await InterviewRepository.open(db_path) as repo:
        iid = f"test_{uuid.uuid4().hex[:8]}"
        await repo.upsert_interview(iid, "voice", ["brand"])
        await repo.record_turn(iid, 1, "respondent", "I love it", topic="brand")

    app = _full_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/topics")
    assert resp.status_code == 200
    assert "brand" in resp.json()["topics"]


@pytest.mark.asyncio
async def test_run_analysis_via_full_app(db_path):
    """Full-app analysis run uses fragment-based clustering (Phase 42a+)."""
    from unittest.mock import AsyncMock, patch
    iid = f"test_{uuid.uuid4().hex[:8]}"
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "voice", ["brand"])
        # Use ≥5 words to pass quality gate → creates fragments
        for i in range(3):
            await repo.record_turn(
                iid, i + 1, "respondent",
                f"I really value the brand quality and trust.", topic="brand"
            )

    app = _full_app(db_path)
    with patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False), \
         patch("src.analysis.summarizer.summarize_cluster", new_callable=AsyncMock, return_value="Cluster summary."), \
         patch("src.analysis.summarizer.label_cluster", new_callable=AsyncMock, return_value="Label"), \
         patch("src.analysis.summarizer.summarize_overall", new_callable=AsyncMock, return_value="Overall summary."):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/analysis/run",
                json={"interview_ids": [iid], "topic_focus": "brand"},
            )
    assert resp.status_code == 200
    data = resp.json()
    assert data["topic_focus"] == "brand"
    assert data["turn_count"] >= 1  # fragment count (≥1 quality-passing fragment)
    assert "executive_summary" in data
    assert "clusters" in data


# ---------------------------------------------------------------------------
# Static frontend checks
# ---------------------------------------------------------------------------

def test_frontend_analysis_route_defined():
    """App.tsx contains the /analysis route."""
    app_tsx = open("frontend/src/App.tsx").read()
    assert '/analysis' in app_tsx
    assert 'AnalysisDashboard' in app_tsx


def test_researcher_nav_has_analysis_tab():
    """ResearcherNav.tsx exports the 📊 Analysis tab."""
    nav_tsx = open("frontend/src/components/ResearcherNav.tsx").read()
    assert 'Analysis' in nav_tsx
    assert '/analysis' in nav_tsx


def test_analysis_dashboard_exists():
    """AnalysisDashboard.tsx file exists with required components."""
    content = open("frontend/src/pages/AnalysisDashboard.tsx").read()
    assert 'AnalysisQueryBuilder' in content
    assert 'ClusterCard' in content
    assert 'executive_summary' in content


def test_cluster_card_exists():
    """ClusterCard.tsx has representative_quotes rendering."""
    content = open("frontend/src/components/ClusterCard.tsx").read()
    assert 'representative_quotes' in content
    assert 'summary' in content
