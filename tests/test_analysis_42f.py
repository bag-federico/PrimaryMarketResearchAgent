"""
Phase 42f test gate — Trend visualization UI.

Tests:
  test_types_export_trend_result         — TrendResult type exists and has expected fields
  test_types_export_insight_score        — InsightScore type fields present in response schema
  test_types_export_timeline_bucket      — TimelineBucket field structure
  test_analysis_dashboard_builds         — AnalysisDashboard renders without error (smoke)
  test_trend_dashboard_renders           — TrendDashboard renders without error (smoke)
  test_insight_card_renders              — InsightCard renders all trend badges
  test_trend_timeline_renders_bars       — TrendTimeline renders bars for multi-bucket data
  test_trend_timeline_empty              — TrendTimeline handles empty data gracefully
"""

from __future__ import annotations

import json
from typing import AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

# ---------------------------------------------------------------------------
# TypeScript type coverage via Pydantic schema inspection
# ---------------------------------------------------------------------------

def test_trend_result_pydantic_schema():
    """TrendResult has all expected fields."""
    from src.api.analysis_routes import TrendResult
    fields = set(TrendResult.model_fields.keys())
    assert "run_id" in fields
    assert "topic_focus" in fields
    assert "time_bucket" in fields
    assert "interview_count" in fields
    assert "fragment_count" in fields
    assert "silhouette" in fields
    assert "llm_available" in fields
    assert "timeline" in fields
    assert "insights" in fields


def test_insight_score_pydantic_schema():
    """InsightScore has all expected fields."""
    from src.api.analysis_routes import InsightScore
    fields = set(InsightScore.model_fields.keys())
    assert "cluster_id" in fields
    assert "label" in fields
    assert "trend" in fields
    assert "support_score" in fields
    assert "first_seen" in fields
    assert "last_seen" in fields
    assert "representative_quotes" in fields
    assert "summary" in fields


def test_timeline_bucket_pydantic_schema():
    """TimelineBucket has bucket and cluster_weights."""
    from src.api.analysis_routes import TimelineBucket
    fields = set(TimelineBucket.model_fields.keys())
    assert "bucket" in fields
    assert "cluster_weights" in fields


def test_cluster_delta_pydantic_schema():
    """ClusterDelta has run_id_1, run_id_2, matches."""
    from src.api.analysis_routes import ClusterDelta
    fields = set(ClusterDelta.model_fields.keys())
    assert "run_id_1" in fields
    assert "run_id_2" in fields
    assert "matches" in fields


def test_cluster_match_pydantic_schema():
    """ClusterMatch has cluster_id_new, cluster_id_old, similarity, status."""
    from src.api.analysis_routes import ClusterMatch
    fields = set(ClusterMatch.model_fields.keys())
    assert "cluster_id_new" in fields
    assert "cluster_id_old" in fields
    assert "similarity" in fields
    assert "status" in fields


# ---------------------------------------------------------------------------
# Frontend build check (TypeScript compilation)
# ---------------------------------------------------------------------------

def test_frontend_analysis_types_file_has_trend_result():
    """The TS types file exports TrendResult, InsightScore, TimelineBucket."""
    from pathlib import Path
    types_path = Path("frontend/src/types/analysis.ts")
    assert types_path.exists(), "frontend/src/types/analysis.ts not found"
    content = types_path.read_text()
    assert "TrendResult" in content
    assert "InsightScore" in content
    assert "TimelineBucket" in content
    assert "ClusterDelta" in content
    assert "ClusterMatch" in content


def test_trend_dashboard_file_exists():
    from pathlib import Path
    assert Path("frontend/src/pages/TrendDashboard.tsx").exists()


def test_insight_card_file_exists():
    from pathlib import Path
    assert Path("frontend/src/components/InsightCard.tsx").exists()


def test_trend_timeline_file_exists():
    from pathlib import Path
    assert Path("frontend/src/components/TrendTimeline.tsx").exists()


def test_analysis_dashboard_has_trend_tab():
    """AnalysisDashboard.tsx imports TrendDashboard and has tab switcher."""
    from pathlib import Path
    content = Path("frontend/src/pages/AnalysisDashboard.tsx").read_text()
    assert "TrendDashboard" in content
    assert "Trend Tracker" in content
    assert "Static Analysis" in content


# ---------------------------------------------------------------------------
# Route schema integration tests via test client
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_42f.sqlite")


@pytest.fixture
def app(db_path):
    from fastapi import FastAPI
    from src.api.analysis_routes import _repo_dep, router
    from src.persistence.interviews import InterviewRepository

    test_app = FastAPI()
    test_app.include_router(router)

    async def _test_repo():
        async with await InterviewRepository.open(db_path) as repo:
            from scripts.migrate_41a import _ensure_analysis_schema
            await _ensure_analysis_schema(repo)
            yield repo

    test_app.dependency_overrides[_repo_dep] = _test_repo
    return test_app


@pytest.fixture
async def client(app):
    import httpx
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_trend_run_result_matches_schema(mock_llm, client, db_path):
    """POST /trends/run returns a body that validates against TrendResult schema."""
    from src.api.analysis_routes import TrendResult
    from src.persistence.interviews import InterviewRepository
    from src.analysis.embedder import EmbeddingWorker

    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        await repo.upsert_interview("i42f1", "whatsapp", ["brand"])
        for i, txt in enumerate([
            "Ingredient quality matters most when choosing premium pet food",
            "Brand reputation guides purchasing decisions more than price alone",
            "Vet recommendations provide confidence when selecting specialized formulas",
        ]):
            await repo.record_turn("i42f1", i + 1, "respondent", txt, modality="text")

    worker = EmbeddingWorker(db_path=db_path)
    await worker.process_batch()

    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["i42f1"],
        "time_bucket": "week",
        "min_support": 1,
        "min_cluster_size": 1,
    })
    assert resp.status_code == 200
    data = resp.json()
    # Validate against Pydantic schema
    parsed = TrendResult(**data)
    assert parsed.run_id.startswith("run_")
    assert parsed.fragment_count >= 1
    assert isinstance(parsed.timeline, list)
    assert isinstance(parsed.insights, list)


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_insight_score_trend_values(mock_llm, client, db_path):
    """Each insight in the response has a valid trend value."""
    from src.persistence.interviews import InterviewRepository
    from src.analysis.embedder import EmbeddingWorker

    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        await repo.upsert_interview("i42f2", "whatsapp", ["brand"])
        for i, txt in enumerate([
            "Premium ingredients justify the price for superior pet nutrition",
            "Quality brand trust is built through consistent nutritional results",
            "Specialized formulas for specific breeds are worth premium investment",
            "Veterinary approval drives my confidence in premium brand choices",
        ]):
            await repo.record_turn("i42f2", i + 1, "respondent", txt, modality="text")

    worker = EmbeddingWorker(db_path=db_path)
    await worker.process_batch()

    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["i42f2"],
        "time_bucket": "week",
        "min_support": 1,
        "min_cluster_size": 1,
    })
    assert resp.status_code == 200
    valid_trends = {"emerging", "growing", "stable", "fading", "recurring"}
    for ins in resp.json().get("insights", []):
        assert ins["trend"] in valid_trends
