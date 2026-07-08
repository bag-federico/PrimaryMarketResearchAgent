"""
Phase 42e test gate — Trend API endpoints.

Tests:
  test_trends_run_blank_topic             — 422 on blank topic_focus
  test_trends_run_unknown_interviews      — 404 on unknown interview_ids
  test_trends_run_no_fragments            — 200 with empty timeline when no fragments
  test_trends_run_success                 — 200 with timeline + insights for embedded data
  test_get_trend_result_not_found         — 404 when run_id unknown
  test_get_trend_result_success           — 200 with run metadata + clusters
  test_get_timeline_endpoint              — 200 timeline buckets for existing run
  test_compare_runs_missing_ids           — 422 when run_id_1/2 missing
  test_compare_runs_unknown_run           — 404 when run not found
  test_compare_runs_success               — 200 with cluster matches
"""

from __future__ import annotations

from typing import AsyncIterator
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi import FastAPI

from src.persistence.interviews import InterviewRepository
from src.api.analysis_routes import _repo_dep, router


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_42e.sqlite")


@pytest.fixture
def app(db_path):
    test_app = FastAPI()
    test_app.include_router(router)

    async def _test_repo() -> AsyncIterator:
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


async def _seed_interview(db_path: str, iid: str, contents: list[str], ts: str | None = None) -> None:
    """Insert an interview with embedded respondent fragments."""
    from src.analysis.embedder import EmbeddingWorker
    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        await repo.upsert_interview(iid, "whatsapp", ["brand"])
        if ts:
            await repo._conn.execute(
                "UPDATE interviews SET created_at = ? WHERE interview_id = ?", (ts, iid)
            )
            await repo._conn.commit()
        for i, content in enumerate(contents):
            await repo.record_turn(iid, i + 1, "respondent", content, modality="text")
    worker = EmbeddingWorker(db_path=db_path)
    await worker.process_batch()


# ---------------------------------------------------------------------------
# POST /api/analysis/trends/run
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_trends_run_blank_topic(client):
    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "  ",
        "interview_ids": ["ia1"],
    })
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_trends_run_unknown_interviews(client):
    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["ia_unknown"],
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_trends_run_no_fragments(mock_llm, client, db_path):
    """When interview exists but has no fragments, return empty timeline."""
    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        await repo.upsert_interview("ia_empty", "whatsapp", ["brand"])

    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["ia_empty"],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["fragment_count"] == 0
    assert data["timeline"] == []
    assert data["insights"] == []


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_trends_run_success(mock_llm, client, db_path):
    """Full trend run with embedded fragments returns timeline and insights."""
    await _seed_interview(db_path, "ia_t1", [
        "I always choose based on ingredient quality and brand reputation",
        "Premium price is justified when nutritional value is proven",
        "Vet recommendation is my primary guide when buying pet food",
        "Brand trust comes from consistent quality over multiple purchases",
        "Specialty formulas for large breeds are worth the extra cost",
    ])

    resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["ia_t1"],
        "min_cluster_size": 1,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "run_id" in data
    assert data["run_id"].startswith("run_")
    assert data["fragment_count"] >= 1
    assert isinstance(data["timeline"], list)
    assert isinstance(data["insights"], list)
    assert isinstance(data["silhouette"], float)


# ---------------------------------------------------------------------------
# GET /api/analysis/trends/{run_id}
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_trend_result_not_found(client):
    resp = await client.get("/api/analysis/trends/run_unknown_xyz")
    assert resp.status_code == 404


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_get_trend_result_success(mock_llm, client, db_path):
    await _seed_interview(db_path, "ia_get", [
        "Quality ingredients justify the premium price point for pet food",
        "My vet recommends specialized nutrition for my dog's specific needs",
        "Brand trust is built through consistent product quality and results",
    ])
    run_resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["ia_get"],
        "min_cluster_size": 1,
    })
    run_id = run_resp.json()["run_id"]

    get_resp = await client.get(f"/api/analysis/trends/{run_id}")
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["run_id"] == run_id
    assert "clusters" in data


# ---------------------------------------------------------------------------
# GET /api/analysis/trends/{run_id}/timeline
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_get_timeline_endpoint(mock_llm, client, db_path):
    await _seed_interview(db_path, "ia_tl", [
        "Ingredient quality drives my pet food purchasing decisions strongly",
        "Premium brands are worth the cost when formulas are vet-approved",
    ])
    run_resp = await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand",
        "interview_ids": ["ia_tl"],
        "min_cluster_size": 1,
    })
    run_id = run_resp.json()["run_id"]

    tl_resp = await client.get(f"/api/analysis/trends/{run_id}/timeline", params={"bucket": "week"})
    assert tl_resp.status_code == 200
    data = tl_resp.json()
    assert data["run_id"] == run_id
    assert "timeline" in data


@pytest.mark.asyncio
async def test_get_timeline_unknown_run(client):
    resp = await client.get("/api/analysis/trends/run_no_such/timeline")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /api/analysis/trends/compare
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_compare_runs_missing_ids(client):
    resp = await client.post("/api/analysis/trends/compare", json={"run_id_1": "x"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_compare_runs_unknown_run(client):
    resp = await client.post("/api/analysis/trends/compare", json={
        "run_id_1": "run_unknown1",
        "run_id_2": "run_unknown2",
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_compare_runs_success(mock_llm, client, db_path):
    await _seed_interview(db_path, "ia_cmp1", [
        "Premium ingredients justify the price for nutritional value",
        "Brand reputation guides my choice more than price alone",
        "Vet-recommended formulas give me confidence in brand quality",
    ])
    await _seed_interview(db_path, "ia_cmp2", [
        "Quality and brand trust are my main purchasing criteria",
        "Specialized nutrition formulas are worth the premium price",
        "I rely on vet advice when selecting high-quality pet food",
    ])

    r1 = (await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand", "interview_ids": ["ia_cmp1"], "min_cluster_size": 1,
    })).json()["run_id"]

    r2 = (await client.post("/api/analysis/trends/run", json={
        "topic_focus": "brand", "interview_ids": ["ia_cmp2"], "min_cluster_size": 1,
    })).json()["run_id"]

    cmp_resp = await client.post("/api/analysis/trends/compare", json={
        "run_id_1": r1, "run_id_2": r2,
    })
    assert cmp_resp.status_code == 200
    data = cmp_resp.json()
    assert data["run_id_1"] == r1
    assert data["run_id_2"] == r2
    assert isinstance(data["matches"], list)
    for m in data["matches"]:
        assert m["status"] in ("new", "stable", "drifting")
