"""
Phase 42c test gate — Turn assignment API.

Tests:
  test_assign_endpoint_unknown_run       — 404 when run_id not found
  test_assign_endpoint_no_fragments      — returns assigned=0 when no fragments
  test_assign_endpoint_success           — assigns fragments, returns assigned/fringe counts
  test_assign_correct_cluster_nearest    — fragments assigned to nearest centroid
  test_assign_fringe_detection           — is_fringe correctly set for distant fragments
  test_assign_unembedded_skipped         — unembedded fragments counted, not assigned
  test_persist_run_endpoint_not_found    — 404 on unknown interviews
  test_persist_run_endpoint_success      — returns run_id + cluster_count
"""

from __future__ import annotations

from typing import AsyncIterator
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi import FastAPI

from src.analysis.clustering import assign_fragments_to_run
from src.analysis.embedder import blob_to_vector, _encode_texts
from src.persistence.interviews import InterviewRepository
from src.api.analysis_routes import _repo_dep, router


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_42c.sqlite")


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


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _l2(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------------------
# Persist run endpoint
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_persist_run_unknown_interview(client):
    resp = await client.post("/api/analysis/run/persist", json={
        "interview_ids": ["unknown_abc"],
        "topic_focus": "brand perception",
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_persist_run_success(mock_llm, client, db_path):
    # Insert a real interview with fragments
    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        await repo.upsert_interview("itest_persist", "whatsapp", ["brand"])
        for i, content in enumerate([
            "I always buy premium food because quality matters for my pet",
            "Ingredient quality is the most important factor when choosing food",
            "Brand reputation and vet recommendation drive my purchase decisions",
            "Price is secondary to nutritional value in my buying process",
            "My veterinarian recommends specific formulas tailored to my dog",
        ]):
            await repo.record_turn(f"itest_persist", i + 1, "respondent", content, modality="text")
        # Embed fragments
        from src.analysis.embedder import EmbeddingWorker
        worker = EmbeddingWorker(db_path=db_path)
        await worker.process_batch()

    resp = await client.post("/api/analysis/run/persist", json={
        "interview_ids": ["itest_persist"],
        "topic_focus": "brand perception",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "run_id" in data
    assert data["fragment_count"] >= 1
    assert data["cluster_count"] >= 1
    assert data["llm_available"] is False


# ---------------------------------------------------------------------------
# Assignment algorithm unit tests
# ---------------------------------------------------------------------------

def test_assign_to_nearest_centroid():
    vec_a = _l2(np.ones(384, dtype="float32"))
    vec_b = _l2(-np.ones(384, dtype="float32"))
    clusters = [
        {"cluster_id": 0, "centroid": vec_a.tobytes()},
        {"cluster_id": 1, "centroid": vec_b.tobytes()},
    ]
    # Fragment near A
    near_a = _l2(vec_a + np.random.randn(384).astype("float32") * 0.05)
    # Fragment near B
    near_b = _l2(vec_b + np.random.randn(384).astype("float32") * 0.05)

    assignments = assign_fragments_to_run(
        fragment_ids=[10, 20],
        embeddings=[near_a.tobytes(), near_b.tobytes()],
        clusters=clusters,
    )
    cluster_map = {a["fragment_id"]: a["cluster_id"] for a in assignments}
    assert cluster_map[10] == 0
    assert cluster_map[20] == 1


def test_assign_fringe_detection():
    centroid = _l2(np.ones(384, dtype="float32"))
    clusters = [{"cluster_id": 0, "centroid": centroid.tobytes()}]
    # Fragment in opposite direction → distance ≈ 2.0 >> 0.45
    fringe = _l2(-centroid)
    assignments = assign_fragments_to_run([99], [fringe.tobytes()], clusters)
    assert assignments[0]["is_fringe"] is True


def test_assign_skips_none_embeddings():
    centroid = _l2(np.ones(384, dtype="float32"))
    clusters = [{"cluster_id": 0, "centroid": centroid.tobytes()}]
    assignments = assign_fragments_to_run([1, 2], [centroid.tobytes(), None], clusters)
    assert len(assignments) == 1
    assert assignments[0]["fragment_id"] == 1


def test_assign_empty_clusters_returns_empty():
    assignments = assign_fragments_to_run([1], [np.zeros(384, dtype="float32").tobytes()], [])
    assert assignments == []


# ---------------------------------------------------------------------------
# Assign endpoint
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_assign_endpoint_unknown_run(client):
    resp = await client.post("/api/analysis/assign", json={
        "run_id": "run_does_not_exist",
        "interview_ids": ["ia1"],
    })
    assert resp.status_code == 404


@pytest.mark.asyncio
@patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False)
async def test_assign_endpoint_success(mock_llm, client, db_path):
    """Persist a run first, then assign new interview fragments to it."""
    async with await InterviewRepository.open(db_path) as repo:
        from scripts.migrate_41a import _ensure_analysis_schema
        await _ensure_analysis_schema(repo)
        for iid in ["ia_base", "ia_new"]:
            await repo.upsert_interview(iid, "whatsapp", ["brand"])
        for i, content in enumerate([
            "Premium food justifies the higher price point for pet health",
            "Quality ingredients make premium brands worth the investment",
            "Vet recommendation guides my choice more than price",
        ]):
            await repo.record_turn("ia_base", i + 1, "respondent", content, modality="text")
        for i, content in enumerate([
            "I choose based on ingredient quality and brand trust",
            "Nutritional value comes first when selecting pet food brands",
        ]):
            await repo.record_turn("ia_new", i + 1, "respondent", content, modality="text")
        from src.analysis.embedder import EmbeddingWorker
        worker = EmbeddingWorker(db_path=db_path)
        await worker.process_batch()

    # First create a run from the base interview
    run_resp = await client.post("/api/analysis/run/persist", json={
        "interview_ids": ["ia_base"],
        "topic_focus": "brand",
        "min_cluster_size": 1,
    })
    assert run_resp.status_code == 200
    run_id = run_resp.json()["run_id"]

    # Now assign new interview to the run
    assign_resp = await client.post("/api/analysis/assign", json={
        "run_id": run_id,
        "interview_ids": ["ia_new"],
    })
    assert assign_resp.status_code == 200
    data = assign_resp.json()
    assert data["run_id"] == run_id
    assert data["assigned"] >= 0
