"""
Phase 41e test gate — Analysis backend API.

Tests cover clustering logic and API routes (LLM calls mocked).

Tests:
  test_cluster_turns_single_cluster    — < 2 valid turns → 1 cluster
  test_cluster_turns_two_clusters      — 4 turns split into 2 clusters
  test_cluster_turns_no_embeddings     — falls back to single cluster gracefully
  test_list_interviews_empty           — returns []
  test_list_interviews_returns_records — returns list of InterviewMeta
  test_list_interviews_channel_filter  — ?channel= filter applied
  test_list_topics                     — distinct topics returned
  test_run_analysis_empty_ids          — 422 on empty interview_ids
  test_run_analysis_blank_topic        — 422 on blank topic_focus
  test_run_analysis_not_found          — 404 on unknown interview_id
  test_run_analysis_no_turns           — 200 with empty clusters when no turns
  test_run_analysis_with_turns         — 200 with clusters from mocked LLM
  test_run_analysis_without_embeddings — runs with single cluster (no embeddings)
"""

from __future__ import annotations

import os
import uuid
from typing import AsyncIterator
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from src.analysis.embedder import _encode_texts
from src.analysis.clustering import cluster_turns, _single_cluster
from src.persistence.interviews import InterviewRepository
from src.api.analysis_routes import _repo_dep, router


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_41e.sqlite")


def _build_app(db_path: str):
    app = FastAPI()
    app.include_router(router)

    async def _test_repo() -> AsyncIterator:
        async with await InterviewRepository.open(db_path) as repo:
            yield repo

    app.dependency_overrides[_repo_dep] = _test_repo
    return app


# ---------------------------------------------------------------------------
# Clustering unit tests
# ---------------------------------------------------------------------------

def test_cluster_turns_single_cluster_too_few():
    result = cluster_turns(["Hello world"], [None], min_cluster_size=2)
    assert len(result) == 1
    assert result[0].cluster_id == 0


def test_cluster_turns_no_embeddings():
    result = cluster_turns(
        ["Answer A", "Answer B", "Answer C"],
        [None, None, None],
    )
    assert len(result) == 1
    assert "Answer A" in result[0].contents


def test_cluster_turns_with_embeddings():
    """Four semantically similar pairs → at most 2 clusters."""
    pricing_texts = [
        "The price is too high for what you get.",
        "I think it costs way more than comparable products.",
    ]
    quality_texts = [
        "The ingredient quality is excellent.",
        "I trust this brand because the ingredients are natural.",
    ]
    all_texts = pricing_texts + quality_texts
    blobs = _encode_texts(all_texts)

    result = cluster_turns(all_texts, blobs, min_cluster_size=2, max_clusters=4)
    # Should produce at most 2 clusters (one per semantic group)
    assert 1 <= len(result) <= 2
    total_members = sum(len(c.contents) for c in result)
    assert total_members == 4


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_interviews_empty(db_path):
    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/interviews")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_list_interviews_returns_records(db_path):
    async with await InterviewRepository.open(db_path) as repo:
        iid = f"test_{uuid.uuid4().hex[:8]}"
        await repo.upsert_interview(iid, "voice", ["brand", "pricing"])

    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/interviews")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["interview_id"] == iid
    assert "brand" in data[0]["target_topics"]


@pytest.mark.asyncio
async def test_list_interviews_channel_filter(db_path):
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(f"v_{uuid.uuid4().hex[:6]}", "voice", [])
        await repo.upsert_interview(f"w_{uuid.uuid4().hex[:6]}", "whatsapp", [])

    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/interviews?channel=voice")
    assert resp.status_code == 200
    channels = {r["channel"] for r in resp.json()}
    assert channels == {"voice"}


@pytest.mark.asyncio
async def test_list_topics(db_path):
    async with await InterviewRepository.open(db_path) as repo:
        iid = f"test_{uuid.uuid4().hex[:8]}"
        await repo.upsert_interview(iid, "voice", [])
        await repo.record_turn(iid, 1, "respondent", "A", topic="brand")
        await repo.record_turn(iid, 3, "respondent", "B", topic="pricing")

    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/analysis/topics")
    assert resp.status_code == 200
    topics = resp.json()["topics"]
    assert "brand" in topics
    assert "pricing" in topics


@pytest.mark.asyncio
async def test_run_analysis_empty_ids(db_path):
    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/analysis/run",
            json={"interview_ids": [], "topic_focus": "brand"},
        )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_run_analysis_blank_topic(db_path):
    """Blank topic is now normalized to 'All topics' — returns 404 (unknown interview) not 422."""
    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/analysis/run",
            json={"interview_ids": ["wa_nonexistent_blank"], "topic_focus": "   "},
        )
    # Blank topic is normalized to "All topics" (not a validation error);
    # the interview_id simply doesn't exist → 404
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_run_analysis_not_found(db_path):
    app = _build_app(db_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/analysis/run",
            json={"interview_ids": ["wa_nonexistent"], "topic_focus": "brand"},
        )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_run_analysis_no_turns(db_path):
    async with await InterviewRepository.open(db_path) as repo:
        iid = f"test_{uuid.uuid4().hex[:8]}"
        await repo.upsert_interview(iid, "voice", [])

    app = _build_app(db_path)
    with patch("src.analysis.summarizer.summarize_cluster", new_callable=AsyncMock, return_value=""), \
         patch("src.analysis.summarizer.summarize_overall", new_callable=AsyncMock, return_value=""):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/analysis/run",
                json={"interview_ids": [iid], "topic_focus": "brand"},
            )
    assert resp.status_code == 200
    data = resp.json()
    assert data["turn_count"] == 0
    assert data["clusters"] == []


@pytest.mark.asyncio
async def test_run_analysis_with_turns_mocked_llm(db_path):
    """Full analysis run with fragments; LLM summarizer and llm_available mocked."""
    from src.analysis.embedder import EmbeddingWorker
    iid = f"test_{uuid.uuid4().hex[:8]}"
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "voice", ["brand"])
        # Use content ≥5 words so quality gate passes and fragments are created
        for i, text in enumerate([
            "I really enjoy this premium brand quality.",
            "This brand has great trustworthiness and reputation.",
            "The price feels reasonable for the quality received.",
            "Pricing is fair for what you get from them.",
        ], start=1):
            await repo.record_turn(iid, i * 2 - 1, "respondent", text, topic="brand")

    # Embed the fragments (replaces the old turn-level embedding)
    worker = EmbeddingWorker(db_path=db_path)
    await worker.process_batch()

    app = _build_app(db_path)
    with patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=True), \
         patch("src.analysis.summarizer.summarize_cluster", new_callable=AsyncMock, return_value="Cluster summary."), \
         patch("src.analysis.summarizer.label_cluster", new_callable=AsyncMock, return_value="Cluster Label"), \
         patch("src.analysis.summarizer.summarize_overall", new_callable=AsyncMock, return_value="Overall executive summary."):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/analysis/run",
                json={"interview_ids": [iid], "topic_focus": "brand", "min_cluster_size": 2},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["turn_count"] >= 1  # fragment count
    assert data["interview_count"] == 1
    assert data["executive_summary"] == "Overall executive summary."
    assert len(data["clusters"]) >= 1
    assert data["ran_with_embeddings"] is True
    for cluster in data["clusters"]:
        assert "representative_quotes" in cluster
        assert cluster["size"] >= 1


@pytest.mark.asyncio
async def test_run_analysis_without_embeddings_single_cluster(db_path):
    """When no embeddings exist, analysis returns a single cluster (fallback)."""
    iid = f"test_{uuid.uuid4().hex[:8]}"
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "voice", ["pricing"])
        # Enough words to pass quality gate → fragments created but not embedded
        for i in range(3):
            await repo.record_turn(
                iid, i + 1, "respondent",
                f"The pricing strategy seems very fair to me now.", topic="pricing"
            )

    app = _build_app(db_path)
    with patch("src.api.analysis_routes._check_llm_available", new_callable=AsyncMock, return_value=False), \
         patch("src.analysis.summarizer.summarize_cluster", new_callable=AsyncMock, return_value="Summary."), \
         patch("src.analysis.summarizer.label_cluster", new_callable=AsyncMock, return_value="Label"), \
         patch("src.analysis.summarizer.summarize_overall", new_callable=AsyncMock, return_value="Overall."):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/api/analysis/run",
                json={"interview_ids": [iid], "topic_focus": "pricing"},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["turn_count"] == 3   # 3 fragments
    assert len(data["clusters"]) == 1  # single cluster (no embeddings → fallback)
    assert data["ran_with_embeddings"] is False
