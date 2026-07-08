"""
Phase 42b test gate — Persist analysis runs.

Tests:
  test_save_and_retrieve_run             — analysis_runs round-trip
  test_save_and_retrieve_clusters        — analysis_clusters round-trip, centroid deserialises
  test_unique_constraint_run_cluster     — duplicate (run_id, cluster_id) → replaces
  test_save_and_retrieve_assignments     — fragment_cluster_assignments round-trip
  test_assignment_fringe_flag            — is_fringe=True when distance > 0.45
  test_cluster_fragments_returns_centroid — cluster_fragments returns Cluster with non-zero centroid
  test_cluster_fragments_silhouette_score — returns score alongside clusters
  test_assign_fragments_to_run           — nearest-centroid assignment correct
  test_assign_skips_unembedded           — fragments with no embedding skipped
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.analysis.clustering import cluster_fragments, assign_fragments_to_run
from src.analysis.embedder import blob_to_vector, _encode_texts
from src.persistence.interviews import InterviewRepository


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_42b.sqlite")


@pytest.fixture
async def repo(db_path):
    from scripts.migrate_41a import _ensure_analysis_schema
    async with await InterviewRepository.open(db_path) as r:
        await _ensure_analysis_schema(r)
        yield r


def _make_blob(v: np.ndarray) -> bytes:
    norm = np.linalg.norm(v)
    return (v / (norm + 1e-9)).astype("float32").tobytes()


# ---------------------------------------------------------------------------
# Repository tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_save_and_retrieve_run(repo):
    await repo.save_analysis_run(
        run_id="run_abc1",
        topic_focus="premium pricing",
        interview_ids=["ia1", "ia2", "ia3"],
        k=3,
        silhouette=0.37,
        fragment_count=24,
        llm_available=True,
    )
    run = await repo.get_analysis_run("run_abc1")
    assert run is not None
    assert run["run_id"] == "run_abc1"
    assert run["topic_focus"] == "premium pricing"
    assert run["interview_ids"] == ["ia1", "ia2", "ia3"]
    assert run["k"] == 3
    assert abs(run["silhouette"] - 0.37) < 0.001
    assert run["fragment_count"] == 24
    assert run["llm_available"] is True


@pytest.mark.asyncio
async def test_get_nonexistent_run_returns_none(repo):
    result = await repo.get_analysis_run("run_does_not_exist")
    assert result is None


@pytest.mark.asyncio
async def test_save_and_retrieve_clusters(repo):
    centroid = np.random.randn(384).astype("float32")
    centroid /= np.linalg.norm(centroid)
    blob = centroid.tobytes()

    await repo.save_analysis_run("run_c1", "brand", ["ia1"], 2, 0.4, 10)
    await repo.save_analysis_cluster("run_c1", 0, "Price-sensitive", "Summary A.", blob, 5)
    await repo.save_analysis_cluster("run_c1", 1, "Quality-first", "Summary B.", blob, 3)

    clusters = await repo.get_analysis_clusters("run_c1")
    assert len(clusters) == 2
    assert clusters[0]["label"] == "Price-sensitive"
    # Centroid deserialises correctly
    vec = blob_to_vector(clusters[0]["centroid"])
    assert vec.shape == (384,)
    assert abs(np.linalg.norm(vec) - 1.0) < 0.01


@pytest.mark.asyncio
async def test_unique_constraint_cluster_replaced(repo):
    """Saving same (run_id, cluster_id) twice replaces the row."""
    blob = np.zeros(384, dtype="float32").tobytes()
    await repo.save_analysis_run("run_uq", "brand", ["ia1"], 1, 0.3, 5)
    await repo.save_analysis_cluster("run_uq", 0, "Label A", "Sum A", blob, 3)
    await repo.save_analysis_cluster("run_uq", 0, "Label B", "Sum B", blob, 4)
    clusters = await repo.get_analysis_clusters("run_uq")
    assert len(clusters) == 1
    assert clusters[0]["label"] == "Label B"


@pytest.mark.asyncio
async def test_save_and_retrieve_assignments(repo):
    blob = np.zeros(384, dtype="float32").tobytes()
    await repo.save_analysis_run("run_asgn", "brand", ["ia1"], 2, 0.35, 8)
    await repo.save_analysis_cluster("run_asgn", 0, "C0", "", blob, 4)
    await repo.save_analysis_cluster("run_asgn", 1, "C1", "", blob, 4)

    assignments = [
        {"fragment_id": 1, "cluster_id": 0, "distance": 0.12, "is_fringe": False},
        {"fragment_id": 2, "cluster_id": 1, "distance": 0.22, "is_fringe": False},
        {"fragment_id": 3, "cluster_id": 0, "distance": 0.50, "is_fringe": True},
    ]
    await repo.save_fragment_assignments("run_asgn", assignments)
    retrieved = await repo.get_assignments_for_run("run_asgn")
    assert len(retrieved) == 3
    fringe = [a for a in retrieved if a["is_fringe"]]
    assert len(fringe) == 1
    assert fringe[0]["fragment_id"] == 3


# ---------------------------------------------------------------------------
# Clustering algorithm tests
# ---------------------------------------------------------------------------

def test_cluster_fragments_returns_centroid():
    """cluster_fragments returns Cluster objects with non-zero centroid blobs."""
    texts = [
        "I buy premium food for quality ingredients",
        "Premium price justified by nutritional value",
        "Always check ingredients before buying food",
        "Vet recommends specialized nutritional formulas",
        "Brand reputation matters more than price",
        "Trust comes from consistent ingredient quality",
    ]
    blobs = _encode_texts(texts)
    ids = list(range(len(texts)))
    clusters, score = cluster_fragments(ids, texts, blobs, min_cluster_size=2)
    assert len(clusters) >= 1
    for c in clusters:
        assert len(c.centroid) > 0
        vec = blob_to_vector(c.centroid)
        assert vec.shape == (384,)


def test_cluster_fragments_returns_silhouette_score():
    """cluster_fragments returns a silhouette score alongside clusters."""
    texts = ["quality matters a lot", "price sensitive buyer here"] * 3
    blobs = _encode_texts(texts)
    ids = list(range(len(texts)))
    clusters, score = cluster_fragments(ids, texts, blobs)
    assert isinstance(score, float)
    assert score >= 0.0


def test_cluster_fragments_single_when_too_few():
    """Fewer than 2 embedded fragments → single cluster."""
    clusters, score = cluster_fragments([1], ["One response only"], [None])
    assert len(clusters) == 1
    assert score == 0.0


# ---------------------------------------------------------------------------
# Assignment algorithm tests
# ---------------------------------------------------------------------------

def test_assign_fragments_to_run_correct_cluster():
    """Fragments are assigned to the nearest centroid."""
    # Two synthetic cluster centroids: A = all 1s direction, B = all -1s direction
    vec_a = np.ones(384, dtype="float32")
    vec_a /= np.linalg.norm(vec_a)
    vec_b = -vec_a.copy()

    clusters = [
        {"cluster_id": 0, "centroid": vec_a.tobytes()},
        {"cluster_id": 1, "centroid": vec_b.tobytes()},
    ]

    # Fragment closer to A
    frag_near_a = (vec_a * 0.9 + np.random.randn(384).astype("float32") * 0.1)
    frag_near_a /= np.linalg.norm(frag_near_a)
    # Fragment closer to B
    frag_near_b = (vec_b * 0.9 + np.random.randn(384).astype("float32") * 0.1)
    frag_near_b /= np.linalg.norm(frag_near_b)

    assignments = assign_fragments_to_run(
        fragment_ids=[10, 20],
        embeddings=[frag_near_a.tobytes(), frag_near_b.tobytes()],
        clusters=clusters,
    )
    assert len(assignments) == 2
    a10 = next(a for a in assignments if a["fragment_id"] == 10)
    a20 = next(a for a in assignments if a["fragment_id"] == 20)
    assert a10["cluster_id"] == 0
    assert a20["cluster_id"] == 1


def test_assign_fragments_skips_unembedded():
    """Fragments without embeddings are silently skipped."""
    vec = np.ones(384, dtype="float32")
    vec /= np.linalg.norm(vec)
    clusters = [{"cluster_id": 0, "centroid": vec.tobytes()}]
    assignments = assign_fragments_to_run(
        fragment_ids=[1, 2],
        embeddings=[vec.tobytes(), None],
        clusters=clusters,
    )
    assert len(assignments) == 1
    assert assignments[0]["fragment_id"] == 1


def test_assign_fringe_flag_set():
    """Fragments with distance > 0.45 are marked is_fringe=True."""
    centroid = np.ones(384, dtype="float32")
    centroid /= np.linalg.norm(centroid)
    # Fragment pointing in the opposite direction → distance ≈ 2.0
    fringe_vec = -centroid.copy()

    clusters = [{"cluster_id": 0, "centroid": centroid.tobytes()}]
    assignments = assign_fragments_to_run(
        fragment_ids=[99],
        embeddings=[fringe_vec.tobytes()],
        clusters=clusters,
    )
    assert len(assignments) == 1
    assert assignments[0]["is_fringe"] is True
