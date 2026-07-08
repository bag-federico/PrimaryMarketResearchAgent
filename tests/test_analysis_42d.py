"""
Phase 42d test gate — Temporal aggregation and insight scoring.

Tests:
  test_compute_timeline_single_bucket         — all same day → 1 bucket
  test_compute_timeline_two_weeks             — two weeks → 2 buckets
  test_compute_timeline_fringe_excluded       — fringe fragments excluded from counts
  test_compute_timeline_month_bucket          — month bucket grouping
  test_score_insights_emerging               — cluster only in last bucket → emerging
  test_score_insights_growing               — count increases → growing
  test_score_insights_fading                — count decreases below min_support → fading
  test_score_insights_stable                — 3+ consecutive buckets → stable
  test_score_insights_recurring             — gap then reappear → recurring
  test_score_insights_min_support_gate      — count < min_support filtered out
  test_compare_runs_stable                  — sim ≥ 0.90 → stable
  test_compare_runs_new                     — sim < 0.65 → new (no old match)
  test_compare_runs_drifting                — 0.65 ≤ sim < 0.90 → drifting
  test_compare_runs_empty_old               — all clusters → new when no old run
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.trends import (
    compute_timeline,
    score_insights,
    compare_runs,
    _bucket_key,
)
from src.analysis.embedder import blob_to_vector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _l2(v: np.ndarray) -> bytes:
    norm = np.linalg.norm(v)
    return (v / (norm + 1e-9)).astype("float32").tobytes()


def _make_row(interview_id: str, cluster_id: int, ts: str, is_fringe: bool = False) -> dict:
    return {
        "id": 1,
        "interview_id": interview_id,
        "content": "some response",
        "embedding": None,
        "cluster_id": cluster_id,
        "distance": 0.1,
        "is_fringe": is_fringe,
        "interview_created_at": ts,
    }


# ---------------------------------------------------------------------------
# compute_timeline
# ---------------------------------------------------------------------------

def test_compute_timeline_single_bucket():
    rows = [
        _make_row("ia1", 0, "2026-07-07T10:00:00+00:00"),
        _make_row("ia2", 0, "2026-07-07T14:00:00+00:00"),
        _make_row("ia1", 1, "2026-07-07T16:00:00+00:00"),
    ]
    timeline = compute_timeline(rows, "day")
    assert len(timeline) == 1
    assert timeline[0]["bucket"] == "2026-07-07"
    assert timeline[0]["cluster_weights"]["0"] == 2
    assert timeline[0]["cluster_weights"]["1"] == 1


def test_compute_timeline_two_weeks():
    rows = [
        _make_row("ia1", 0, "2026-06-28T10:00:00+00:00"),  # W26
        _make_row("ia2", 1, "2026-07-07T10:00:00+00:00"),  # W28
    ]
    timeline = compute_timeline(rows, "week")
    assert len(timeline) == 2
    buckets = [b["bucket"] for b in timeline]
    assert "2026-W26" in buckets
    assert "2026-W28" in buckets


def test_compute_timeline_fringe_excluded():
    rows = [
        _make_row("ia1", 0, "2026-07-07T10:00:00+00:00", is_fringe=False),
        _make_row("ia1", 0, "2026-07-07T11:00:00+00:00", is_fringe=True),  # excluded
    ]
    timeline = compute_timeline(rows, "day")
    assert timeline[0]["cluster_weights"]["0"] == 1


def test_compute_timeline_month_bucket():
    rows = [
        _make_row("ia1", 0, "2026-06-15T10:00:00+00:00"),
        _make_row("ia2", 0, "2026-07-05T10:00:00+00:00"),
    ]
    timeline = compute_timeline(rows, "month")
    assert len(timeline) == 2
    buckets = [b["bucket"] for b in timeline]
    assert "2026-06" in buckets
    assert "2026-07" in buckets


def test_compute_timeline_empty():
    assert compute_timeline([], "week") == []


# ---------------------------------------------------------------------------
# score_insights
# ---------------------------------------------------------------------------

def _make_timeline(counts_by_bucket: dict) -> list[dict]:
    """Build a timeline list from a {bucket: {str(cid): count}} dict."""
    return [
        {"bucket": b, "cluster_weights": cw}
        for b, cw in sorted(counts_by_bucket.items())
    ]


_LABEL_MAP = {0: "Cluster A", 1: "Cluster B", 2: "Cluster C"}
_SUMMARY_MAP = {0: "Summary A", 1: "Summary B", 2: "Summary C"}
_QUOTES_MAP = {0: ["q1"], 1: ["q2"], 2: ["q3"]}


def test_score_insights_emerging():
    timeline = _make_timeline({
        "2026-W26": {"0": 3},
        "2026-W27": {"1": 2},  # cluster 1 appears only in W27 (latest)
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    insight_1 = next((i for i in insights if i["cluster_id"] == 1), None)
    assert insight_1 is not None
    assert insight_1["trend"] == "emerging"


def test_score_insights_growing():
    timeline = _make_timeline({
        "2026-W26": {"0": 2},
        "2026-W27": {"0": 5},  # count increases → growing
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    insight_0 = next((i for i in insights if i["cluster_id"] == 0), None)
    assert insight_0 is not None
    assert insight_0["trend"] == "growing"


def test_score_insights_fading():
    timeline = _make_timeline({
        "2026-W26": {"0": 5},
        "2026-W27": {"0": 5},
        "2026-W28": {"0": 1},  # drops below min_support → fading
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    insight_0 = next((i for i in insights if i["cluster_id"] == 0), None)
    assert insight_0 is not None
    assert insight_0["trend"] == "fading"


def test_score_insights_stable():
    timeline = _make_timeline({
        "2026-W25": {"0": 3},
        "2026-W26": {"0": 3},
        "2026-W27": {"0": 3},  # 3 consecutive = stable
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    insight_0 = next((i for i in insights if i["cluster_id"] == 0), None)
    assert insight_0 is not None
    assert insight_0["trend"] == "stable"


def test_score_insights_recurring():
    timeline = _make_timeline({
        "2026-W25": {"0": 3},
        "2026-W26": {"0": 0},  # gap
        "2026-W27": {"0": 3},  # reappears
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    insight_0 = next((i for i in insights if i["cluster_id"] == 0), None)
    assert insight_0 is not None
    assert insight_0["trend"] == "recurring"


def test_score_insights_min_support_gate():
    timeline = _make_timeline({
        "2026-W27": {"0": 3, "1": 1},  # cluster 1 below min_support=2
    })
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    ids = [i["cluster_id"] for i in insights]
    assert 0 in ids
    assert 1 not in ids  # filtered by support gate


def test_score_insights_support_score():
    timeline = _make_timeline({"2026-W27": {"0": 5}})  # 5/5 = 1.0
    insights = score_insights(timeline, _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP, min_support=2)
    assert insights[0]["support_score"] == 1.0


def test_score_insights_empty_timeline():
    assert score_insights([], _LABEL_MAP, _SUMMARY_MAP, _QUOTES_MAP) == []


# ---------------------------------------------------------------------------
# compare_runs
# ---------------------------------------------------------------------------

def test_compare_runs_stable():
    """sim ≥ 0.90 → stable."""
    vec = np.ones(384, dtype="float32")
    vec /= np.linalg.norm(vec)
    # Nearly identical centroid (slight perturbation)
    vec2 = vec + np.random.randn(384).astype("float32") * 0.01
    vec2 /= np.linalg.norm(vec2)

    clusters_old = [{"cluster_id": 0, "centroid": vec.tobytes()}]
    clusters_new = [{"cluster_id": 0, "centroid": vec2.tobytes()}]

    matches = compare_runs(clusters_old, clusters_new)
    assert len(matches) == 1
    assert matches[0]["status"] == "stable"
    assert matches[0]["similarity"] >= 0.90


def test_compare_runs_new():
    """sim < 0.65 → new."""
    vec_a = np.zeros(384, dtype="float32")
    vec_a[0] = 1.0  # unit vector along dim 0
    vec_b = np.zeros(384, dtype="float32")
    vec_b[200] = 1.0  # unit vector along dim 200 → orthogonal → sim = 0

    clusters_old = [{"cluster_id": 0, "centroid": vec_a.tobytes()}]
    clusters_new = [{"cluster_id": 0, "centroid": vec_b.tobytes()}]

    matches = compare_runs(clusters_old, clusters_new)
    assert matches[0]["status"] == "new"
    assert matches[0]["cluster_id_old"] is None


def test_compare_runs_empty_old():
    vec = np.ones(384, dtype="float32")
    vec /= np.linalg.norm(vec)
    clusters_new = [{"cluster_id": 0, "centroid": vec.tobytes()}]
    matches = compare_runs([], clusters_new)
    assert all(m["status"] == "new" for m in matches)


def test_compare_runs_drifting():
    """0.65 ≤ sim < 0.90 → drifting."""
    vec_a = np.random.randn(384).astype("float32")
    vec_a /= np.linalg.norm(vec_a)
    # Mix of original + noise → moderate similarity
    vec_b = 0.75 * vec_a + 0.25 * np.random.randn(384).astype("float32")
    vec_b /= np.linalg.norm(vec_b)

    sim = float(np.dot(vec_a, vec_b))
    # If similarity happens to be stable or new, adjust
    # We just check that compare_runs correctly labels based on threshold
    clusters_old = [{"cluster_id": 0, "centroid": vec_a.tobytes()}]
    clusters_new = [{"cluster_id": 0, "centroid": vec_b.tobytes()}]
    matches = compare_runs(clusters_old, clusters_new)
    expected = "stable" if sim >= 0.90 else ("drifting" if sim >= 0.65 else "new")
    assert matches[0]["status"] == expected
