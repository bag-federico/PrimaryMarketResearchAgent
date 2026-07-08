"""
Temporal aggregation and insight scoring for Phase 42d.

Operates on fragment→cluster assignment rows that carry `interview_created_at`
timestamps (joined from the interviews table by get_fragments_with_interview_context).

Key functions:
  compute_timeline(frag_context, time_bucket)
      Group fragment assignments into time buckets (day/week/month).
      Returns list of {bucket, cluster_weights} dicts.

  score_insights(timeline, ...)
      Score each cluster's temporal pattern: emerging, growing, stable, fading, recurring.
      Applies minimum support gate (respondent_count ≥ min_support).

  compare_runs(clusters_old, clusters_new)
      Centroid-to-centroid cosine similarity to detect new / stable / drifting clusters.
      Threshold: ≥ 0.90 = stable, 0.65–0.90 = drifting, < 0.65 = new.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Time bucket helpers
# ---------------------------------------------------------------------------

def _bucket_key(ts: str, bucket: str) -> str:
    """Convert an ISO-8601 timestamp string to a time bucket label."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        dt = datetime.now(timezone.utc)

    if bucket == "day":
        return dt.strftime("%Y-%m-%d")
    elif bucket == "month":
        return dt.strftime("%Y-%m")
    else:  # week (ISO week)
        iso_year, iso_week, _ = dt.isocalendar()
        return f"{iso_year}-W{iso_week:02d}"


def _sort_bucket_key(label: str) -> str:
    """Natural sort key for bucket labels (works for day/week/month)."""
    return label


# ---------------------------------------------------------------------------
# compute_timeline
# ---------------------------------------------------------------------------

def compute_timeline(
    frag_context: list[dict],
    time_bucket: str = "week",
) -> list[dict]:
    """
    Aggregate fragment→cluster assignments into time-bucketed cluster counts.

    Args:
        frag_context: Rows from get_fragments_with_interview_context —
                      must have keys: interview_id, cluster_id, is_fringe,
                      interview_created_at.
        time_bucket: "day" | "week" | "month"

    Returns:
        Sorted list of {bucket, cluster_weights: {str(cluster_id): count}}.
        Fringe fragments are excluded from counts.
    """
    # bucket → cluster_id → count
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in frag_context:
        if row.get("is_fringe"):
            continue
        bk = _bucket_key(row.get("interview_created_at") or "", time_bucket)
        cid = str(row["cluster_id"])
        counts[bk][cid] += 1

    sorted_buckets = sorted(counts.keys())
    return [
        {"bucket": bk, "cluster_weights": dict(counts[bk])}
        for bk in sorted_buckets
    ]


# ---------------------------------------------------------------------------
# score_insights
# ---------------------------------------------------------------------------

_SUPPORT_DENOMINATOR = 5  # 5 respondents = full support score


def score_insights(
    timeline: list[dict],
    cluster_label_map: dict[int, str],
    cluster_summary_map: dict[int, str],
    cluster_quotes_map: dict[int, list[str]],
    min_support: int = 2,
) -> list[dict]:
    """
    Score each cluster's temporal trend pattern.

    Validity gate: cluster must have count ≥ min_support in at least one bucket
    (proxy for respondent count — we don't store per-respondent counts per bucket,
    so we use fragment count as a proxy).

    Trend labels:
      emerging   — appears for the first time in the last bucket
      growing    — count increases across last 2 buckets
      stable     — present in ≥ 3 consecutive buckets with no clear trend
      fading     — count decreases across last 2 buckets and < min_support in latest
      recurring  — disappeared for ≥ 1 bucket then reappeared

    Args:
        timeline: Output of compute_timeline().
        cluster_label_map: {cluster_id → label string}
        cluster_summary_map: {cluster_id → summary string}
        cluster_quotes_map: {cluster_id → list[str]}
        min_support: Minimum count in any single bucket to be a valid insight.

    Returns:
        List of InsightScore-compatible dicts.
    """
    if not timeline:
        return []

    all_cluster_ids: set[int] = set()
    for b in timeline:
        for cid_str in b["cluster_weights"]:
            all_cluster_ids.add(int(cid_str))

    buckets = [b["bucket"] for b in timeline]
    insights = []

    for cid in sorted(all_cluster_ids):
        cid_str = str(cid)
        # Count per bucket (0 if absent)
        counts_by_bucket = [b["cluster_weights"].get(cid_str, 0) for b in timeline]
        non_zero_buckets = [buckets[i] for i, c in enumerate(counts_by_bucket) if c > 0]

        if not non_zero_buckets:
            continue

        # Support gate: maximum count in any bucket ≥ min_support
        max_count = max(counts_by_bucket)
        if max_count < min_support:
            continue

        first_seen = non_zero_buckets[0]
        last_seen = non_zero_buckets[-1]
        support_score = min(1.0, max_count / _SUPPORT_DENOMINATOR)

        trend = _classify_trend(counts_by_bucket, buckets, min_support)

        insights.append({
            "cluster_id": cid,
            "label": cluster_label_map.get(cid, f"Cluster {cid}"),
            "trend": trend,
            "support_score": round(support_score, 3),
            "first_seen": first_seen,
            "last_seen": last_seen,
            "representative_quotes": cluster_quotes_map.get(cid, []),
            "summary": cluster_summary_map.get(cid, ""),
        })

    # Sort: emerging first, then growing, then stable, then fading, then recurring
    _order = {"emerging": 0, "growing": 1, "stable": 2, "fading": 3, "recurring": 4}
    insights.sort(key=lambda x: (_order.get(x["trend"], 5), -x["support_score"]))
    return insights


def _classify_trend(
    counts: list[int],
    buckets: list[str],
    min_support: int,
) -> str:
    """Classify the temporal pattern of a cluster's counts."""
    non_zero_indices = [i for i, c in enumerate(counts) if c > 0]
    if not non_zero_indices:
        return "fading"

    first_idx = non_zero_indices[0]
    last_idx = non_zero_indices[-1]
    n = len(counts)

    # Emerging: only appears in the last bucket
    if first_idx == n - 1:
        return "emerging"

    # Recurring: there is at least one zero between first and last non-zero
    zero_between = any(counts[i] == 0 for i in range(first_idx, last_idx + 1))
    if zero_between:
        return "recurring"

    if len(non_zero_indices) >= 2:
        last_count = counts[last_idx]
        prev_count = counts[last_idx - 1] if last_idx > 0 else 0

        if last_count > prev_count * 1.2:
            return "growing"
        if last_count < prev_count * 0.8 and last_count < min_support:
            return "fading"

    if len(non_zero_indices) >= 3:
        return "stable"

    # Default for clusters with only one or two periods of presence
    return "growing" if counts[last_idx] >= min_support else "fading"


# ---------------------------------------------------------------------------
# compare_runs
# ---------------------------------------------------------------------------

_STABLE_THRESHOLD = 0.90
_DRIFTING_THRESHOLD = 0.65


def compare_runs(
    clusters_old: list[dict],
    clusters_new: list[dict],
) -> list[dict]:
    """
    Compare cluster centroids between two runs.

    For each cluster in clusters_new, find the best-matching cluster in
    clusters_old by cosine similarity of L2-normalised centroids.

    Returns:
        List of ClusterMatch-compatible dicts: {cluster_id_new, cluster_id_old,
        similarity, status ("new" | "stable" | "drifting")}.
    """
    from src.analysis.embedder import blob_to_vector
    import numpy as np

    if not clusters_old:
        return [
            {"cluster_id_new": c["cluster_id"], "cluster_id_old": None,
             "similarity": 0.0, "status": "new"}
            for c in clusters_new
        ]

    old_vecs = [(c["cluster_id"], blob_to_vector(c["centroid"])) for c in clusters_old if c.get("centroid")]
    matches = []

    for c_new in clusters_new:
        if not c_new.get("centroid"):
            matches.append({
                "cluster_id_new": c_new["cluster_id"],
                "cluster_id_old": None,
                "similarity": 0.0,
                "status": "new",
            })
            continue

        vec_new = blob_to_vector(c_new["centroid"])
        best_sim = -1.0
        best_old_id = None

        for old_id, vec_old in old_vecs:
            sim = float(np.dot(vec_new, vec_old))
            if sim > best_sim:
                best_sim = sim
                best_old_id = old_id

        if best_sim >= _STABLE_THRESHOLD:
            status = "stable"
        elif best_sim >= _DRIFTING_THRESHOLD:
            status = "drifting"
        else:
            status = "new"
            best_old_id = None

        matches.append({
            "cluster_id_new": c_new["cluster_id"],
            "cluster_id_old": best_old_id,
            "similarity": round(best_sim, 4),
            "status": status,
        })

    return matches
