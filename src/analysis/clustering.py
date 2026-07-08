"""
Semantic clustering for respondent fragments (Phase 41e / 42a).

Phase 42b: Cluster now carries a `centroid` BLOB (L2-normalised float32 384-dim)
so callers can persist it for future nearest-centroid assignment without re-clustering.

Uses agglomerative clustering with cosine distance on sentence embeddings.
Falls back to a single cluster when there are too few fragments or embeddings are missing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

_MIN_SILHOUETTE = 0.15  # below this → return one cluster with all quotes
_FRINGE_DISTANCE = 0.45  # cosine distance above which an assignment is "fringe"


@dataclass
class Cluster:
    cluster_id: int
    label: str                         # auto-generated; overwritten by LLM summarizer
    fragment_ids: list[int]            # DB ids of member fragments
    contents: list[str]                # full text of member fragments
    representative_quotes: list[str]   # closest-to-centroid quotes (max 3)
    centroid: bytes = field(default_factory=bytes)  # float32 384-dim L2-normalised
    summary: str = ""                  # filled by summarizer
    # Legacy compat: turn_ids kept for any callers that still reference it
    turn_ids: list[int] = field(default_factory=list)


def cluster_fragments(
    fragment_ids: list[int],
    contents: list[str],
    embeddings: list[bytes | None],
    min_cluster_size: int = 2,
    max_clusters: int = 8,
) -> tuple[list[Cluster], float]:
    """
    Cluster respondent fragments by semantic similarity.

    Args:
        fragment_ids: DB ids of interview_fragments rows.
        contents: Fragment text strings.
        embeddings: float32 BLOB per fragment (None if not yet embedded).
        min_cluster_size: Minimum members to form a cluster.
        max_clusters: Upper bound on number of clusters tried.

    Returns:
        (clusters, silhouette_score) — at least one cluster always returned;
        silhouette_score is 0.0 if clustering was not run.
    """
    from src.analysis.embedder import blob_to_vector

    # Filter to fragments that have embeddings
    valid = [
        (fid, c, e)
        for fid, c, e in zip(fragment_ids, contents, embeddings)
        if e is not None
    ]
    if len(valid) < 2:
        return [_single_cluster(fragment_ids, contents)], 0.0

    fids, texts, blobs = zip(*valid)
    fids = list(fids)
    texts = list(texts)
    matrix = np.stack([blob_to_vector(b) for b in blobs])  # (N, 384)

    n = len(texts)
    best_clusters: list[Cluster] | None = None
    best_score = -1.0

    max_k = min(max_clusters, n // max(min_cluster_size, 1))
    if max_k < 2:
        return [_single_cluster(fragment_ids, contents)], 0.0

    try:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics import silhouette_score
    except ImportError:
        logger.warning("scikit-learn not installed — returning single cluster")
        return [_single_cluster(fragment_ids, contents)], 0.0

    for k in range(2, max_k + 1):
        try:
            agg = AgglomerativeClustering(
                n_clusters=k,
                metric="cosine",
                linkage="average",
            )
            labels = agg.fit_predict(matrix)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(matrix, labels, metric="cosine"))
            if score > best_score:
                best_score = score
                best_clusters = _build_clusters(fids, texts, matrix, labels)
        except Exception as e:
            logger.debug("Clustering k=%d failed: %s", k, e)

    if best_clusters is None or best_score < _MIN_SILHOUETTE:
        logger.debug("Silhouette %.3f below threshold — single cluster", best_score)
        return [_single_cluster(fragment_ids, contents)], max(best_score, 0.0)

    main = [c for c in best_clusters if len(c.contents) >= min_cluster_size]
    if not main:
        return [_single_cluster(fragment_ids, contents)], best_score

    return main, best_score


def assign_fragments_to_run(
    fragment_ids: list[int],
    embeddings: list[bytes | None],
    clusters: list[dict],
) -> list[dict]:
    """
    Assign fragments to the nearest centroid without re-clustering (Phase 42c).

    Args:
        fragment_ids: DB ids to assign.
        embeddings: float32 BLOBs (None = skip).
        clusters: list of dicts with 'cluster_id' and 'centroid' (bytes).

    Returns:
        List of assignment dicts: {fragment_id, cluster_id, distance, is_fringe}.
    """
    from src.analysis.embedder import blob_to_vector

    if not clusters:
        return []

    centroids = [blob_to_vector(c["centroid"]) for c in clusters]
    cluster_ids = [c["cluster_id"] for c in clusters]
    assignments = []

    for fid, emb in zip(fragment_ids, embeddings):
        if emb is None:
            continue
        vec = blob_to_vector(emb)
        # Cosine distance = 1 - similarity (centroids are L2-normalised)
        distances = [1.0 - float(np.dot(vec, cent)) for cent in centroids]
        best_idx = int(np.argmin(distances))
        best_dist = distances[best_idx]
        assignments.append({
            "fragment_id": fid,
            "cluster_id": cluster_ids[best_idx],
            "distance": best_dist,
            "is_fringe": best_dist > _FRINGE_DISTANCE,
        })

    return assignments


def _build_clusters(
    fids: list[int],
    texts: list[str],
    matrix: np.ndarray,
    labels: np.ndarray,
) -> list[Cluster]:
    clusters = []
    for cid in sorted(set(labels)):
        mask = labels == cid
        member_fids = [fids[i] for i in range(len(fids)) if mask[i]]
        members = [texts[i] for i in range(len(texts)) if mask[i]]
        sub_matrix = matrix[mask]
        centroid = sub_matrix.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroid = centroid / (norm + 1e-9)
        sims = sub_matrix @ centroid
        top_idx = np.argsort(sims)[::-1][:3]
        rep_quotes = [members[i] for i in top_idx]
        clusters.append(Cluster(
            cluster_id=int(cid),
            label=f"Cluster {cid + 1}",
            fragment_ids=member_fids,
            turn_ids=member_fids,  # legacy compat
            contents=members,
            representative_quotes=rep_quotes,
            centroid=centroid.astype("float32").tobytes(),
        ))
    return clusters


def _single_cluster(fragment_ids: list[int], texts: list[str]) -> Cluster:
    dummy_centroid = np.zeros(384, dtype="float32").tobytes()
    return Cluster(
        cluster_id=0,
        label="All responses",
        fragment_ids=fragment_ids,
        turn_ids=fragment_ids,
        contents=texts,
        representative_quotes=texts[:3],
        centroid=dummy_centroid,
    )


# ---------------------------------------------------------------------------
# Legacy wrapper kept for Phase 41e tests / existing analysis route
# ---------------------------------------------------------------------------

@dataclass
class _LegacyCluster:
    cluster_id: int
    label: str
    turn_ids: list[int]
    contents: list[str]
    representative_quotes: list[str]
    summary: str = ""


def cluster_turns(
    contents: list[str],
    embeddings: list[bytes | None],
    min_cluster_size: int = 2,
    max_clusters: int = 8,
) -> list[_LegacyCluster]:
    """Legacy wrapper used by Phase 41e analysis route. Wraps cluster_fragments."""
    ids = list(range(len(contents)))
    clusters, _ = cluster_fragments(ids, contents, embeddings, min_cluster_size, max_clusters)
    result = []
    for c in clusters:
        result.append(_LegacyCluster(
            cluster_id=c.cluster_id,
            label=c.label,
            turn_ids=c.turn_ids,
            contents=c.contents,
            representative_quotes=c.representative_quotes,
            summary=c.summary,
        ))
    return result
