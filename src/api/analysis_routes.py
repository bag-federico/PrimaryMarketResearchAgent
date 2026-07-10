"""
Analysis REST API (Phase 41e).

Mounted at /api/analysis by server.py.

Routes:
  GET  /api/analysis/interviews          — list all interviews (all channels)
  POST /api/analysis/run                 — run clustering + summarization
  GET  /api/analysis/topics              — all topics seen across interviews

Routes (Phase 42b/42c):
  POST /api/analysis/run/persist         — cluster fragments + persist run
  POST /api/analysis/assign              — assign new fragments to existing run centroids

Routes (Phase 42e):
  POST /api/analysis/trends/run          — cluster + assign + temporal aggregation → TrendResult
  GET  /api/analysis/trends/{run_id}     — retrieve persisted TrendResult
  GET  /api/analysis/trends/{run_id}/timeline  — time-bucketed cluster counts
  POST /api/analysis/trends/compare      — compare two runs → ClusterDelta

Routes (Phase 45):
  GET  /api/analysis/sme-review          — turns flagged for SME review (text–acoustic divergence)
  POST /api/analysis/backfill-text-meta  — backfill VADER + hesitation for existing turns
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator

from src.persistence.interviews import InterviewRepository

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class InterviewMeta(BaseModel):
    interview_id: str
    channel: str
    status: str
    target_topics: list[str]
    turn_count: int
    created_at: str
    completed_at: str | None
    respondent_ref: str | None


class ClusterResult(BaseModel):
    cluster_id: int
    label: str
    size: int
    representative_quotes: list[str]
    summary: str


class AnalysisResult(BaseModel):
    analysis_id: str
    topic_focus: str
    interview_count: int
    turn_count: int
    executive_summary: str
    clusters: list[ClusterResult]
    ran_with_embeddings: bool
    llm_available: bool = True


class RunAnalysisRequest(BaseModel):
    interview_ids: list[str]
    topic_focus: str = "All topics"   # optional label — not used as a filter
    min_cluster_size: int = 2

    @field_validator("interview_ids")
    @classmethod
    def must_not_be_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("interview_ids must not be empty")
        return v

    @field_validator("topic_focus")
    @classmethod
    def default_label(cls, v: str) -> str:
        return v.strip() or "All topics"


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

async def _repo_dep():
    async with await InterviewRepository.open() as repo:
        yield repo


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/interviews", response_model=list[InterviewMeta])
async def list_interviews(
    channel: str | None = None,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    records = await repo.list_interviews(channel=channel)
    return [
        InterviewMeta(
            interview_id=r.interview_id,
            channel=r.channel,
            status=r.status,
            target_topics=r.target_topics,
            turn_count=r.turn_count,
            created_at=r.created_at,
            completed_at=r.completed_at,
            respondent_ref=r.respondent_ref,
        )
        for r in records
    ]


@router.post("/sync")
async def sync_interviews():
    """Re-run the backfill migration to import new sessions and report files."""
    import os
    try:
        from scripts.migrate_41a import run as migrate_run
        db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        summary = await migrate_run(db_path)
        return {"status": "ok", **summary}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/topics")
async def list_topics(
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Return all distinct topics: from interview_turns.topic AND from interviews.target_topics."""
    import json as _json

    # Topics assigned at turn level
    async with repo._conn.execute(
        "SELECT DISTINCT topic FROM interview_turns WHERE topic IS NOT NULL ORDER BY topic"
    ) as cur:
        turn_rows = await cur.fetchall()
    turn_topics = {r[0] for r in turn_rows}

    # Topics from interview-level target_topics JSON arrays (backfilled sessions)
    async with repo._conn.execute(
        "SELECT DISTINCT target_topics FROM interviews WHERE target_topics IS NOT NULL AND target_topics != '[]'"
    ) as cur:
        interview_rows = await cur.fetchall()
    interview_topics: set[str] = set()
    for row in interview_rows:
        try:
            ts = _json.loads(row[0])
            interview_topics.update(t.strip() for t in ts if t.strip())
        except Exception:
            pass

    all_topics = sorted(turn_topics | interview_topics)
    return {"topics": all_topics}


@router.post("/run", response_model=AnalysisResult)
async def run_analysis(
    body: RunAnalysisRequest,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    from src.analysis.clustering import cluster_fragments
    from src.analysis.summarizer import label_cluster, summarize_cluster, summarize_overall

    # 1. Validate that interviews exist
    found = {r.interview_id for r in await repo.list_interviews()}
    missing = [iid for iid in body.interview_ids if iid not in found]
    if missing:
        raise HTTPException(status_code=404, detail=f"Interviews not found: {missing}")

    # 2. Ensure Phase 42 analysis schema exists
    from scripts.migrate_41a import _ensure_analysis_schema
    await _ensure_analysis_schema(repo)

    # 3. Fetch embedded fragments (quality-gate already applied at record_turn time)
    fragments = await repo.get_fragments_for_analysis(body.interview_ids, topic=None)

    if not fragments:
        return AnalysisResult(
            analysis_id=f"an_{uuid.uuid4().hex[:8]}",
            topic_focus=body.topic_focus,
            interview_count=len(body.interview_ids),
            turn_count=0,
            executive_summary="No respondent answers found. Run /api/analysis/sync to import data.",
            clusters=[],
            ran_with_embeddings=False,
        )

    fids = [f.id for f in fragments]
    contents = [f.content for f in fragments]
    embeddings = [f.embedding for f in fragments]
    has_embeddings = any(e is not None for e in embeddings)

    # 4. Cluster fragments (thread pool to avoid blocking event loop)
    clusters, _silhouette = await asyncio.to_thread(
        cluster_fragments, fids, contents, embeddings, body.min_cluster_size,
    )

    # 5. Summarize each cluster via LLM (best-effort; skipped if LLM unavailable)
    llm_ok = await _check_llm_available()
    cluster_results: list[ClusterResult] = []
    cluster_summaries: list[str] = []

    for c in clusters:
        if llm_ok:
            summary = await summarize_cluster(c.representative_quotes, body.topic_focus)
            label = await label_cluster(summary or c.label, body.topic_focus)
        else:
            summary = ""
            label = c.representative_quotes[0][:60] if c.representative_quotes else c.label
        if not summary:
            summary = f"Cluster of {len(c.contents)} responses."
        cluster_summaries.append(summary)
        cluster_results.append(ClusterResult(
            cluster_id=c.cluster_id,
            label=label or c.label,
            size=len(c.contents),
            representative_quotes=c.representative_quotes,
            summary=summary,
        ))

    if llm_ok:
        executive_summary = await summarize_overall(
            cluster_summaries, body.topic_focus, len(body.interview_ids),
        )
    else:
        executive_summary = ""
    if not executive_summary:
        executive_summary = f"Analysis of {len(fragments)} response fragments across {len(body.interview_ids)} interview(s). {len(clusters)} insight cluster(s) identified."

    return AnalysisResult(
        analysis_id=f"an_{uuid.uuid4().hex[:8]}",
        topic_focus=body.topic_focus,
        interview_count=len(body.interview_ids),
        turn_count=len(fragments),
        executive_summary=executive_summary,
        clusters=cluster_results,
        ran_with_embeddings=has_embeddings,
        llm_available=llm_ok,
    )


# ---------------------------------------------------------------------------
# Demo data seeding endpoint
# ---------------------------------------------------------------------------

@router.post("/seed-demo")
async def seed_demo_data(
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """
    Create synthetic interview fragments spread across 3 weekly buckets for
    demonstrating the Trend Tracker timeline. Safe to call multiple times
    (uses INSERT OR IGNORE on turns).
    """
    from src.analysis.embedder import EmbeddingWorker
    import os
    from scripts.migrate_41a import _ensure_analysis_schema
    await _ensure_analysis_schema(repo)

    # 3 weeks of synthetic interviews
    weeks = [
        ("2026-06-23T10:00:00+00:00", "demo_w25_a", ["I choose premium food based on ingredient quality and brand reputation."]),
        ("2026-06-23T14:00:00+00:00", "demo_w25_b", ["Vet recommendation is the primary factor when I select pet nutrition."]),
        ("2026-06-23T16:00:00+00:00", "demo_w25_c", ["Price matters but I prioritise nutritional value over cost savings."]),
        ("2026-06-30T09:00:00+00:00", "demo_w26_a", ["Brand trust and consistent quality drive my purchasing decisions."]),
        ("2026-06-30T11:00:00+00:00", "demo_w26_b", ["My veterinarian recommends specific nutritional formulas for my dog's breed."]),
        ("2026-06-30T15:00:00+00:00", "demo_w26_c", ["Premium ingredients justify the higher price when I compare brands."]),
        ("2026-06-30T17:00:00+00:00", "demo_w26_d", ["I research ingredients carefully before switching to any new brand."]),
        ("2026-07-07T10:00:00+00:00", "demo_w27_a", ["Ingredient sourcing transparency is increasingly important to my choice."]),
        ("2026-07-07T12:00:00+00:00", "demo_w27_b", ["Quality certification and vet approval give me confidence in premium brands."]),
        ("2026-07-07T14:00:00+00:00", "demo_w27_c", ["I would pay a premium if the nutritional benefits are clearly demonstrated."]),
        ("2026-07-07T16:00:00+00:00", "demo_w27_d", ["Brand reputation built over years of consistent quality earns my loyalty."]),
        ("2026-07-07T18:00:00+00:00", "demo_w27_e", ["Price sensitivity decreases when my vet confirms a formula works well."]),
    ]

    inserted = 0
    for ts, iid, responses in weeks:
        await repo.upsert_interview(iid, "whatsapp", ["premium pet food", "brand perception"])
        await repo._conn.execute(
            "UPDATE interviews SET created_at = ?, completed_at = ? WHERE interview_id = ?",
            (ts, ts, iid),
        )
        await repo._conn.commit()
        for i, content in enumerate(responses):
            turn_id = await repo.record_turn(iid, i + 1, "respondent", content, modality="text", created_at=ts)
            if turn_id:
                inserted += 1

    # Embed any new fragments
    db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
    worker = EmbeddingWorker(db_path=db_path)
    embedded = await worker.process_batch(limit=100)

    return {
        "status": "ok",
        "demo_interviews": len(weeks),
        "new_fragments": inserted,
        "newly_embedded": embedded,
    }


# ---------------------------------------------------------------------------
# Phase 42b/42c — Persist run + assignment endpoints
# ---------------------------------------------------------------------------

class PersistRunRequest(BaseModel):
    interview_ids: list[str]
    topic_focus: str
    min_cluster_size: int = 2

    @field_validator("interview_ids")
    @classmethod
    def must_not_be_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("interview_ids must not be empty")
        return v

    @field_validator("topic_focus")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("topic_focus must not be blank")
        return v.strip()


class PersistRunResult(BaseModel):
    run_id: str
    topic_focus: str
    interview_count: int
    fragment_count: int
    cluster_count: int
    silhouette: float
    llm_available: bool
    clusters: list[ClusterResult]
    executive_summary: str


class AssignRequest(BaseModel):
    run_id: str
    interview_ids: list[str]


class AssignResult(BaseModel):
    run_id: str
    assigned: int
    fringe: int
    unembedded: int


async def _check_llm_available() -> bool:
    """Check if LM Studio (or any OpenAI-compatible LLM endpoint) is reachable.

    Uses LM_STUDIO_URL env var (same as the interview graph) with a 3-second timeout.
    Returns True for any 2xx response; False on any connection error or timeout.
    """
    import os
    import urllib.request

    base_url = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234/v1").rstrip("/")
    models_url = f"{base_url}/models"

    def _probe() -> bool:
        try:
            req = urllib.request.Request(
                models_url,
                headers={"Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    return await asyncio.to_thread(_probe)


@router.post("/run/persist", response_model=PersistRunResult)
async def run_and_persist(
    body: PersistRunRequest,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Cluster respondent fragments, persist the run + centroids, assign all fragments."""
    from src.analysis.clustering import cluster_fragments, assign_fragments_to_run
    from src.analysis.summarizer import label_cluster, summarize_cluster, summarize_overall

    found = {r.interview_id for r in await repo.list_interviews()}
    missing = [iid for iid in body.interview_ids if iid not in found]
    if missing:
        raise HTTPException(status_code=404, detail=f"Interviews not found: {missing}")

    fragments = await repo.get_fragments_for_analysis(body.interview_ids, topic=None)
    if not fragments:
        raise HTTPException(status_code=204, detail="No fragments found for selected interviews.")

    fids = [f.id for f in fragments]
    contents = [f.content for f in fragments]
    embeddings = [f.embedding for f in fragments]

    clusters, silhouette = await asyncio.to_thread(
        cluster_fragments, fids, contents, embeddings, body.min_cluster_size,
    )

    llm_ok = await _check_llm_available()
    run_id = f"run_{uuid.uuid4().hex[:8]}"

    # Ensure analysis schema exists
    from scripts.migrate_41a import _ensure_analysis_schema
    await _ensure_analysis_schema(repo)

    await repo.save_analysis_run(
        run_id=run_id,
        topic_focus=body.topic_focus,
        interview_ids=body.interview_ids,
        k=len(clusters),
        silhouette=silhouette,
        fragment_count=len(fragments),
        llm_available=llm_ok,
    )

    cluster_results = []
    cluster_summaries = []
    for c in clusters:
        if llm_ok:
            summary = await summarize_cluster(c.representative_quotes, body.topic_focus)
            label = await label_cluster(summary or f"Cluster {c.cluster_id + 1}", body.topic_focus)
        else:
            summary = ""
            label = c.representative_quotes[0][:60] if c.representative_quotes else c.label
        cluster_summaries.append(summary)
        await repo.save_analysis_cluster(
            run_id=run_id,
            cluster_id=c.cluster_id,
            label=label or c.label,
            summary=summary,
            centroid=c.centroid,
            size=len(c.contents),
        )
        cluster_results.append(ClusterResult(
            cluster_id=c.cluster_id,
            label=label or c.label,
            size=len(c.contents),
            representative_quotes=c.representative_quotes,
            summary=summary,
        ))

    # Assign all fragments
    stored_clusters = await repo.get_analysis_clusters(run_id)
    assignments = await asyncio.to_thread(
        assign_fragments_to_run, fids, embeddings, stored_clusters,
    )
    await repo.save_fragment_assignments(run_id, assignments)

    executive_summary = ""
    if llm_ok:
        executive_summary = await summarize_overall(
            cluster_summaries, body.topic_focus, len(body.interview_ids),
        )
    if not executive_summary:
        executive_summary = f"Analysis of {len(fragments)} fragments across {len(body.interview_ids)} interview(s)."

    return PersistRunResult(
        run_id=run_id,
        topic_focus=body.topic_focus,
        interview_count=len(body.interview_ids),
        fragment_count=len(fragments),
        cluster_count=len(clusters),
        silhouette=silhouette,
        llm_available=llm_ok,
        clusters=cluster_results,
        executive_summary=executive_summary,
    )


@router.post("/assign", response_model=AssignResult)
async def assign_to_run(
    body: AssignRequest,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Assign new interviews' fragments to nearest centroid of an existing run."""
    from src.analysis.clustering import assign_fragments_to_run

    run = await repo.get_analysis_run(body.run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run not found: {body.run_id}")

    stored_clusters = await repo.get_analysis_clusters(body.run_id)
    if not stored_clusters:
        raise HTTPException(status_code=404, detail="No clusters found for run.")

    fragments = await repo.get_fragments_for_analysis(body.interview_ids)
    if not fragments:
        return AssignResult(run_id=body.run_id, assigned=0, fringe=0, unembedded=0)

    fids = [f.id for f in fragments]
    embeddings = [f.embedding for f in fragments]
    unembedded = sum(1 for e in embeddings if e is None)

    assignments = await asyncio.to_thread(
        assign_fragments_to_run, fids, embeddings, stored_clusters,
    )
    await repo.save_fragment_assignments(body.run_id, assignments)

    fringe = sum(1 for a in assignments if a["is_fringe"])
    return AssignResult(
        run_id=body.run_id,
        assigned=len(assignments),
        fringe=fringe,
        unembedded=unembedded,
    )


# ---------------------------------------------------------------------------
# Phase 42e — Trend endpoints
# ---------------------------------------------------------------------------

class TrendRunRequest(BaseModel):
    topic_focus: str
    interview_ids: list[str]
    time_bucket: str = "week"      # "day" | "week" | "month"
    min_support: int = 2           # min distinct respondents to be a valid insight
    min_cluster_size: int = 2

    @field_validator("topic_focus")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("topic_focus must not be blank")
        return v.strip()

    @field_validator("time_bucket")
    @classmethod
    def valid_bucket(cls, v: str) -> str:
        if v not in ("day", "week", "month"):
            raise ValueError("time_bucket must be 'day', 'week', or 'month'")
        return v


class TimelineBucket(BaseModel):
    bucket: str
    cluster_weights: dict[str, int]


class InsightScore(BaseModel):
    cluster_id: int
    label: str
    trend: str             # "emerging" | "growing" | "stable" | "fading" | "recurring"
    support_score: float   # 0–1
    first_seen: str
    last_seen: str
    representative_quotes: list[str]
    summary: str


class TrendResult(BaseModel):
    run_id: str
    topic_focus: str
    time_bucket: str
    interview_count: int
    fragment_count: int
    silhouette: float
    llm_available: bool
    timeline: list[TimelineBucket]
    insights: list[InsightScore]


class ClusterMatch(BaseModel):
    cluster_id_new: int
    cluster_id_old: int | None
    similarity: float
    status: str  # "new" | "stable" | "drifting"


class ClusterDelta(BaseModel):
    run_id_1: str
    run_id_2: str
    matches: list[ClusterMatch]


@router.post("/trends/run", response_model=TrendResult)
async def run_trends(
    body: TrendRunRequest,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Cluster fragments, persist run, compute temporal trends, return TrendResult."""
    from src.analysis.clustering import cluster_fragments, assign_fragments_to_run
    from src.analysis.summarizer import label_cluster, summarize_cluster
    from src.analysis.trends import compute_timeline, score_insights

    found = {r.interview_id for r in await repo.list_interviews()}
    missing = [iid for iid in body.interview_ids if iid not in found]
    if missing:
        raise HTTPException(status_code=404, detail=f"Interviews not found: {missing}")

    if not body.topic_focus.strip():
        raise HTTPException(status_code=422, detail="topic_focus must not be blank")

    fragments = await repo.get_fragments_for_analysis(body.interview_ids, topic=None)

    from scripts.migrate_41a import _ensure_analysis_schema
    await _ensure_analysis_schema(repo)

    if not fragments:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        await repo.save_analysis_run(
            run_id=run_id,
            topic_focus=body.topic_focus,
            interview_ids=body.interview_ids,
            k=0, silhouette=0.0, fragment_count=0,
        )
        return TrendResult(
            run_id=run_id,
            topic_focus=body.topic_focus,
            time_bucket=body.time_bucket,
            interview_count=len(body.interview_ids),
            fragment_count=0,
            silhouette=0.0,
            llm_available=False,
            timeline=[],
            insights=[],
        )

    fids = [f.id for f in fragments]
    contents = [f.content for f in fragments]
    embeddings = [f.embedding for f in fragments]

    clusters, silhouette = await asyncio.to_thread(
        cluster_fragments, fids, contents, embeddings, body.min_cluster_size,
    )

    llm_ok = await _check_llm_available()
    run_id = f"run_{uuid.uuid4().hex[:8]}"

    await repo.save_analysis_run(
        run_id=run_id,
        topic_focus=body.topic_focus,
        interview_ids=body.interview_ids,
        k=len(clusters),
        silhouette=silhouette,
        fragment_count=len(fragments),
        llm_available=llm_ok,
    )

    cluster_label_map: dict[int, str] = {}
    cluster_summary_map: dict[int, str] = {}
    cluster_quotes_map: dict[int, list[str]] = {}

    for c in clusters:
        if llm_ok:
            summary = await summarize_cluster(c.representative_quotes, body.topic_focus)
            label = await label_cluster(summary or c.label, body.topic_focus)
        else:
            summary = ""
            label = c.representative_quotes[0][:60] if c.representative_quotes else c.label

        cluster_label_map[c.cluster_id] = label or c.label
        cluster_summary_map[c.cluster_id] = summary
        cluster_quotes_map[c.cluster_id] = c.representative_quotes

        await repo.save_analysis_cluster(
            run_id=run_id,
            cluster_id=c.cluster_id,
            label=label or c.label,
            summary=summary,
            centroid=c.centroid,
            size=len(c.contents),
        )

    stored_clusters = await repo.get_analysis_clusters(run_id)
    assignments = await asyncio.to_thread(
        assign_fragments_to_run, fids, embeddings, stored_clusters,
    )
    await repo.save_fragment_assignments(run_id, assignments)

    # Get fragment context (interview created_at for temporal bucketing)
    frag_context = await repo.get_fragments_with_interview_context(run_id)

    timeline = compute_timeline(frag_context, body.time_bucket)
    insights = score_insights(
        timeline=timeline,
        cluster_label_map=cluster_label_map,
        cluster_summary_map=cluster_summary_map,
        cluster_quotes_map=cluster_quotes_map,
        min_support=body.min_support,
    )

    return TrendResult(
        run_id=run_id,
        topic_focus=body.topic_focus,
        time_bucket=body.time_bucket,
        interview_count=len(body.interview_ids),
        fragment_count=len(fragments),
        silhouette=silhouette,
        llm_available=llm_ok,
        timeline=[TimelineBucket(**b) for b in timeline],
        insights=[InsightScore(**ins) for ins in insights],
    )


@router.get("/trends/{run_id}", response_model=dict)
async def get_trend_result(
    run_id: str,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Retrieve a previously persisted TrendResult (run metadata + clusters)."""
    run = await repo.get_analysis_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    clusters = await repo.get_analysis_clusters(run_id)
    # Strip centroid blob from API response
    for c in clusters:
        c.pop("centroid", None)
    return {**run, "clusters": clusters}


@router.get("/trends/{run_id}/timeline")
async def get_run_timeline(
    run_id: str,
    bucket: str = "week",
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Return time-bucketed cluster weights for an existing run."""
    from src.analysis.trends import compute_timeline

    run = await repo.get_analysis_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    frag_context = await repo.get_fragments_with_interview_context(run_id)
    timeline = compute_timeline(frag_context, bucket)
    return {"run_id": run_id, "time_bucket": bucket, "timeline": timeline}


@router.post("/trends/compare", response_model=ClusterDelta)
async def compare_trend_runs(
    body: dict,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Compare two runs to detect new, stable, or drifting clusters."""
    from src.analysis.trends import compare_runs

    run_id_1 = body.get("run_id_1")
    run_id_2 = body.get("run_id_2")
    if not run_id_1 or not run_id_2:
        raise HTTPException(status_code=422, detail="run_id_1 and run_id_2 required")

    for rid in (run_id_1, run_id_2):
        if not await repo.get_analysis_run(rid):
            raise HTTPException(status_code=404, detail=f"Run not found: {rid}")

    clusters_1 = await repo.get_analysis_clusters(run_id_1)
    clusters_2 = await repo.get_analysis_clusters(run_id_2)

    matches = compare_runs(clusters_1, clusters_2)
    return ClusterDelta(
        run_id_1=run_id_1,
        run_id_2=run_id_2,
        matches=[ClusterMatch(**m) for m in matches],
    )


# ---------------------------------------------------------------------------
# Phase 45 — SME review endpoint
# ---------------------------------------------------------------------------

class SmeReviewTurn(BaseModel):
    turn_id: int
    interview_id: str
    turn_number: int
    role: str
    content: str
    topic: str | None
    acoustic_valence: float | None
    acoustic_arousal: float | None
    text_valence: float | None
    text_acoustic_divergence: float | None
    sme_flag_reason: str | None
    created_at: str


@router.get("/turns/{interview_id}")
async def get_turns_with_metadata(
    interview_id: str,
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Return all turns for an interview with Phase 45 voice/emotion metadata."""
    rows = await repo.get_turns_with_metadata(interview_id)
    # Remove binary blobs (embedding) before JSON serialisation
    for r in rows:
        r.pop("embedding", None)
    return rows


@router.get("/sme-review", response_model=list[SmeReviewTurn])
async def get_sme_flagged_turns(
    interview_ids: str | None = None,   # comma-separated list; None = all interviews
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Return turns where acoustic and text sentiment diverge significantly.

    These turns are candidates for SME (subject-matter expert) review —
    they may indicate social-desirability masking, stress behind positive
    framing, or other signal patterns that warrant human interpretation.

    Results are ordered by text_acoustic_divergence descending.
    """
    id_list = [i.strip() for i in interview_ids.split(",") if i.strip()] if interview_ids else None
    rows = await repo.get_sme_flagged_turns(interview_ids=id_list)
    return [
        SmeReviewTurn(
            turn_id=r["id"],
            interview_id=r["interview_id"],
            turn_number=r["turn_number"],
            role=r["role"],
            content=r["content"],
            topic=r.get("topic"),
            acoustic_valence=r.get("acoustic_valence"),
            acoustic_arousal=r.get("acoustic_arousal"),
            text_valence=r.get("text_valence"),
            text_acoustic_divergence=r.get("text_acoustic_divergence"),
            sme_flag_reason=r.get("sme_flag_reason"),
            created_at=r.get("created_at", ""),
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Phase 45 — Backfill text-based metadata for existing turns
# ---------------------------------------------------------------------------

@router.post("/backfill-text-meta")
async def backfill_text_metadata(
    repo: Annotated[InterviewRepository, Depends(_repo_dep)] = None,
):
    """Backfill VADER sentiment + hesitation count for respondent turns with no metadata.

    Audio-derived fields (pitch, energy, acoustic emotion) are skipped — original
    audio is no longer available. Text signals are fast to compute from stored content.
    Safe to call multiple times — skips turns that already have text_valence set.
    """
    from src.analysis.voice_features import analyse_text_only

    async with repo._conn.execute(
        """SELECT id, content FROM interview_turns
           WHERE role = 'respondent' AND text_valence IS NULL AND content IS NOT NULL
           ORDER BY id"""
    ) as cur:
        rows = await cur.fetchall()

    updated = 0
    for row in rows:
        turn_id, content = row["id"], row["content"]
        if not (content and content.strip()):
            continue
        try:
            meta = analyse_text_only(content)
            await repo._conn.execute(
                """UPDATE interview_turns
                   SET text_valence=?, hesitation_count=?, message_word_count=?
                   WHERE id=?""",
                (meta.text_valence, meta.hesitation_count, meta.message_word_count, turn_id),
            )
            updated += 1
        except Exception:
            pass

    await repo._conn.commit()
    return {"updated": updated, "skipped": len(rows) - updated}

