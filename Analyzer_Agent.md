# Analyzer Agent — Key Concepts & Design Rationale

> This document captures the analytical concepts, architectural decisions, and algorithmic rationale behind the Phase 41–42 analysis system for the PrimaryMarketResearchAgent. Written from the perspective of an AI specialist who designed and implemented the system.

---

## 1. The Core Problem: What Is a Valid Insight?

A market research insight is not a single respondent's opinion — it is a **pattern across respondents**. The system formalises this as:

> "A valid insight is a trend of connected inputs."

Operationally:
- **Connected inputs** = fragments assigned to the same semantic cluster (cosine distance < 0.45 to centroid)
- **Trend** = cluster membership grows, persists, or newly appears across at least two distinct time periods
- **Valid** = ≥ 2 distinct respondents, meets quality gate (≥ 5 words, non-noise content)

This definition rules out:
- Single-respondent anecdotes (no corroboration)
- Noise turns ("quit", "can you hear me", one-word responses)
- Cluster artefacts from embedding dilution (addressed by fragmentation)

---

## 2. The Embedding Unit Problem: Why Fragments, Not Turns

### The Dilution Problem

Voice interview respondents produce multi-sentence answers (25–41 words per turn). Measuring intra-turn sentence similarity on real voice data revealed:

| Turn | Words | Sentences | Intra-turn similarity |
|------|-------|-----------|----------------------|
| 1 | 41 | 2 | **0.113** |
| 2 | 26 | 2 | **0.113** |
| 3 | 26 | 3 | **0.172** |
| 4 | 41 | 6 | **0.061** |

Intra-turn similarity (0.06–0.17) is **lower** than the typical inter-cluster distance (0.30–0.50). This means that a single voice turn covers semantically diverse topics. Embedding the whole turn produces a vector that accurately represents *no* single topic — it averages them into a "semantic centroid" that sits between clusters and clusters poorly.

WhatsApp respondents, by contrast, produce 1–10 word replies that are already single-concept units. No splitting needed.

### The Fragment Architecture

The `interview_fragments` table is the canonical embedding unit:

```
interview_turns → interview_fragments (1:N for voice, 1:1 for WA)
```

**Fragmentation rules:**
- **WhatsApp turn** (`word_count ≤ 25`): 1 turn → 1 fragment
- **Voice turn** (`word_count > 25`): sentence boundary split (`(?<=[.!?])\s+`), keep fragments ≥ 5 words
- **Cap**: max 10 fragments per turn (prevents long voice monologues from inflating cluster sizes)

### Why This Matters for Clustering

With whole-turn embedding, a voice respondent who says *"I trust the brand AND the price is reasonable AND my vet recommends it"* contributes one diluted vector. With fragmentation, the same respondent contributes three distinct fragments — one for each concept — each assigned to its own semantically appropriate cluster.

---

## 3. Content Quality Gate: Mandatory Pre-Filter

Real WhatsApp interview data showed:
- **34% of turns had empty content** (respondents simply did not reply to several questions)
- **24% were noise turns**: "Quit", "Can you hear me now?", "do you speak Spanish", "can you create a Python script", "A lot!", "It influences a lot of" (truncated)

Without filtering, these contaminate every cluster. The mandatory quality gate:

1. `len(content.strip()) == 0` → **exclude** (empty)
2. `word_count(content) < 5` → **exclude** (too short to be meaningful)
3. `content.strip().lower() in OPT_OUT_KEYWORDS` → **exclude** (session artefacts)

Turns that fail the gate are stored in `interview_turns` with `quality_pass = 0`. They are **never** fragmented or embedded, and are excluded from all clustering and analysis queries. They remain in the DB for audit purposes.

---

## 4. Clustering Algorithm: Why Agglomerative

The system uses **agglomerative clustering with cosine distance and average linkage** (`sklearn.AgglomerativeClustering(metric='cosine', linkage='average')`).

### Choice Rationale

| Property | Agglomerative | UMAP + HDBSCAN |
|-----------|---------------|----------------|
| Determinism | ✅ Fully deterministic | ❌ UMAP has random seed sensitivity |
| Dependencies | `scikit-learn` (already transitive) | UMAP + HDBSCAN (new deps) |
| Scale fit | ✅ Works well at 10–200 turns | ✅ Better at 10K+ |
| Noise handling | Manual (min_cluster_size) | ✅ Built-in |
| Cross-run comparison | ✅ Centroid-based (stable vectors) | ❌ Labels unstable across runs |

**Determinism is the critical property.** Cross-run temporal comparison requires that identical inputs produce identical cluster centroids. UMAP's non-determinism would produce different centroid vectors on identical data, making run-to-run comparison meaningless.

### k Selection

The system auto-selects `k` (number of clusters) using **silhouette score**:
- Try k = 2 to min(max_clusters, N // min_cluster_size)
- Keep the k that maximises silhouette score
- If best silhouette < 0.15 → return single cluster ("not enough structure to split")
- Confirmed silhouette on real data: **0.368 at k=5** (well above threshold)

### Centroid Persistence

Each cluster's L2-normalised centroid (384-dim float32) is stored in `analysis_clusters.centroid`. This enables:
1. **Incremental assignment** (Phase 42c): new interviews assigned without re-clustering
2. **Cross-run comparison** (Phase 42d): cosine similarity between centroids across runs

---

## 5. Embedding Model: all-MiniLM-L6-v2

The system uses `sentence-transformers/all-MiniLM-L6-v2`:
- 384-dimensional output vectors (1536 bytes per fragment as float32 BLOB)
- CPU-friendly, runs in ~80ms per sentence on Apple Silicon
- Already in use for semantic topic matching in `src/nodes.py`
- L2-normalisation at encode time → cosine similarity = dot product (faster at query time)

Embeddings are stored as raw `BLOB` in SQLite — no vector extension needed. Cosine similarity computed in Python via `numpy` dot product at query time.

**Write-behind pattern**: The `EmbeddingWorker` runs as a background asyncio task (60s interval), processes up to 50 unembedded fragments per cycle, and never blocks the interview turn loop.

---

## 6. Temporal Analysis: How Trends Are Detected

### Two-Period Minimum

All trend detection requires ≥ 2 distinct time buckets. If only 1 period exists, the system returns a "static snapshot" with trend badges disabled.

**Current data state (2026-07-08):**
- WhatsApp sessions: 2026-07-07 only (1 period)
- Voice sessions (after Phase 42a migration): 2026-06-28 (2nd period)
- **Phase 42a enables trend analysis** by surfacing the June voice data

### Time Buckets

Three granularities:
- `day` — useful during active data collection (multiple sessions per day)
- `week` — default; balances granularity with sample size (ISO week format: `2026-W27`)
- `month` — long-running studies (`2026-07`)

### Trend Classification

Per cluster, per time series:

| Pattern | Label | Condition |
|---------|-------|-----------|
| First appears in last bucket | `emerging` | `first_seen_idx == last_bucket_idx` |
| Gap (zero bucket) then reappears | `recurring` | Zero between first and last non-zero idx |
| Count increases by >20% | `growing` | `last_count > prev_count × 1.2` |
| Count drops below min_support | `fading` | `last_count < prev_count × 0.8` AND `last_count < min_support` |
| ≥ 3 consecutive non-zero buckets | `stable` | `len(non_zero_indices) >= 3` |

### Validity Gate

An insight is only surfaced if its **maximum fragment count in any single bucket ≥ min_support** (default: 2). This filters single-respondent signals that may be noise.

Support score: `min(1.0, max_count / 5)` — 5 fragments = full support (1.0).

---

## 7. Cross-Run Comparison: Detecting New vs Stable Clusters

When comparing two runs (reference run T vs new run T+1), each cluster in T+1 is matched against all clusters in T by centroid cosine similarity:

| Similarity | Status | Meaning |
|------------|--------|---------|
| ≥ 0.90 | `stable` | Same perspective across both time periods |
| 0.65 – 0.90 | `drifting` | Related perspective but evolved (e.g. broadened, narrowed) |
| < 0.65 | `new` | Emerging perspective not present in reference run |

**Threshold rationale:**
- Cosine similarity on identical data: 0.41–0.85 (empirically measured)
- 0.65 was chosen as the minimum to call "recognisably the same cluster"
- 0.90 for "stable" separates genuinely stable clusters from drifting ones

This enables **longitudinal insight tracking** without re-clustering the full corpus — new interviews are assigned by nearest-centroid distance (O(N × K)), then compared against stored centroids.

---

## 8. The Reference Run Architecture

### Why Not Re-Cluster Each Time

Sliding-window clustering produces inconsistent labels across windows. If the same group of respondents produces different clusters in different clustering runs (due to new data changing the optimization), you cannot track whether a trend is real or an artefact.

### The Correct Design

1. **Reference run**: cluster once to establish stable centroid vectors (`POST /api/analysis/run/persist` or `POST /api/analysis/trends/run`)
2. **Assignment**: new interviews → nearest centroid (O(N×K), not O(N²)) via `POST /api/analysis/assign`
3. **Comparison**: run-to-run centroid similarity to surface newly emerging clusters

New patterns surface as:
- "Fringe" assignments (`is_fringe = True`, distance > 0.45) — turns that don't fit any existing cluster
- New clusters when comparing runs (status = `new`, sim < 0.65)

---

## 9. LLM Integration: Labels and Fallback

### When LM Studio Is Running

For each cluster, the system calls:
1. `summarize_cluster(representative_quotes, topic)` → 1–2 sentence cluster summary
2. `label_cluster(summary, topic)` → 3–6 word label

For the overall analysis:
3. `summarize_overall(cluster_summaries, topic, n_interviews)` → executive summary

Model: `qwen3.6-35b-a3b-mlx` at `http://127.0.0.1:1234/v1`. Latency: ~2–8s per label.

### When LM Studio Is Unavailable (Health Check)

Before every trend analysis run, the system checks `GET http://127.0.0.1:1234/v1/models` with a 3-second timeout. If unreachable:
- Label = top representative quote (closest fragment to centroid), truncated to 60 chars
- Summary = `""` (empty)
- `llm_available: false` in API response
- UI shows yellow warning banner

---

## 10. Data Flow: End-to-End

```
Interview session (voice or WhatsApp)
  ↓
interview_turns (one row per role per turn)
  ↓ [quality gate: ≥5 words, non-empty, non-noise]
  ↓ [voice: sentence split; WA: whole turn]
interview_fragments (one row per semantic unit)
  ↓ [EmbeddingWorker: 60s polling, batch 50]
interview_fragments.embedding (384-dim float32 BLOB)
  ↓
cluster_fragments() → clusters with centroids
  ↓ [persist to analysis_runs, analysis_clusters]
assign_fragments_to_run() → fragment_cluster_assignments
  ↓
compute_timeline() → {bucket: cluster_weights}
  ↓
score_insights() → [{trend, support_score, first_seen, ...}]
  ↓
compare_runs() → [{status: new|stable|drifting, similarity}]
  ↓
POST /api/analysis/trends/run → TrendResult
  ↓
TrendDashboard.tsx → InsightCard + TrendTimeline
```

---

## 11. Database Schema (Phase 42)

```sql
-- Canonical embedding unit (replaces interview_turns.embedding as embedding source)
interview_fragments(
    id, turn_id, interview_id, fragment_idx,
    content, embedding BLOB, created_at
)

-- One row per clustering run
analysis_runs(
    run_id TEXT PK, created_at, topic_focus,
    interview_ids TEXT (JSON), k, silhouette,
    fragment_count, llm_available
)

-- One row per cluster per run, with stored centroid
analysis_clusters(
    id, run_id, cluster_id, label, summary,
    centroid BLOB (384-dim L2-normalised float32), size
)

-- Fragment → cluster assignments
fragment_cluster_assignments(
    fragment_id, run_id, cluster_id,
    distance REAL, is_fringe INTEGER
)
```

**Key design decisions:**
- `centroid BLOB` is L2-normalised at storage time — dot product = cosine similarity at query time
- `distance` is cosine distance (1 − similarity), not similarity — lower = closer
- `is_fringe = 1` when distance > 0.45 — these are excluded from trend scoring
- Fringe fragments are still stored (for future analysis when more data makes them cluster-worthy)

---

## 12. API Contract (Phase 42 Endpoints)

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/api/analysis/run/persist` | Cluster fragments, persist run + centroids |
| `POST` | `/api/analysis/assign` | Assign new interviews to existing run centroids |
| `POST` | `/api/analysis/trends/run` | Full trend analysis: cluster + assign + score |
| `GET` | `/api/analysis/trends/{run_id}` | Retrieve persisted run + clusters |
| `GET` | `/api/analysis/trends/{run_id}/timeline` | Time-bucketed cluster counts |
| `POST` | `/api/analysis/trends/compare` | Compare two runs → ClusterDelta |

---

## 13. Researcher UI Design Principles

### Two Analysis Modes

**Static Analysis** (Phase 41 — existing):
- Researcher selects interviews + topic → one-shot clustering → executive summary + cluster cards
- No temporal tracking; useful for ad-hoc analysis of a single data collection wave

**Trend Tracker** (Phase 42 — new):
- Cluster ALL respondent fragments across selected interviews
- Topic is optional ("discovery mode" = all fragments, "focus mode" = filter by topic)
- Timeline view: horizontal bar chart, one row per cluster, one column per time bucket
- Insight cards with trend badges (🌱 Emerging, 📈 Growing, 📊 Stable, 📉 Fading, 🔁 Recurring)
- Run comparison: paste an older run_id to get a ClusterDelta

### Why Discovery Mode Matters

In traditional market research, the researcher must pre-specify topics to analyse. Discovery mode removes this constraint — the algorithm finds themes automatically. Validated on real data: silhouette 0.368 at k=5 with no topic filter, producing three meaningful clusters (price-quality trade-off, vet/formula recommendation, ingredient/brand perception) without the researcher naming any of them.

---

## 14. Known Limitations and Future Work

| Limitation | Current state | Planned improvement |
|-----------|---------------|---------------------|
| Topic assignment on voice turns | Whole-interview label only (migration can't assign per-turn topics from .md reports) | Future: fragment-level topic labelling via LLM |
| Temporal data (2026-07-08) | 2 periods after Phase 42a migration (June + July) | Grows naturally as interviews accumulate |
| Fragment count per analysis | Max 200 per run (warn researcher if hit) | Streaming or batched clustering for larger datasets |
| Centroid comparison across LLM model changes | Labels are non-comparable; centroid similarity is the stable signal | Document: never rely on label text for cross-run matching |
| Voice turn topic labels | `NULL` for backfilled turns | Acceptable for V1; use topic field as optional filter only |
| Single-respondent signals | Shown with "weak signal" warning if support < 2 | Configurable `min_support` per analysis run |

---

*This document was generated by Claude Sonnet 4.6 acting as AI specialist after completing the Phase 42 implementation. Last updated: 2026-07-08.*
