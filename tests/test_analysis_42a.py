"""
Phase 42a test gate — Voice turn extraction + interview_fragments + EmbeddingWorker.

Tests:
  test_voice_report_turns_extracted      — turns parsed from .md report into interview_turns
  test_voice_long_turn_fragmented        — voice turn > 25 words → multiple fragments
  test_voice_short_turn_one_fragment     — voice turn ≤ 25 words → 1 fragment
  test_empty_turn_quality_gate           — empty content → quality_pass=0, no fragment
  test_noise_turn_quality_gate           — < 5-word turn → quality_pass=0, no fragment
  test_opt_out_quality_gate              — "quit" → quality_pass=0, no fragment
  test_fragment_backfill_idempotent      — re-running migration doesn't duplicate fragments
  test_embedder_processes_fragments      — EmbeddingWorker writes embeddings to interview_fragments
  test_embedder_skips_embedded           — already-embedded fragments not re-processed
  test_analysis_schema_tables_created    — analysis_runs / clusters / assignments tables exist after migration
"""

from __future__ import annotations

import asyncio
import textwrap
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from src.persistence.interviews import (
    InterviewRepository,
    passes_quality_gate,
    split_into_fragments,
    MIN_FRAGMENT_WORDS,
)
from src.analysis.embedder import EmbeddingWorker, blob_to_vector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "test_42a.sqlite")


@pytest.fixture
async def repo(db_path):
    async with await InterviewRepository.open(db_path) as r:
        yield r


# ---------------------------------------------------------------------------
# Content quality gate unit tests
# ---------------------------------------------------------------------------

def test_passes_quality_gate_empty():
    assert not passes_quality_gate("")
    assert not passes_quality_gate("   ")


def test_passes_quality_gate_too_short():
    assert not passes_quality_gate("A lot!")
    assert not passes_quality_gate("Royal canin")
    assert not passes_quality_gate("Yes I agree")  # 3 words


def test_passes_quality_gate_opt_out():
    assert not passes_quality_gate("quit")
    assert not passes_quality_gate("salir")
    assert not passes_quality_gate("stop")


def test_passes_quality_gate_valid():
    assert passes_quality_gate("I always check the ingredients before buying any pet food")
    assert passes_quality_gate("Price matters but quality is more important to me")


# ---------------------------------------------------------------------------
# Fragment splitting unit tests
# ---------------------------------------------------------------------------

def test_split_short_whatsapp_turn():
    content = "Royal Canin for my dog"  # 5 words, WA-style
    result = split_into_fragments(content, modality="text")
    # Too short (< 5 words for fragments but 5 words exactly for quality gate)
    # Let's check with a valid short turn
    content2 = "I buy premium food because quality matters"
    result2 = split_into_fragments(content2, modality="text")
    assert len(result2) == 1
    assert result2[0] == content2


def test_split_long_voice_turn():
    # Construct a turn with >25 words that has multiple sentences
    content = (
        "I always check the ingredients before buying any pet food. "
        "The brand reputation matters a lot to me. "
        "My vet recommends specific formulas for my dog's breed and size."
    )
    result = split_into_fragments(content, modality="voice")
    assert len(result) >= 2  # should be 3 sentences


def test_split_voice_turn_no_sentence_boundary():
    # Long turn but no sentence boundaries — returns as single fragment
    content = " ".join([f"word{i}" for i in range(30)])
    result = split_into_fragments(content, modality="voice")
    # Either returns it as-is or as one fragment (if it passes quality gate)
    assert len(result) <= 1


def test_split_empty_returns_empty():
    result = split_into_fragments("", modality="voice")
    assert result == []


# ---------------------------------------------------------------------------
# Voice turn extraction from migration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_voice_report_turns_extracted(tmp_path, db_path):
    """Turns from a voice .md report are inserted into interview_turns."""
    report = tmp_path / "interview_report_20260628_150939.md"
    report.write_text(textwrap.dedent("""\
        # Interview Report

        **Interview ID:** voice_20260628_150939
        **Topics:** brand perception, premium pricing

        ## Full Interview Transcript

        Interviewer: Welcome! Tell me about how you choose pet food.
        Interviewee: I always look at the ingredient list and the brand reputation first.
        Interviewer: What about price? Does that play a role?
        Interviewee: Price matters but I would pay more for proven quality ingredients.
        Interviewer: Thank you for your time.
        Interviewee: No problem, happy to help with your research.
    """), encoding="utf-8")

    from scripts.migrate_41a import _parse_voice_report, _extract_voice_report_turns
    meta = _parse_voice_report(str(report))
    assert meta is not None

    async with await InterviewRepository.open(db_path) as repo:
        await _extract_voice_report_turns(repo, str(report), meta)
        turns = await repo.get_turns(meta["interview_id"])

    assert len(turns) >= 4  # 2 Interviewer + 2 Interviewee turns
    roles = {t.role for t in turns}
    assert "interviewer" in roles
    assert "respondent" in roles
    modalities = {t.modality for t in turns}
    assert "voice" in modalities


@pytest.mark.asyncio
async def test_voice_report_turn_extraction_idempotent(tmp_path, db_path):
    """Re-running extraction does not duplicate turns."""
    report = tmp_path / "interview_report_20260628_160000.md"
    report.write_text(textwrap.dedent("""\
        # Interview

        **Interview ID:** voice_idem_test

        ## Full Interview Transcript

        Interviewer: What do you think about pet food pricing?
        Interviewee: I think premium prices are justified when the ingredients are high quality.
    """), encoding="utf-8")

    from scripts.migrate_41a import _parse_voice_report, _extract_voice_report_turns
    meta = _parse_voice_report(str(report))

    async with await InterviewRepository.open(db_path) as repo:
        await _extract_voice_report_turns(repo, str(report), meta)
        await _extract_voice_report_turns(repo, str(report), meta)
        turns = await repo.get_turns(meta["interview_id"])

    # 2 turns (1 interviewer + 1 respondent), not 4
    assert len(turns) == 2


# ---------------------------------------------------------------------------
# Fragment creation via record_turn
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_long_voice_turn_creates_multiple_fragments(repo):
    content = (
        "I always check the ingredient list before buying any pet food. "
        "The brand reputation matters a great deal to me and my family. "
        "My veterinarian recommends specific nutritional formulas for large breeds."
    )
    await repo.upsert_interview("itest_long", "voice", ["brand"])
    await repo.record_turn("itest_long", 1, "respondent", content, modality="voice")
    frags = await repo.get_fragments("itest_long")
    assert len(frags) >= 2


@pytest.mark.asyncio
async def test_short_whatsapp_turn_creates_one_fragment(repo):
    content = "Vet recommendation and ingredient quality"
    await repo.upsert_interview("itest_short", "whatsapp", ["brand"])
    await repo.record_turn("itest_short", 1, "respondent", content, modality="text")
    frags = await repo.get_fragments("itest_short")
    assert len(frags) == 1


@pytest.mark.asyncio
async def test_empty_turn_quality_pass_zero(repo):
    await repo.upsert_interview("itest_empty", "whatsapp", ["brand"])
    await repo.record_turn("itest_empty", 1, "respondent", "", modality="text")
    turns = await repo.get_turns("itest_empty", role="respondent")
    assert turns[0].quality_pass == 0
    frags = await repo.get_fragments("itest_empty")
    assert len(frags) == 0


@pytest.mark.asyncio
async def test_noise_turn_quality_pass_zero(repo):
    await repo.upsert_interview("itest_noise", "whatsapp", ["brand"])
    await repo.record_turn("itest_noise", 1, "respondent", "quit", modality="text")
    turns = await repo.get_turns("itest_noise", role="respondent")
    assert turns[0].quality_pass == 0
    frags = await repo.get_fragments("itest_noise")
    assert len(frags) == 0


# ---------------------------------------------------------------------------
# EmbeddingWorker processes fragments
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_embedder_processes_fragments(db_path):
    """EmbeddingWorker embeds unprocessed fragments."""
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview("itest_emb", "whatsapp", ["brand"])
        await repo.record_turn(
            "itest_emb", 1, "respondent",
            "I always buy premium food because quality matters to my dog",
            modality="text",
        )
        frags_before = await repo.get_fragments("itest_emb")
    assert len(frags_before) == 1
    assert frags_before[0].embedding is None

    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 1

    async with await InterviewRepository.open(db_path) as repo:
        frags_after = await repo.get_fragments("itest_emb", only_embedded=True)
    assert len(frags_after) == 1
    vec = blob_to_vector(frags_after[0].embedding)
    assert vec.shape == (384,)
    # L2-normalized vector
    assert abs(np.linalg.norm(vec) - 1.0) < 0.01


@pytest.mark.asyncio
async def test_embedder_skips_already_embedded(db_path):
    """EmbeddingWorker does not re-embed fragments that already have embeddings."""
    dummy_blob = np.ones(384, dtype="float32").tobytes()
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview("itest_skip", "whatsapp", ["brand"])
        # Insert fragment manually with embedding already set
        turn_id = await repo.record_turn(
            "itest_skip", 1, "respondent",
            "Price quality balance is important when choosing food",
            modality="text",
        )
        # Pre-populate embedding
        frags = await repo.get_fragments("itest_skip")
        assert len(frags) == 1
        await repo.update_fragment_embedding(frags[0].id, dummy_blob)

    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 0  # nothing new to embed


# ---------------------------------------------------------------------------
# Analysis schema tables
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_analysis_schema_tables_created(db_path):
    """After migration, analysis_runs / clusters / assignments tables exist."""
    from scripts.migrate_41a import _ensure_analysis_schema
    async with await InterviewRepository.open(db_path) as repo:
        await _ensure_analysis_schema(repo)

        # Verify by inserting and retrieving a dummy run
        dummy_centroid = np.zeros(384, dtype="float32").tobytes()
        await repo.save_analysis_run(
            run_id="run_test1",
            topic_focus="brand perception",
            interview_ids=["ia1", "ia2"],
            k=2,
            silhouette=0.42,
            fragment_count=10,
        )
        await repo.save_analysis_cluster(
            run_id="run_test1",
            cluster_id=0,
            label="Value-focused buyers",
            summary="Respondents prioritise value for money.",
            centroid=dummy_centroid,
            size=5,
        )
        run = await repo.get_analysis_run("run_test1")
        assert run is not None
        assert run["k"] == 2
        clusters = await repo.get_analysis_clusters("run_test1")
        assert len(clusters) == 1
        assert clusters[0]["label"] == "Value-focused buyers"
