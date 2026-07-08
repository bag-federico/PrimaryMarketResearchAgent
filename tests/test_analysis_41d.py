"""
Phase 41d test gate — Embedding pipeline.

Tests:
  test_encode_produces_blobs          — _encode_texts returns float32 blobs
  test_embedding_dimension            — embeddings are 384-dim (all-MiniLM-L6-v2)
  test_cosine_similarity_identical    — same text → similarity ≈ 1.0
  test_cosine_similarity_unrelated    — unrelated texts → similarity < 0.9
  test_blob_to_vector_roundtrip       — serialize → deserialize is lossless
  test_process_batch_embeds_turns     — batch run populates embedding column
  test_process_batch_skips_embedded   — already-embedded turns not reprocessed
  test_process_batch_interviewer_skip — interviewer turns not embedded
  test_worker_start_stop              — start/stop without error
  test_worker_noop_when_no_turns      — batch with empty DB returns 0
"""

from __future__ import annotations

import os
import struct
import uuid

import numpy as np
import pytest

from src.analysis.embedder import (
    EmbeddingWorker,
    _encode_texts,
    blob_to_vector,
    cosine_similarity,
)
from src.persistence.interviews import InterviewRepository


@pytest.fixture
async def db_path(tmp_path):
    return str(tmp_path / "test_41d.sqlite")


@pytest.fixture
async def repo(db_path):
    async with await InterviewRepository.open(db_path) as r:
        yield r


# ---------------------------------------------------------------------------
# Encoding unit tests
# ---------------------------------------------------------------------------

def test_encode_produces_blobs():
    blobs = _encode_texts(["Hello world", "Test sentence"])
    assert len(blobs) == 2
    for b in blobs:
        assert isinstance(b, bytes)
        assert len(b) % 4 == 0  # float32 aligned


def test_embedding_dimension():
    blobs = _encode_texts(["some text"])
    dim = len(blobs[0]) // 4
    assert dim == 384  # all-MiniLM-L6-v2 output dimension


def test_blob_to_vector_roundtrip():
    original = np.array([0.1, 0.2, 0.3, 0.4], dtype="float32")
    blob = original.tobytes()
    recovered = blob_to_vector(blob)
    np.testing.assert_array_almost_equal(original, recovered)


def test_cosine_similarity_identical():
    blobs = _encode_texts(["I love this product very much"])
    sim = cosine_similarity(blobs[0], blobs[0])
    assert sim == pytest.approx(1.0, abs=1e-5)


def test_cosine_similarity_unrelated():
    blobs = _encode_texts(["I love premium pet food", "The weather is nice today"])
    sim = cosine_similarity(blobs[0], blobs[1])
    # Unrelated texts should have low similarity (< 0.7 is a safe bound)
    assert sim < 0.7


def test_cosine_similarity_similar():
    blobs = _encode_texts([
        "The price is too high for this product",
        "I think it costs too much",
    ])
    sim = cosine_similarity(blobs[0], blobs[1])
    # Semantically similar → high similarity
    assert sim > 0.5


# ---------------------------------------------------------------------------
# EmbeddingWorker integration tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_batch_embeds_turns(db_path):
    """Phase 42a: EmbeddingWorker now embeds interview_fragments (not interview_turns)."""
    iid = f"test_{uuid.uuid4().hex[:8]}"
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "whatsapp", ["brand"])
        # Use content ≥ 5 words so it passes quality gate and creates fragments
        await repo.record_turn(iid, 1, "respondent", "I really enjoy this premium brand quality.")
        await repo.record_turn(iid, 3, "respondent", "The price feels right for my budget needs.")

    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 2  # 2 fragments embedded (one per turn, WA modality = 1 fragment each)

    async with await InterviewRepository.open(db_path) as repo:
        frags = await repo.get_fragments(iid, only_embedded=True)

    assert len(frags) == 2
    for f in frags:
        assert f.embedding is not None
        vec = blob_to_vector(f.embedding)
        assert vec.shape == (384,)


@pytest.mark.asyncio
async def test_process_batch_skips_already_embedded(db_path):
    """Fragments already embedded are not re-processed."""
    iid = f"test_{uuid.uuid4().hex[:8]}"
    fake_blob = np.zeros(384, dtype="float32").tobytes()

    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "whatsapp", ["brand"])
        # First turn: long enough to pass quality gate → creates 1 fragment
        await repo.record_turn(iid, 1, "respondent", "This brand quality is already worth it.")
        # Pre-embed its fragment
        frags = await repo.get_fragments(iid)
        assert len(frags) == 1
        await repo.update_fragment_embedding(frags[0].id, fake_blob)

        # Second turn: new, unembedded fragment
        await repo.record_turn(iid, 3, "respondent", "The new pricing strategy feels justified here.")

    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 1  # only the new fragment


@pytest.mark.asyncio
async def test_process_batch_interviewer_skip(db_path):
    iid = f"test_{uuid.uuid4().hex[:8]}"
    async with await InterviewRepository.open(db_path) as repo:
        await repo.upsert_interview(iid, "voice", ["brand"])
        await repo.record_turn(iid, 2, "interviewer", "What do you think about X?")

    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 0  # interviewer turns are not embedded


@pytest.mark.asyncio
async def test_worker_noop_when_no_turns(db_path):
    worker = EmbeddingWorker(db_path=db_path)
    count = await worker.process_batch()
    assert count == 0


@pytest.mark.asyncio
async def test_worker_start_stop():
    import asyncio
    worker = EmbeddingWorker(db_path="/tmp/nonexistent_41d_test.sqlite", interval=9999)
    worker.start()
    assert worker._task is not None
    assert not worker._task.done()
    worker.stop()
    await asyncio.sleep(0.05)
    # Task should be cancelling / done
    assert worker._task.cancelled() or worker._task.done()
