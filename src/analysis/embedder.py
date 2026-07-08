"""
Embedding pipeline for respondent fragments (Phase 41d / 42a).

EmbeddingWorker runs as a background asyncio.Task. Every 60 seconds it:
  1. Fetches up to 50 interview_fragments with no embedding
  2. Encodes them in a thread pool (never blocks event loop)
  3. Writes float32 BLOBs back to interview_fragments.embedding

Phase 42a: switched from interview_turns to interview_fragments as the
embedding unit.  Voice turns > 25 words are sentence-split at record time,
so each fragment embeds independently — preventing semantic dilution when
a single turn covers multiple topics (intra-turn sentence similarity
measured at 0.06–0.17 on real data).

The SentenceTransformer model is loaded lazily on first batch (~2s) and
cached in memory for the process lifetime.
"""

from __future__ import annotations

import asyncio
import logging
import os

logger = logging.getLogger(__name__)

_MODEL_NAME = "all-MiniLM-L6-v2"
_BATCH_SIZE = 32
_POLL_INTERVAL = 60  # seconds between sweep cycles
_MAX_PER_CYCLE = 50

_model = None  # lazy-loaded SentenceTransformer


def _load_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformers model: %s", _MODEL_NAME)
        _model = SentenceTransformer(_MODEL_NAME)
        logger.info("Model loaded.")
    return _model


def _encode_texts(texts: list[str]) -> list[bytes]:
    """Encode texts → list of float32 blobs. Runs in thread pool."""
    model = _load_model()
    vectors = model.encode(
        texts,
        batch_size=_BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return [v.astype("float32").tobytes() for v in vectors]


def blob_to_vector(blob: bytes):
    """Deserialize a float32 BLOB back to a numpy array."""
    import numpy as np
    return np.frombuffer(blob, dtype="float32").copy()


def cosine_similarity(a: bytes, b: bytes) -> float:
    """Cosine similarity between two float32 blobs (already L2-normalized)."""
    import numpy as np
    va = blob_to_vector(a)
    vb = blob_to_vector(b)
    return float(np.dot(va, vb))


class EmbeddingWorker:
    """Background asyncio task that embeds unprocessed interview_fragments."""

    def __init__(self, db_path: str | None = None, interval: int = _POLL_INTERVAL) -> None:
        self._db_path = db_path
        self._interval = interval
        self._task: asyncio.Task | None = None
        self._running = False

    def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="embedding-worker")
        logger.info("EmbeddingWorker started (interval=%ds)", self._interval)

    def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()

    async def _loop(self) -> None:
        while self._running:
            try:
                count = await self.process_batch()
                if count:
                    logger.info("EmbeddingWorker: embedded %d fragments", count)
            except Exception:
                logger.exception("EmbeddingWorker error (continuing)")
            await asyncio.sleep(self._interval)

    async def process_batch(self, limit: int = _MAX_PER_CYCLE) -> int:
        """Embed one batch of unprocessed fragments. Returns count embedded."""
        from src.persistence.interviews import InterviewRepository

        db_path = self._db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        async with await InterviewRepository.open(db_path) as repo:
            fragments = await repo.get_unembedded_fragments(limit=limit)

        if not fragments:
            return 0

        texts = [f.content for f in fragments]
        blobs: list[bytes] = await asyncio.to_thread(_encode_texts, texts)

        async with await InterviewRepository.open(db_path) as repo:
            for frag, blob in zip(fragments, blobs):
                await repo.update_fragment_embedding(frag.id, blob)

        return len(fragments)


# Module-level singleton
_worker: EmbeddingWorker | None = None


def get_embedding_worker(db_path: str | None = None) -> EmbeddingWorker:
    global _worker
    if _worker is None:
        _worker = EmbeddingWorker(db_path=db_path)
    return _worker


def reset_embedding_worker() -> None:
    global _worker
    if _worker:
        _worker.stop()
    _worker = None
