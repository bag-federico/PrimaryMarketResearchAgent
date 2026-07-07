"""
WhatsApp session expiry sweeper (Phase 40e).

Runs as a background asyncio task every SWEEP_INTERVAL_SECONDS (default 900s / 15min).
Finds sessions past idle_expires_at, transitions them to 'expired', and optionally
sends a courtesy template. Idempotent: re-running on already-expired sessions is safe.

Also handles retention purge: deletes wa_inbound_dedup and wa_outbound_log rows
older than WHATSAPP_RETENTION_DAYS (default 90 days).
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_SECONDS = int(os.environ.get("WHATSAPP_SWEEP_INTERVAL", "900"))
_DEFAULT_RETENTION_DAYS = 90


class ExpirySweeper:
    """Background task that expires idle sessions and purges old log rows."""

    def __init__(self, db_path: str | None = None, interval: int = SWEEP_INTERVAL_SECONDS) -> None:
        self._db_path = db_path
        self._interval = interval
        self._task: asyncio.Task | None = None
        self._running = False

    def start(self) -> None:
        """Start the background sweep loop (idempotent)."""
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="whatsapp-sweeper")
        logger.info("WhatsApp expiry sweeper started (interval=%ds)", self._interval)

    def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.sweep_once()
            except Exception:
                logger.exception("Sweeper error (continuing)")
            await asyncio.sleep(self._interval)

    async def sweep_once(self) -> dict[str, int]:
        """Run one sweep cycle. Returns counts of actions taken."""
        expired_ids = await self._expire_idle_sessions()
        dedup_deleted = await self._purge_dedup()
        outbound_deleted = await self._purge_outbound()

        if expired_ids or dedup_deleted or outbound_deleted:
            logger.info(
                "Sweep: expired=%d dedup_purged=%d outbound_purged=%d",
                len(expired_ids), dedup_deleted, outbound_deleted,
            )

        return {
            "expired": len(expired_ids),
            "dedup_deleted": dedup_deleted,
            "outbound_deleted": outbound_deleted,
        }

    async def _expire_idle_sessions(self) -> list[str]:
        from src.persistence.wa_sessions import WASessionRepository
        async with await WASessionRepository.open(self._db_path) as repo:
            expired = await repo.expire_idle()
        return expired

    async def _purge_dedup(self) -> int:
        """Delete wa_inbound_dedup rows older than RETENTION_DAYS."""
        import aiosqlite
        retention = int(os.environ.get("WHATSAPP_RETENTION_DAYS", str(_DEFAULT_RETENTION_DAYS)))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention)).isoformat()
        path = self._db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        try:
            async with aiosqlite.connect(path) as conn:
                cursor = await conn.execute(
                    "DELETE FROM wa_inbound_dedup WHERE received_at < ?", (cutoff,)
                )
                await conn.commit()
                return cursor.rowcount
        except Exception:
            logger.debug("dedup purge skipped (table may not exist yet)")
            return 0

    async def _purge_outbound(self) -> int:
        """Delete wa_outbound_log rows older than RETENTION_DAYS."""
        import aiosqlite
        retention = int(os.environ.get("WHATSAPP_RETENTION_DAYS", str(_DEFAULT_RETENTION_DAYS)))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention)).isoformat()
        path = self._db_path or os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
        try:
            async with aiosqlite.connect(path) as conn:
                cursor = await conn.execute(
                    "DELETE FROM wa_outbound_log WHERE sent_at < ?", (cutoff,)
                )
                await conn.commit()
                return cursor.rowcount
        except Exception:
            logger.debug("outbound purge skipped (table may not exist yet)")
            return 0


# Module-level singleton
_sweeper: ExpirySweeper | None = None


def get_sweeper(db_path: str | None = None) -> ExpirySweeper:
    global _sweeper
    if _sweeper is None:
        _sweeper = ExpirySweeper(db_path=db_path)
    return _sweeper


def reset_sweeper() -> None:
    global _sweeper
    if _sweeper:
        _sweeper.stop()
    _sweeper = None
