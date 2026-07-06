#!/usr/bin/env python3
"""
Idempotent migration script for Phase 40a.

Creates:
  - data/ directory
  - SQLite database with LangGraph checkpoint tables (via AsyncSqliteSaver.setup())
  - wa_sessions table and partial unique index

Safe to run multiple times — all DDL uses CREATE IF NOT EXISTS.

Usage:
    python3 scripts/migrate_40a.py [--db-path ./data/checkpoints.sqlite]
"""

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def run(db_path: str) -> None:
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from src.persistence.wa_sessions import _DDL as WA_DDL
    from src.channels.whatsapp.db import _DDL as WA_DB_DDL

    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    print(f"[migrate_40a] Database: {db_path}")

    # 1. LangGraph checkpoint tables (WAL + checkpoints + writes)
    async with aiosqlite.connect(db_path) as conn:
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        print("[migrate_40a] ✓ LangGraph checkpoint tables ready")

        # 2. wa_sessions table + partial unique index
        await conn.executescript(WA_DDL)
        await conn.commit()
        print("[migrate_40a] ✓ wa_sessions table ready")

        # 3. wa_inbound_dedup + wa_outbound_log (Phase 40b)
        await conn.executescript(WA_DB_DDL)
        await conn.commit()
        print("[migrate_40a] ✓ wa_inbound_dedup and wa_outbound_log tables ready")

    print("[migrate_40a] Migration complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 40a DB migration")
    parser.add_argument(
        "--db-path",
        default=os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite"),
        help="Path to the SQLite database file",
    )
    args = parser.parse_args()
    asyncio.run(run(args.db_path))


if __name__ == "__main__":
    main()
