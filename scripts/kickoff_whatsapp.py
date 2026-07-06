"""
Kickoff a WhatsApp interview for a respondent.

Usage:
    python3 scripts/kickoff_whatsapp.py +34666278061
    python3 scripts/kickoff_whatsapp.py +34666278061 --force   # replace existing session

--force expires any existing active session and starts fresh.
Without --force, an error is shown if the phone already has an active session.
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.channels.whatsapp.config import load_config
from src.channels.whatsapp.db import WADatabase
from src.channels.whatsapp.turn_engine import TurnEngine
from src.persistence.wa_sessions import WASessionRepository


async def kickoff(phone: str, topics: list[str], max_turns: int = 10, force: bool = False):
    db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")

    async with await WADatabase.open(db_path) as db:
        async with await WASessionRepository.open(db_path) as sessions:
            cfg = load_config()
            engine = TurnEngine(cfg, db, sessions)
            try:
                result = await engine.kickoff(
                    phone=phone,
                    topics=topics,
                    max_turns=max_turns,
                    respondent_tz="Europe/Madrid",
                    force=force,
                )
            except ValueError as e:
                print(f"\n✗ {e}")
                print("\nRun with --force to replace the existing session.")
                sys.exit(1)

    print(f"\n✓ Session created!")
    print(f"  interview_id: {result['interview_id']}")
    print(f"  phone:        {result['phone']}")
    print(f"  status:       {result['status']}")
    print(f"\n→ Invite sent. Ask {phone} to reply START to begin.")
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]

    phone = args[0] if args else "+34666278061"
    topics = [
        "specialty pet food brand perception",
        "premium pricing willingness",
        "natural ingredient trust",
        "purchase decision drivers",
    ]
    asyncio.run(kickoff(phone, topics, max_turns=8, force=force))
