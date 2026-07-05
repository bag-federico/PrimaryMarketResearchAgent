"""
CLI entry point for the Market Research Voice Agent.

Usage:
    python -m src.main                        # defaults: 3 topics, 10 mins
    python -m src.main --topics A,B,C         # custom topics
    python -m src.main --time 15              # 15-minute interview
    python -m src.main --topics "pricing" --time 5
    python -m src.main --voice real           # use microphone/speakers
    python -m src.main --interruptions        # allow user interruptions
    python -m src.main --endpointing 2.0      # set min endpointing delay (s)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime

from dotenv import load_dotenv

from src.graph import run_interview_async


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conduct a live spoken market research interview.",
    )
    parser.add_argument(
        "--topics",
        type=str,
        default=None,
        help='Comma-separated list of research topics (overrides DEFAULT_TOPICS env var).',
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Time budget in minutes (overrides DEFAULT_TIME_MINS env var).",
    )
    parser.add_argument(
        "--voice",
        type=str,
        choices=["mock", "real"],
        default=None,
        help='Voice mode: "mock" (terminal) or "real" (microphone/speakers).',
    )
    parser.add_argument(
        "--interruptions",
        action="store_true",
        default=False,
        help="Allow user interruptions during AI speech (sets VOICE_ALLOW_INTERRUPTIONS=1).",
    )
    parser.add_argument(
        "--endpointing",
        type=float,
        default=None,
        help="Min endpointing delay in seconds — how long silence before STT finalizes "
             "(overrides VOICE_MIN_ENDPOINTING_DELAY).",
    )
    parser.add_argument(
        "--max-endpointing",
        type=float,
        default=None,
        help="Max endpointing delay in seconds — max time to wait for more speech "
             "(overrides VOICE_MAX_ENDPOINTING_DELAY).",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Path for the generated interview report (.md). Default: auto-generated in CWD.",
    )
    parser.add_argument(
        "--auto-report",
        action="store_true",
        default=False,
        help="Always generate a report at the end, even if no conversation data was captured.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to write JSON log file in addition to stdout.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume a previously interrupted interview by thread_id.",
    )
    parser.add_argument(
        "--topic-priority",
        type=str,
        default=None,
        help='Comma-separated topic priority order (e.g., "brand perception,pricing sensitivity,market entry"). '
             'Higher-priority topics are explored first. Overrides TOPIC_PRIORITY_ORDER env var.',
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Hard limit on total interview turns (default: 20). Overrides MAX_INTERVIEW_TURNS env var.",
    )
    parser.add_argument(
        "--max-probes",
        type=int,
        default=None,
        help="Max consecutive probing turns before forcing topic switch or end (default: 2). Overrides MAX_CONSECUTIVE_PROBES env var.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Print the interview graph as a Mermaid diagram and exit.",
    )
    parser.add_argument(
        "--aggregate",
        type=str,
        default=None,
        help="Directory containing interview reports (.md) or states (.json) to aggregate into a consolidated report.",
    )
    parser.add_argument(
        "--aggregate-output",
        type=str,
        default=None,
        help="Output path for the aggregated report (.md). Default: aggregated_report_<timestamp>.md in CWD.",
    )
    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Path to a YAML interview template file with topic-specific sub-questions and settings.",
    )
    parser.add_argument(
        "--report-format",
        type=str,
        default="md",
        choices=["md", "json", "both"],
        help='Report output format: "md" (human-readable, default), "json" (machine-readable), or "both".',
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        default=False,
        help="Skip per-user VAD calibration at interview start. "
             "Uses the default or VOICE_SPEECH_THRESHOLD env var instead.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        default=False,
        help="Run the FastAPI web server instead of a CLI interview. "
             "Starts HTTP + WebSocket server on port 8000.",
    )
    parser.add_argument(
        "--serve-port",
        type=int,
        default=8000,
        help="Port for the web server (default: 8000).",
    )
    return parser.parse_args()


async def main() -> None:
    load_dotenv()
    args = parse_args()

    # Phase 35a: run the FastAPI web server instead of CLI interview
    if args.serve:
        from src import setup_logging

        setup_logging(level=args.log_level, log_file=args.log_file)

        from src.api.server import create_app
        import uvicorn

        app = create_app()
        print(f"\n{'=' * 60}")
        print(f"  MARKET RESEARCH API SERVER")
        print(f"{'=' * 60}")
        print(f"  API docs   : http://localhost:{args.serve_port}/docs")
        print(f"  Health     : http://localhost:{args.serve_port}/health")
        print(f"  Listening  : http://0.0.0.0:{args.serve_port}")
        print(f"{'=' * 60}\n")

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="0.0.0.0",
                port=args.serve_port,
                log_level="info",
            )
        )
        await server.serve()
        return

    # Phase 17a: visualize graph and exit
    if args.visualize:
        from src.nodes import build_interview_graph
        builder = build_interview_graph()
        graph = builder.compile()
        mermaid = graph.get_graph().draw_mermaid()
        print(mermaid)
        print("\nMermaid diagram printed. Save to file with: python -m src.main --visualize > graph.mermaid")
        return

    # Phase 13c: structured logging
    from src import setup_logging

    setup_logging(level=args.log_level, log_file=args.log_file)

    # Phase 18: aggregate interview reports
    if args.aggregate:
        from src.aggregator import (
            _collect_interviews,
            generate_aggregated_report,
            write_aggregated_report,
        )

        interviews = _collect_interviews(args.aggregate)
        if not interviews:
            print(f"[Aggregator] No interview reports found in {args.aggregate}")
            return

        print(f"\n[Aggregator] Found {len(interviews)} interview(s) to aggregate")
        for source, summary in interviews:
            print(f"  - {os.path.basename(source)}: {summary.turn_count} turns, coverage={dict(summary.coverage)}")

        # Infer target topics from first interview
        target_topics = list(interviews[0][1].coverage.keys())

        aggregated = generate_aggregated_report(interviews, target_topics=target_topics)

        output_path = args.aggregate_output or f"aggregated_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        write_aggregated_report(output_path, interviews, aggregated, target_topics=target_topics)

        print(f"\n[Aggregator] Report written to: {os.path.abspath(output_path)}")
        print(f"  Executive Summary: {aggregated.executive_summary[:200]}...")
        print(f"  Consensus topics: {len(aggregated.consensus_findings)}")
        print(f"  Divergent views: {len(aggregated.divergent_views)}")
        print(f"  Common themes: {len(aggregated.common_themes)}")
        return

    # Resolve topics and template
    template = None
    if args.template:
        from src.templates import load_template

        template = load_template(args.template)
        topics = template.topic_names
        if args.time is None:
            time_mins = template.time_allocated_mins
    else:
        if args.topics:
            topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        else:
            topics = None  # fall back to env var in run_interview_async
        time_mins = args.time or float(os.environ.get("DEFAULT_TIME_MINS", "10"))

    # Resolve voice mode
    if args.voice:
        os.environ["VOICE_MODE"] = args.voice

    # Voice configuration flags
    if args.interruptions:
        os.environ["VOICE_ALLOW_INTERRUPTIONS"] = "1"
    if args.endpointing is not None:
        os.environ["VOICE_MIN_ENDPOINTING_DELAY"] = str(args.endpointing)
    if args.max_endpointing is not None:
        os.environ["VOICE_MAX_ENDPOINTING_DELAY"] = str(args.max_endpointing)

    # Phase 15a: topic priority ordering
    if args.topic_priority is not None:
        os.environ["TOPIC_PRIORITY_ORDER"] = args.topic_priority

    # Phase 17: interview flow controls
    if args.max_turns is not None:
        os.environ["MAX_INTERVIEW_TURNS"] = str(args.max_turns)
    if args.max_probes is not None:
        os.environ["MAX_CONSECUTIVE_PROBES"] = str(args.max_probes)

    # Phase 27: skip calibration
    if args.no_calibration:
        os.environ["VOICE_SKIP_CALIBRATION"] = "1"

    print(f"Voice mode: {os.environ.get('VOICE_MODE', 'mock')}")
    print(f"LM Studio: {os.environ.get('LM_STUDIO_URL', 'http://127.0.0.1:1234/v1')}")
    print(f"Model: {os.environ.get('LM_STUDIO_MODEL', 'qwen3.6-35b-a3b-mlx')}")
    print(f"Interruptions allowed: {os.environ.get('VOICE_ALLOW_INTERRUPTIONS', '0')}")
    if os.environ.get("VOICE_MIN_ENDPOINTING_DELAY"):
        print(f"Min endpointing delay: {os.environ['VOICE_MIN_ENDPOINTING_DELAY']}s")
    if os.environ.get("VOICE_MAX_ENDPOINTING_DELAY"):
        print(f"Max endpointing delay: {os.environ['VOICE_MAX_ENDPOINTING_DELAY']}s")

    # Auto-start local LiveKit server if credentials are not configured
    from src.voice_interface import ensure_local_livekit_server

    lk_ready = await ensure_local_livekit_server()
    if not lk_ready:
        print("[LiveKit] Local server not available — will fall back to local audio pipeline")

    # LiveKit usage diagnostics (after auto-start attempt)
    from src.voice_interface import get_voice_interface_info

    info = get_voice_interface_info()
    print(f"\n--- Voice Interface ---")
    print(f"  Configured : {info['primary_interface']}")
    if info["fallback_interface"]:
        print(f"  Fallback   : {info['fallback_interface']}")
    print(f"  LiveKit URL     : {'set' if info['LIVEKIT_URL_set'] else 'NOT set'}")
    print(f"  LiveKit API Key : {'set' if info['LIVEKIT_API_KEY_set'] else 'NOT set'}")
    print(f"  LiveKit Secret  : {'set' if info['LIVEKIT_API_SECRET_set'] else 'NOT set'}")
    if info["primary_interface"] == "LiveKitVoiceInterface":
        print(f"  Voice: **{info['primary_interface']}** (streaming STT/TTS via LiveKit server)")
        print(f"  VAD: Silero neural VAD (no calibration needed)")
    elif info["primary_interface"].startswith("AIVoiceInterface"):
        print(f"  Voice: **{info['primary_interface']}** (local mic/speaker via sounddevice + Kokoro/Whisper)")
        print(f"  VAD: RMS-based — per-user calibration will run at interview start")
    else:
        print(f"  Voice: **{info['primary_interface']}** (terminal mock)")
        print(f"  VAD: Not applicable (mock mode)")

    # Phase 33: Pre-warm semantic embedding model if sentence-transformers is available
    # The model (~80MB) is loaded lazily on first LLM failure, but pre-warming at
    # startup avoids a long wait during a live interview if the model needs download.
    try:
        from sentence_transformers import SentenceTransformer
        model_path = "all-MiniLM-L6-v2"
        print(f"\n[Phase 33] Checking semantic embedding model: {model_path}")
        try:
            # load_model() returns immediately if model is already cached
            SentenceTransformer(model_path)
            print(f"  Semantic embeddings: ready ({model_path})")
        except Exception as e:
            print(f"  Semantic embeddings: not available ({e}) — will fall back to keyword matching")
    except ImportError:
        print(f"\n[Phase 33] sentence-transformers not installed — semantic matching disabled")
        print(f"  Install with: pip install sentence-transformers")

    try:
        await run_interview_async(
            topics=topics,
            time_mins=time_mins,
            report_path=args.report,
            auto_report=args.auto_report,
            resume_thread_id=args.resume,
            template=template,
            report_format=args.report_format,
        )
    finally:
        from src.voice_interface import _cleanup_local_livekit_server
        _cleanup_local_livekit_server()


if __name__ == "__main__":
    asyncio.run(main())
