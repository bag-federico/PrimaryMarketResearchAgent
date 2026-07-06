"""
Graph construction and interview execution orchestration.
"""

from __future__ import annotations

import asyncio
import os
import time
import warnings

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage

from src import logger
from src.nodes import build_interview_graph
from src.reporter import generate_closing_node, generate_report_node
from src.schema import InterviewState

warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core._api")


def _default_state(topics: list[str], time_mins: float, report_path: str | None = None, template=None) -> InterviewState:
    """Create the initial interview state."""
    coverage = {topic: "unaddressed" for topic in topics}
    max_turns = int(os.environ.get("MAX_INTERVIEW_TURNS", "20"))
    return {
        "target_topics": topics,
        "topic_coverage": coverage,
        "current_topic": None,
        "conversation_history": [],
        "time_allocated_mins": time_mins,
        "time_elapsed_mins": 0.0,
        "turn_count": 0,
        "next_step": "interviewer_speak",
        "last_interviewer_utterance": None,
        "last_user_response": None,
        "report_path": report_path,
        "response_duration_secs": None,
        "last_response_incomplete": False,
        "completeness_score": 0.0,  # Phase 31
        "llm_error_count": 0,
        "structured_output_failures": [],
        "interview_start_time": time.monotonic(),  # Phase 14c
        "topic_turn_counts": {},  # Phase 15a
        "probing_instruction": None,  # Phase 15b
        "urgency_level": "normal",  # Phase 15c
        "consecutive_probes": 0,  # Phase 17: prevent infinite probing loops
        "max_turns": max_turns,  # Phase 17: hard turn limit
        "topic_confidence": {},  # Phase 21: per-topic confidence scores
        "_template": template,  # Phase 20: interview template
        "conversation_summary": "",  # Phase 24: sliding window summary
        "_async_input": None,  # Phase 40c: WhatsApp pre-injected response (None = voice channel)
    }


def _get_elapsed_mins(start_time: float) -> float:
    """Compute elapsed minutes from a monotonic start timestamp (Phase 14c)."""
    return (time.monotonic() - start_time) / 60.0


def _build_checkpointer():
    """Build a LangGraph checkpointer for state persistence.

    Voice path: always MemorySaver (in-memory, no change).
    WhatsApp path (Phase 40c+): uses src.persistence.checkpointer.get_async_checkpointer()
    directly — do not call this function from async turn-engine code.
    Migration of voice to sqlite is a separate commit, gated on Phase 40a tests.
    """
    from langgraph.checkpoint.memory import MemorySaver
    logger.debug("Using MemorySaver checkpointer (in-memory)")
    return MemorySaver()


async def run_interview_async(
    topics: list[str] | None = None,
    time_mins: float = 10.0,
    report_path: str | None = None,
    auto_report: bool = False,
    resume_thread_id: str | None = None,
    template=None,
    report_format: Literal["md", "json", "both"] = "md",
    state_callback=None,
    thread_id: str | None = None,
) -> InterviewState:
    """Execute a full interview session asynchronously and return the final state.

    Uses async LangGraph nodes so voice I/O (streaming TTS, VAD-based STT)
    runs without blocking the event loop.

    Args:
        topics: List of research topics to cover. Defaults to 3 sample topics.
        time_mins: Total time budget in minutes. Defaults to 10.
        report_path: Output path for the generated .md report. Auto-generated if None.
        auto_report: If True, always generate a report even with no conversation data.
        resume_thread_id: If set, resumes a previously interrupted interview from this thread's checkpoint.
        template: Optional InterviewTemplate with topic-specific sub-questions (Phase 20).

    Returns:
        The final InterviewState after the interview ends.
    """
    if topics is None:
        topics_str = os.environ.get("DEFAULT_TOPICS", "market entry strategy,pricing sensitivity,brand perception")
        topics = [t.strip() for t in topics_str.split(",") if t.strip()]

    # Load .env if present
    from dotenv import load_dotenv

    load_dotenv()

    thread_id = resume_thread_id or f"interview_{time.strftime('%Y%m%d_%H%M%S')}"
    graph = build_interview_graph()
    checkpointer = _build_checkpointer()
    app = graph.compile(checkpointer=checkpointer)

    # Phase 14a: resume from checkpoint if available
    if resume_thread_id:
        previous_state = checkpointer.get({"configurable": {"thread_id": resume_thread_id}})
        if previous_state and previous_state.get("channel_values"):
            channels = previous_state["channel_values"]
            if channels.get("conversation_history"):
                state = {k: v for k, v in channels.items() if k in InterviewState.__annotations__}
                state["_template"] = template  # Phase 20: template may not be in checkpoint
                state["thread_id"] = resume_thread_id
            else:
                logger.info("Checkpoint thread_id=%s exists but has no conversation data — starting fresh", resume_thread_id)
                state = _default_state(topics, time_mins, report_path=report_path, template=template)
        else:
            logger.info("No checkpoint found for thread_id=%s — starting fresh", resume_thread_id)
            state = _default_state(topics, time_mins, report_path=report_path, template=template)
    else:
        state = _default_state(topics, time_mins, report_path=report_path, template=template)

    print("\n" + "=" * 60)
    print("  MARKET RESEARCH INTERVIEW — Starting")
    if resume_thread_id:
        print(f"  Thread ID: {resume_thread_id} (resumed)")
    print(f"  Topics: {', '.join(topics)}")
    print(f"  Time budget: {time_mins} minutes")
    print("=" * 60)
    print("\nType 'quit' at any time to end the interview.\n")

    # Get voice interface reference for cleanup
    from src.voice_interface import get_voice_interface

    voice = get_voice_interface()

    # Phase 27: Per-user VAD calibration (only meaningful for AIVoiceInterface)
    try:
        voice.calibrate()
    except Exception as e:
        print(f"[VAD Calibration] Skipped due to error: {e}")

    config = {"configurable": {"thread_id": thread_id}}

    try:
        if state_callback:
            # Use astream() to invoke the callback after each node execution
            # This enables real-time state broadcasting to WebSocket clients
            result = state
            async for chunk in app.astream(state, config):
                # LangGraph 1.x astream yields dicts: {'node_name': state_chunk}
                node, data = next(iter(chunk.items()))
                try:
                    await state_callback(node, data)
                except Exception as e:
                    logger.warning("State callback failed for node %s: %s", node, e)
                result = data
        else:
            result = await app.ainvoke(state, config)
    except KeyboardInterrupt:
        print("\n\nInterview interrupted by user.")
        # Phase 10: stop any active voice I/O (TTS playback, recording)
        try:
            await voice.stop()
        except Exception:
            pass
        result = state
    except Exception as e:
        logger.error("Interview error: %s", e)
        result = state
    finally:
        try:
            await voice.aclose()
        except Exception:
            pass

    # Generate report even on crash if there's conversation data (or auto_report is set).
    # In the normal graph flow, generate_closing already speaks the closing statement
    # (graph routes generate_closing → generate_report). Only generate the closing
    # again if the graph was interrupted before reaching the closing node.
    conversation_history = result.get("conversation_history", [])
    if conversation_history or auto_report:
        try:
            # Check if the graph completed normally by looking at the final state.
            # If the last message in history is an AI message that is NOT already a
            # closing statement, the graph was interrupted before closing — generate one.
            needs_closing = False
            if conversation_history:
                last_msg = conversation_history[-1]
                if isinstance(last_msg, HumanMessage):
                    # Graph was interrupted mid-interview — need a closing
                    needs_closing = True
                elif isinstance(last_msg, AIMessage):
                    # Check if the last AI message is already a closing statement
                    content = last_msg.content.lower()
                    is_closing = any(
                        phrase in content
                        for phrase in ["thank you for your time", "concludes our interview", "thank you for participating", "appreciate your time"]
                    )
                    if not is_closing:
                        needs_closing = True

            if needs_closing:
                try:
                    await generate_closing_node(result)
                except Exception:
                    pass  # Voice already closed in crash recovery
            generate_report_node(result, report_format=report_format)
        except Exception as report_err:
            logger.error("Report generation failed: %s", report_err)

    # Print summary
    _print_summary(result)
    return result


def run_interview(
    topics: list[str] | None = None,
    time_mins: float = 10.0,
) -> InterviewState:
    """Synchronous wrapper around run_interview_async.

    Args:
        topics: List of research topics to cover. Defaults to 3 sample topics.
        time_mins: Total time budget in minutes. Defaults to 10.

    Returns:
        The final InterviewState after the interview ends.
    """
    return asyncio.run(run_interview_async(topics=topics, time_mins=time_mins))


def _print_summary(state: InterviewState) -> None:
    """Print a coverage summary after the interview ends."""
    print("\n" + "=" * 60)
    print("  INTERVIEW SUMMARY")
    print("=" * 60)

    coverage = state.get("topic_coverage", {})
    for topic, status in coverage.items():
        icon = {"fully_covered": "[X]", "partially_covered": "[~]", "unaddressed": "[ ]"}.get(status, "[?]")
        print(f"  {icon} {topic}: {status}")

    print(f"\n  Total turns: {state.get('turn_count', 0)}")
    print(f"  Time elapsed: {state.get('time_elapsed_mins', 0):.1f} / {state.get('time_allocated_mins', 0):.1f} mins")

    # Phase 13: error diagnostics
    error_count = state.get("llm_error_count", 0)
    if error_count:
        print(f"\n  [!] LLM errors: {error_count}")
    failures = state.get("structured_output_failures", [])
    if failures:
        print(f"  [!] Structured output fallbacks: {', '.join(failures)}")
        print(f"      Output quality may be degraded — check logs for details")

    print("=" * 60)
