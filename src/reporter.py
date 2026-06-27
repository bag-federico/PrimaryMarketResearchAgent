"""
Post-interview report generation node.

Called after the interview ends to produce a structured .md report
with executive summary, topic findings, key quotes, and full transcript.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src import logger
from src.nodes import _build_llm, _retry_invoke
from src.schema import InterviewState, ReportSummary


def _build_transcript(conversation_history: list) -> str:
    """Convert LangChain message history into a readable transcript."""
    lines: list[str] = []
    for msg in conversation_history:
        if isinstance(msg, HumanMessage):
            content = msg.content
            # Phase 12: flag responses that appear truncated
            stripped = content.strip()
            if stripped:
                is_truncated = (
                    not stripped.endswith((".", "?", "!"))  # no terminal punctuation
                    or stripped.endswith("...")            # ellipsis suggests cutoff
                )
                if is_truncated:
                    content = stripped + " [...]"
            lines.append(f"Interviewee: {content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Interviewer: {msg.content}")
        # Skip SystemMessage — it's prompt context, not dialogue
    return "\n".join(lines) if lines else "(empty interview)"


async def generate_closing_node(state: InterviewState) -> InterviewState:
    """Generate a closing statement before report generation.

    Called when the interview is ending. Produces a polite closing utterance
    (thank you, summary of what was covered, goodbye), **speaks it aloud**
    via the voice interface, then stores it in state so the report captures
    the full dialogue.
    """
    from langchain_core.messages import AIMessage

    # Generate the closing text via LLM
    coverage = state.get("topic_coverage", {})
    target_topics = state.get("target_topics", [])
    turn_count = state.get("turn_count", 0)

    uncovered = [t for t, s in coverage.items() if s != "fully_covered"]
    uncovered_str = ", ".join(uncovered) if uncovered else "none"

    closing_prompt = f"""\
You are conducting a market research interview. The interview is now ending.
Generate a brief, professional closing statement (2-3 sentences) that:
1. Thanks the participant for their time
2. Briefly mentions what was covered (topics: {', '.join(target_topics)})
3. Optionally acknowledges that we didn't get to fully explore: {uncovered_str}
4. Wishes them well

Keep it natural and conversational — as if speaking to someone in person.
Output ONLY the closing text, no JSON, no quotes."""

    llm = _build_llm(temperature=0.5, node_name="interviewer")
    messages = [
        SystemMessage(content=closing_prompt),
        HumanMessage(content=f"Generate the closing statement for an interview with {turn_count} turns."),
    ]

    try:
        result = _retry_invoke(llm, messages)
        if isinstance(result, InterviewerOutput):
            closing_text = result.utterance
        else:
            content = result.content if hasattr(result, "content") else str(result)
            closing_text = content.strip()
            if closing_text.startswith("{"):
                import json
                try:
                    data = json.loads(closing_text)
                    closing_text = data.get("utterance", closing_text)
                except json.JSONDecodeError:
                    pass
    except Exception:
        closing_text = "Thank you for your time and valuable input. This concludes our interview."

    # Speak the closing statement so the user hears it
    from src.voice_interface import get_voice_interface
    voice = get_voice_interface()
    if closing_text:
        try:
            await voice.speak_async(closing_text)
        except Exception:
            pass  # Non-critical — report still writes

    history = list(state.get("conversation_history", []))
    history.append(AIMessage(content=closing_text))

    return {
        "conversation_history": history,
        "last_interviewer_utterance": closing_text,
        "next_step": "end",
    }


def generate_report_node(
    state: InterviewState,
    report_format: Literal["md", "json", "both"] = "md",
) -> InterviewState:
    """Generate interview reports from the completed interview.

    Reads conversation_history and topic_coverage from state,
    calls the LLM for an executive summary and structured findings,
    then writes the report(s) to disk.

    Args:
        state: The final interview state.
        report_format: Output format — "md" (human-readable),
            "json" (machine-readable), or "both" (dual export).

    Returns:
        State dict with ``report_path`` (path to the primary report file).
    """
    from src.prompts import REPORT_GENERATION_PROMPT

    conversation_history = state.get("conversation_history", [])
    topic_coverage = state.get("topic_coverage", {})
    target_topics = state.get("target_topics", [])
    time_elapsed = state.get("time_elapsed_mins", 0)
    turn_count = state.get("turn_count", 0)

    # Determine report output path(s)
    report_path = state.get("report_path")
    if not report_path:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = f"interview_report_{timestamp}.md"
    report_path = os.path.abspath(report_path)

    # Derive JSON path from .md path
    json_path = os.path.splitext(report_path)[0] + ".json"

    # Build transcript from history
    transcript = _build_transcript(conversation_history)

    # Format coverage for prompt
    coverage_lines = [f"  - {topic}: {status}" for topic, status in topic_coverage.items()]
    coverage_str = "\n".join(coverage_lines) if coverage_lines else "(none)"

    # Phase 12: include completeness info in prompt
    last_response_incomplete = state.get("last_response_incomplete", False)
    response_duration_secs = state.get("response_duration_secs")
    completeness_info = ""
    if last_response_incomplete:
        completeness_info = (
            f"\nNOTE: The last user response was incomplete (truncated/cut off). "
            f"Duration: {response_duration_secs}s if available.\n"
            f"Do not draw conclusions from incomplete responses."
        )

    # Call LLM for structured report summary
    llm = _build_llm(node_name="report").with_structured_output(ReportSummary)
    system_prompt = REPORT_GENERATION_PROMPT.format(
        target_topics=", ".join(target_topics),
        topic_coverage=coverage_str,
        time_elapsed_mins=time_elapsed,
        turn_count=turn_count,
        transcript=transcript,
    ) + completeness_info
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Transcript:\n{transcript}"),
    ]

    try:
        result = _retry_invoke(llm, messages)
        if isinstance(result, ReportSummary):
            summary = result
        else:
            # Fallback: parse JSON from raw response
            try:
                data = json.loads(result.content if hasattr(result, "content") else str(result))
                summary = ReportSummary(
                    executive_summary=data.get("executive_summary", "No summary generated."),
                    topic_findings=data.get("topic_findings", {}),
                    key_quotes=data.get("key_quotes", []),
                    unanswered_questions=data.get("unanswered_questions", []),
                    confidence_level=data.get("confidence_level", "low"),
                )
            except (json.JSONDecodeError, AttributeError, TypeError) as e:
                logger.warning(
                    "Report structured output failed, JSON fallback also failed: %s — raw: %s",
                    e, str(result.content if hasattr(result, "content") else str(result))[:500],
                )
                summary = ReportSummary(
                    executive_summary=f"Report generation failed: structured output and JSON parsing both failed.",
                    topic_findings={},
                    key_quotes=[],
                    unanswered_questions=[],
                    confidence_level="low",
                )
    except Exception as e:
        logger.error("Report LLM call failed after retries: %s", e)
        summary = ReportSummary(
            executive_summary=f"Report generation failed: {e}",
            topic_findings={},
            key_quotes=[],
            unanswered_questions=[],
            confidence_level="low",
        )

    # Write report file(s)
    written_paths: list[str] = []
    if report_format in ("md", "both"):
        _write_report(
            report_path=report_path,
            target_topics=target_topics,
            topic_coverage=topic_coverage,
            time_elapsed=time_elapsed,
            turn_count=turn_count,
            transcript=transcript,
            summary=summary,
        )
        written_paths.append(report_path)

    if report_format in ("json", "both"):
        _write_json_report(
            json_path=json_path,
            summary=summary,
            topic_coverage=topic_coverage,
            target_topics=target_topics,
            time_elapsed=time_elapsed,
            turn_count=turn_count,
            conversation_summary=state.get("conversation_summary", ""),
        )
        written_paths.append(json_path)

    primary_path = report_path if report_format == "json" else written_paths[0]
    logger.info("Report generated: %s", primary_path)
    if len(written_paths) > 1:
        logger.info("Additional formats: %s", ", ".join(written_paths[1:]))
    return {"report_path": primary_path}


def _write_report(
    report_path: str,
    target_topics: list[str],
    topic_coverage: dict[str, str],
    time_elapsed: float,
    turn_count: int,
    transcript: str,
    summary: ReportSummary,
) -> None:
    """Write the structured .md report to disk."""
    lines: list[str] = []

    # Header
    lines.append("# Interview Report")
    lines.append("")
    lines.append(f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**Topics:** {', '.join(target_topics)}")
    lines.append(f"**Duration:** {time_elapsed:.1f} mins | **Turns:** {turn_count}")
    lines.append(f"**Confidence:** {summary.confidence_level}")
    lines.append("")

    # Topic coverage
    lines.append("## Topic Coverage")
    lines.append("")
    for topic, status in topic_coverage.items():
        icon = {"fully_covered": "[X]", "partially_covered": "[~]", "unaddressed": "[ ]"}.get(status, "[?]")
        lines.append(f"- {icon} {topic}: {status}")
    lines.append("")

    # Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(summary.executive_summary)
    lines.append("")

    # Topic Findings
    lines.append("## Topic Findings")
    lines.append("")
    if summary.topic_findings:
        for topic, finding in summary.topic_findings.items():
            lines.append(f"### {topic}")
            lines.append("")
            lines.append(finding)
            lines.append("")
    else:
        lines.append("(No findings generated.)")
        lines.append("")

    # Key Quotes
    if summary.key_quotes:
        lines.append("## Key Quotes")
        lines.append("")
        for quote in summary.key_quotes:
            lines.append(f"> {quote}")
            lines.append("")

    # Unanswered Items
    if summary.unanswered_questions:
        lines.append("## Unanswered / Follow-up Items")
        lines.append("")
        for item in summary.unanswered_questions:
            lines.append(f"- {item}")
        lines.append("")

    # Full Transcript
    lines.append("## Full Interview Transcript")
    lines.append("")
    lines.append(transcript)
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _write_json_report(
    json_path: str,
    summary: ReportSummary,
    topic_coverage: dict[str, str],
    target_topics: list[str],
    time_elapsed: float,
    turn_count: int,
    conversation_summary: str,
) -> None:
    """Write the machine-readable JSON report to disk (Phase 26).

    Contains the full ReportSummary data plus interview metadata
    for downstream analysis and aggregation pipelines.
    """
    report_data: dict[str, Any] = {
        "report_metadata": {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "topics": target_topics,
            "duration_mins": round(time_elapsed, 1),
            "turn_count": turn_count,
            "confidence_level": summary.confidence_level,
        },
        "topic_coverage": topic_coverage,
        "conversation_summary": conversation_summary,
        **summary.to_dict(),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
