"""
Multi-interview aggregation for market research.

Loads individual interview reports or states from a directory,
merges topic coverage, computes aggregate statistics, and produces
a consolidated analysis report.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.nodes import _build_llm, _retry_invoke


class InterviewSummary(BaseModel):
    """Parsed summary from a single interview report."""

    executive_summary: str = Field(default="")
    topic_findings: dict[str, str] = Field(default_factory=dict)
    key_quotes: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    confidence_level: str = Field(default="medium")
    coverage: dict[str, str] = Field(default_factory=dict)
    turn_count: int = Field(default=0)
    time_elapsed: float = Field(default=0.0)


class AggregatedReportSummary(BaseModel):
    """Structured output for the aggregated cross-interview report."""

    executive_summary: str = Field(
        description="1-2 paragraph high-level overview of cross-interview findings.",
    )
    consensus_findings: dict[str, str] = Field(
        default_factory=dict,
        description="Topics where most interviews agree, mapped by topic.",
    )
    divergent_views: list[str] = Field(
        default_factory=list,
        description="Topics with notable disagreement across interviews.",
    )
    common_themes: list[str] = Field(
        default_factory=list,
        description="Cross-cutting themes that appeared in multiple interviews.",
    )
    overall_sentiment: str = Field(
        default="neutral",
        description="High-level market sentiment across all interviews.",
    )
    sample_size_note: str = Field(
        default="",
        description="Confidence disclaimer based on sample size.",
    )


def _parse_json_report_to_summary(json_path: str) -> InterviewSummary:
    """Parse a .json interview report into an InterviewSummary (Phase 26).

    Prefers the structured JSON export for accuracy. Falls back to
    Markdown parsing when the JSON file is not available.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = InterviewSummary()

    # Metadata
    meta = data.get("report_metadata", {})
    summary.turn_count = meta.get("turn_count", 0)
    summary.time_elapsed = meta.get("duration_mins", 0.0)
    summary.confidence_level = meta.get("confidence_level", "medium")

    # Coverage
    summary.coverage = data.get("topic_coverage", {})

    # ReportSummary fields
    summary.executive_summary = data.get("executive_summary", "")
    summary.topic_findings = data.get("topic_findings", {})
    summary.key_quotes = data.get("key_quotes", [])
    summary.unanswered_questions = data.get("unanswered_questions", [])

    return summary


def _parse_report_to_summary(report_path: str) -> InterviewSummary:
    """Parse an existing .md interview report into an InterviewSummary."""
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    summary = InterviewSummary()

    # Extract coverage section
    coverage_match = re.search(r"## Topic Coverage\s*\n((?:- [^\n]*\n*)+)", content)
    if coverage_match:
        for line in coverage_match.group(1).split("\n"):
            line = line.strip()
            if line.startswith("- "):
                line = line[2:]
                # Parse "[X] pricing: fully_covered"
                m = re.match(r"\[.\]\s*(.+?):\s*(.+)", line)
                if m:
                    summary.coverage[m.group(1).strip()] = m.group(2).strip()

    # Extract turn count and time
    meta_match = re.search(
        r"\*\*Duration:\*\* ([\d.]+) mins \| \*\*Turns:\*\* (\d+)", content
    )
    if meta_match:
        summary.time_elapsed = float(meta_match.group(1))
        summary.turn_count = int(meta_match.group(2))

    # Extract confidence
    conf_match = re.search(r"\*\*Confidence:\*\* (\w+)", content)
    if conf_match:
        summary.confidence_level = conf_match.group(1)

    # Extract executive summary
    exec_match = re.search(r"## Executive Summary\s*\n(.*?)(?=\n## |\Z)", content, re.DOTALL)
    if exec_match:
        summary.executive_summary = exec_match.group(1).strip()

    # Extract topic findings
    findings_section = re.search(r"## Topic Findings\s*\n(.*?)(?=\n## |\Z)", content, re.DOTALL)
    if findings_section:
        topic_blocks = re.findall(r"### (.+?)\s*\n(.*?)(?=### |\Z)", findings_section.group(1), re.DOTALL)
        for topic, finding in topic_blocks:
            summary.topic_findings[topic.strip()] = finding.strip()

    # Extract key quotes
    quotes_section = re.search(r"## Key Quotes\s*\n((?:> [^\n]*\n*)*)", content)
    if quotes_section:
        for line in quotes_section.group(1).split("\n"):
            line = line.strip()
            if line.startswith("> "):
                summary.key_quotes.append(line[2:].strip())

    # Extract unanswered
    unanswered_section = re.search(r"## Unanswered / Follow-up Items\s*\n((?:- [^\n]*\n*)*)", content)
    if unanswered_section:
        for line in unanswered_section.group(1).split("\n"):
            line = line.strip()
            if line.startswith("- "):
                summary.unanswered_questions.append(line[2:].strip())

    return summary


def _parse_state_to_summary(state: dict) -> InterviewSummary:
    """Convert a saved InterviewState JSON dict to InterviewSummary."""
    summary = InterviewSummary()
    summary.coverage = dict(state.get("topic_coverage", {}))
    summary.turn_count = state.get("turn_count", 0)
    summary.time_elapsed = state.get("time_elapsed_mins", 0.0)

    # Extract conversation history as text for LLM processing
    history = state.get("conversation_history", [])
    transcript_lines = []
    for msg in history:
        role = msg.get("type", "unknown") if isinstance(msg, dict) else getattr(msg, "type", "unknown")
        content = msg.get("content", "") if isinstance(msg, dict) else str(getattr(msg, "content", ""))
        label = "Interviewee" if role == "human" else "Interviewer"
        transcript_lines.append(f"{label}: {content}")

    summary.executive_summary = "\n".join(transcript_lines[:20])  # truncated for parsing
    return summary


def _collect_interviews(directory: str) -> list[tuple[str, InterviewSummary]]:
    """Collect all interview reports or states from a directory.

    Prefers .json reports (Phase 26) for accurate structured parsing,
    falls back to .md parsing for legacy reports. Also picks up
    saved .json state files.

    Returns list of (source_path, summary) tuples.
    """
    dir_path = Path(directory)
    results: list[tuple[str, InterviewSummary]] = []
    seen_bases: set[str] = set()  # avoid duplicates when both .md and .json exist

    # Find .json report files (Phase 26: preferred)
    for json_file in sorted(dir_path.glob("interview_report_*.json")):
        base = json_file.stem  # e.g. "interview_report_20260101_120000"
        if base in seen_bases:
            continue
        seen_bases.add(base)
        try:
            summary = _parse_json_report_to_summary(str(json_file))
            results.append((str(json_file), summary))
        except Exception as e:
            print(f"[Aggregator] Failed to parse {json_file}: {e}")

    # Find .md report files (fallback for legacy reports)
    for report_file in sorted(dir_path.glob("interview_report_*.md")):
        base = report_file.stem
        if base in seen_bases:
            continue  # JSON version already collected
        seen_bases.add(base)
        try:
            summary = _parse_report_to_summary(str(report_file))
            results.append((str(report_file), summary))
        except Exception as e:
            print(f"[Aggregator] Failed to parse {report_file}: {e}")

    # Find .json state files (if any saved)
    for state_file in sorted(dir_path.glob("interview_state_*.json")):
        base = state_file.stem
        if base in seen_bases:
            continue
        seen_bases.add(base)
        try:
            with open(state_file, "r") as f:
                state = json.load(f)
            summary = _parse_state_to_summary(state)
            results.append((str(state_file), summary))
        except Exception as e:
            print(f"[Aggregator] Failed to parse {state_file}: {e}")

    return results


def generate_aggregated_report(
    interviews: list[tuple[str, InterviewSummary]],
    target_topics: list[str] | None = None,
) -> AggregatedReportSummary:
    """Generate a consolidated analysis from multiple interview summaries.

    Args:
        interviews: List of (source_path, InterviewSummary) tuples.
        target_topics: Original research topics (used if not found in interviews).

    Returns:
        AggregatedReportSummary with cross-interview insights.
    """
    n = len(interviews)
    if n == 0:
        return AggregatedReportSummary(
            executive_summary="No interviews found to aggregate.",
            sample_size_note="No data available for analysis.",
        )

    if target_topics is None:
        # Infer topics from first interview's coverage
        target_topics = list(interviews[0][1].coverage.keys())

    # Build input for LLM
    interview_blocks = []
    all_quotes = []
    coverage_rates: dict[str, int] = {topic: 0 for topic in target_topics}

    for source, summary in interviews:
        block = f"Interview {interviews.index((source, summary)) + 1}:\n"
        block += f"  Coverage: {dict(summary.coverage)}\n"
        block += f"  Turns: {summary.turn_count}, Duration: {summary.time_elapsed:.1f} min\n"
        block += f"  Executive Summary: {summary.executive_summary[:300]}\n"
        for topic, finding in summary.topic_findings.items():
            block += f"  Topic '{topic}': {finding[:200]}\n"
        for quote in summary.key_quotes[:3]:
            block += f'  Quote: "{quote[:150]}"\n'
            all_quotes.append(f"[Interview {interviews.index((source, summary)) + 1}] {quote}")
        for topic in summary.coverage:
            if summary.coverage[topic] == "fully_covered":
                coverage_rates[topic] = coverage_rates.get(topic, 0) + 1

        interview_blocks.append(block)

    consensus_findings = {}
    for topic, count in coverage_rates.items():
        rate = count / n
        if rate >= 0.7:
            consensus_findings[topic] = f"Consistently covered in {count}/{n} interviews ({rate:.0%})"
        elif rate >= 0.3:
            consensus_findings[topic] = f"Partially covered in {count}/{n} interviews ({rate:.0%})"

    sample_size_note = ""
    if n < 5:
        sample_size_note = "Caution: Small sample size (N=<n>). Findings may not be representative."
    elif n < 10:
        sample_size_note = "Moderate sample size (N=<n>). Findings provide directional insights but should be validated."
    else:
        sample_size_note = f"Solid sample size (N={n}). Findings provide reasonably reliable directional insights."

    # Build prompt
    from src.prompts import AGGREGATED_REPORT_PROMPT

    prompt = AGGREGATED_REPORT_PROMPT.format(
        n_interviews=n,
        target_topics=", ".join(target_topics),
        interview_data="\n".join(interview_blocks),
        coverage_rates=json.dumps(coverage_rates, indent=2),
        sample_size_note=sample_size_note,
    )

    llm = _build_llm(node_name="report").with_structured_output(AggregatedReportSummary)
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=f"Analyze these {n} interview summaries and produce a consolidated report."),
    ]

    try:
        result = _retry_invoke(llm, messages)
        if isinstance(result, AggregatedReportSummary):
            summary = result
        else:
            try:
                data = json.loads(result.content if hasattr(result, "content") else str(result))
                summary = AggregatedReportSummary(
                    executive_summary=data.get("executive_summary", "Analysis complete."),
                    consensus_findings=data.get("consensus_findings", consensus_findings),
                    divergent_views=data.get("divergent_views", []),
                    common_themes=data.get("common_themes", []),
                    overall_sentiment=data.get("overall_sentiment", "neutral"),
                    sample_size_note=data.get("sample_size_note", sample_size_note),
                )
            except (json.JSONDecodeError, AttributeError, TypeError):
                summary = AggregatedReportSummary(
                    executive_summary="Could not parse aggregated analysis.",
                    consensus_findings=consensus_findings,
                    sample_size_note=sample_size_note,
                )
    except Exception as e:
        print(f"[Aggregator] LLM call failed: {e}")
        summary = AggregatedReportSummary(
            executive_summary=f"Aggregation failed: {e}",
            consensus_findings=consensus_findings,
            sample_size_note=sample_size_note,
        )

    return summary


def write_aggregated_report(
    output_path: str,
    interviews: list[tuple[str, InterviewSummary]],
    aggregated: AggregatedReportSummary,
    target_topics: list[str] | None = None,
) -> None:
    """Write the aggregated report to a .md file."""
    n = len(interviews)
    total_turns = sum(s.turn_count for _, s in interviews)
    total_time = sum(s.time_elapsed for _, s in interviews)

    lines = [
        "# Aggregated Market Research Report",
        "",
        f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Sample Size:** {n} interviews",
        f"**Total Turns:** {total_turns} | **Total Time:** {total_time:.1f} mins",
        f"**Confidence:** {aggregated.sample_size_note.split('.')[0] if aggregated.sample_size_note else 'unknown'}",
        "",
        "## Executive Summary",
        "",
        aggregated.executive_summary,
        "",
    ]

    # Consensus Findings
    lines.append("## Consensus Findings")
    lines.append("")
    if aggregated.consensus_findings:
        for topic, finding in aggregated.consensus_findings.items():
            lines.append(f"### {topic}")
            lines.append("")
            lines.append(finding)
            lines.append("")
    else:
        lines.append("(No consensus findings generated.)")
        lines.append("")

    # Divergent Views
    if aggregated.divergent_views:
        lines.append("## Divergent Views")
        lines.append("")
        for view in aggregated.divergent_views:
            lines.append(f"- {view}")
        lines.append("")

    # Common Themes
    if aggregated.common_themes:
        lines.append("## Common Themes")
        lines.append("")
        for theme in aggregated.common_themes:
            lines.append(f"- {theme}")
        lines.append("")

    # Overall Sentiment
    lines.append("## Overall Market Sentiment")
    lines.append("")
    lines.append(aggregated.overall_sentiment)
    lines.append("")

    # Key Quotes (across interviews)
    all_quotes = []
    for _, summary in interviews:
        all_quotes.extend(summary.key_quotes)
    if all_quotes:
        lines.append("## Key Quotes")
        lines.append("")
        for quote in all_quotes[:15]:
            lines.append(f'> {quote}')
            lines.append("")

    # Individual Interview Summaries
    lines.append("## Individual Interview Summaries")
    lines.append("")
    for source, summary in interviews:
        lines.append(f"### {Path(source).name}")
        lines.append("")
        lines.append(f"**Coverage:** {dict(summary.coverage)}")
        lines.append(f"**Turns:** {summary.turn_count} | **Duration:** {summary.time_elapsed:.1f} min")
        if summary.executive_summary:
            lines.append(f"**Summary:** {summary.executive_summary[:500]}")
        lines.append("")

    # Sample Size Disclaimer
    if aggregated.sample_size_note:
        lines.append("## Methodology Note")
        lines.append("")
        lines.append(aggregated.sample_size_note)
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
