"""
LLM-based summarization for analysis clusters (Phase 41e).

All LLM calls go through the same LM Studio endpoint used by the interview graph.
Calls run in asyncio.to_thread to avoid blocking the event loop.
"""

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from src.nodes import _build_llm, _retry_invoke

logger = logging.getLogger(__name__)

_CLUSTER_PROMPT = """\
You are a market research analyst. Below are verbatim responses from research
interview respondents on the topic "{topic}". These responses were grouped by
semantic similarity — they share a common underlying theme or perspective.

Responses:
{quotes}

Write a concise 1–2 sentence summary that captures the shared perspective in
this cluster. Use plain language. Do not include bullet points or headers.
Output only the summary text."""

_EXECUTIVE_PROMPT = """\
You are a market research analyst. Below are cluster summaries from {n_interviews}
interviews on the topic "{topic}". Each cluster represents a distinct respondent
perspective.

Clusters:
{cluster_summaries}

Write a 2–3 sentence executive summary that synthesises the key findings across
all clusters. Highlight consensus, tensions, and the most actionable insight.
Output only the summary text."""

_LABEL_PROMPT = """\
You are labelling a cluster of market research responses about "{topic}".
Based on this 1–2 sentence summary:

{summary}

Generate a short label (3–6 words) that names the core perspective.
Output only the label, no punctuation."""


def _call_llm(prompt: str, content: str) -> str:
    llm = _build_llm(temperature=0.3, node_name="analysis")
    msgs = [SystemMessage(content=prompt), HumanMessage(content=content)]
    try:
        result = _retry_invoke(llm, msgs)
        return (result.content if hasattr(result, "content") else str(result)).strip()
    except Exception as e:
        logger.warning("LLM call failed in summarizer: %s", e)
        return ""


async def summarize_cluster(quotes: list[str], topic: str) -> str:
    """Generate a 1–2 sentence summary for a cluster of quotes."""
    if not quotes:
        return ""
    quotes_str = "\n".join(f"- {q[:300]}" for q in quotes[:15])
    prompt = _CLUSTER_PROMPT.format(topic=topic, quotes=quotes_str)
    return await asyncio.to_thread(_call_llm, prompt, "Summarize.")


async def label_cluster(summary: str, topic: str) -> str:
    """Generate a short label from a cluster summary."""
    if not summary:
        return "Unlabelled"
    prompt = _LABEL_PROMPT.format(topic=topic, summary=summary)
    label = await asyncio.to_thread(_call_llm, prompt, "Label.")
    return label or "Unlabelled"


async def summarize_overall(
    cluster_summaries: list[str],
    topic: str,
    n_interviews: int,
) -> str:
    """Generate an executive summary from all cluster summaries."""
    if not cluster_summaries:
        return "No data available for the selected interviews and topic."
    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(cluster_summaries))
    prompt = _EXECUTIVE_PROMPT.format(
        topic=topic,
        n_interviews=n_interviews,
        cluster_summaries=numbered,
    )
    return await asyncio.to_thread(_call_llm, prompt, "Executive summary.")
