"""
InterviewState and Pydantic models for the Market Research Voice Agent.

InterviewState is a TypedDict used by LangGraph's StateGraph architecture.
Pydantic models enforce structured output from the coverage evaluator LLM call.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


def _merge_topic_coverage(old: dict, new: dict) -> dict:
    """Merge topic coverage updates, never downgrading status.

    unaddressed < partially_covered < fully_covered.

    When ``old`` is empty (initialization from the graph's initial state),
    ``new`` is returned as-is — there is nothing to merge against.
    """
    if not old:
        return dict(new)
    result = dict(old)
    order = ("unaddressed", "partially_covered", "fully_covered")
    for topic, status in new.items():
        current = result.get(topic, "unaddressed")
        if order.index(status) > order.index(current):
            result[topic] = status
    return result


# ---------------------------------------------------------------------------
# LangGraph State
# ---------------------------------------------------------------------------

class InterviewState(TypedDict, total=False):
    """Central state carried across every node in the interview graph.

    Fields use Annotated types with LangGraph reducers so the graph
    merges node returns correctly instead of replacing the entire dict.
    """

    # -- Research configuration -------------------------------------------
    target_topics: list[str]
    """Research objectives the interviewer must cover."""

    time_allocated_mins: float
    """Total time budget for the interview in minutes."""

    interview_start_time: float
    """Monotonic timestamp when the interview graph started (Phase 14c)."""

    # -- Dynamic state ----------------------------------------------------
    topic_coverage: Annotated[
        dict[str, Literal["unaddressed", "partially_covered", "fully_covered"]],
        _merge_topic_coverage,
    ]
    """Per-topic coverage status. Merged via _merge_topic_coverage (never downgrades)."""

    current_topic: str | None
    """The active topic focus (None when no specific focus)."""

    conversation_history: Annotated[list[AnyMessage], add_messages]
    """Full message history (system / human / ai) for LLM context."""

    time_elapsed_mins: Annotated[float, lambda a, b: b if b is not None else a]
    """Actual cumulative minutes consumed (Phase 14c: monotonic-based, not fixed increments)."""

    turn_count: Annotated[int, lambda a, b: b if b is not None else a]
    """Number of interviewer→respondent rounds completed."""

    next_step: Literal["interviewer_speak", "listen_and_evaluate", "end"]
    """Routing control variable for the graph edge."""

    last_interviewer_utterance: str | None
    """The most recent text spoken by the interviewer (fed to TTS)."""

    last_user_response: str | None
    """The most recent transcribed response from the interviewee."""

    report_path: str | None
    """Output path for the generated interview report (.md)."""

    response_duration_secs: float | None
    """Duration of the last recorded audio response in seconds (Phase 12)."""

    last_response_incomplete: bool
    """True if the last user response was truncated or too short to evaluate (Phase 12)."""

    completeness_score: float
    """Completeness score (0-100) of the last user response (Phase 31)."""

    llm_error_count: Annotated[int, lambda a, b: b if b is not None else a]
    """Number of LLM calls that failed and fell back to defaults (Phase 13)."""

    structured_output_failures: Annotated[
        list[str], lambda a, b: (a or []) + (b or [])
    ]
    """List of nodes that fell back from structured output to JSON parsing (Phase 13)."""

    # -- Phase 15: Interview quality enhancements ----------------------------
    topic_turn_counts: Annotated[
        dict[str, int], lambda a, b: {**a, **(b or {})}
    ]
    """Per-topic turn counts for balanced topic exploration (Phase 15a)."""

    probing_instruction: str | None
    """Active probing directive from the evaluator; cleared after use by interviewer (Phase 15b)."""

    urgency_level: Literal["normal", "caution", "urgent", "wrap-up"] | None
    """Current urgency level based on time remaining (Phase 15c)."""

    consecutive_probes: Annotated[int, lambda a, b: b if b is not None else a]
    """Number of consecutive probing turns on the same topic. Resets when a new topic is explored. Prevents infinite probing loops."""

    max_turns: Annotated[int, lambda a, b: b if b is not None else a]
    """Hard limit on total turns before forced termination."""

    topic_confidence: Annotated[
        dict[str, float], lambda a, b: {**a, **(b or {})}
    ]
    """Per-topic confidence scores (0-100) accumulated across turns (Phase 21)."""

    _template: Any  # InterviewTemplate — not Annotated (not merged by reducer)
    """Per-interview template with topic-specific sub-questions and settings (Phase 20)."""

    conversation_summary: str
    """Running summary of previously-covered topics outside the sliding window (Phase 24)."""

    previous_topic: str | None
    """The topic covered in the immediately preceding turn (Phase 29). Used for transition hints."""

    topic_transition_text: str | None
    """A natural-language transition cue shown to the respondent on topic switches (Phase 36)."""

    _async_input: str | None
    """Pre-injected respondent answer for async channels (WhatsApp). When set, listen_and_evaluate_node
    skips all voice I/O and uses this string directly. Cleared after use. None = voice channel."""

    voice_signal: str
    """Natural-language paralinguistic/emotion signal for the interviewer LLM (Phase 45).
    Set by TurnEngine after analysing the respondent's audio/text. Consumed and cleared
    by listen_and_evaluate_node so it reaches interviewer_node via the history context.
    Empty string = no notable signal."""


# ---------------------------------------------------------------------------
# Pydantic models for the Coverage Evaluator
# ---------------------------------------------------------------------------

class CoverageUpdate(BaseModel):
    """A single topic coverage change returned by the evaluator."""

    topic: str = Field(description="Name of the topic being updated.")
    status: Literal["unaddressed", "partially_covered", "fully_covered"] = Field(
        description="New coverage status for this topic."
    )


class TopicConfidence(BaseModel):
    """Confidence score for a single topic's coverage."""

    topic: str = Field(description="Name of the topic.")
    confidence: float = Field(
        ge=0.0,
        le=100.0,
        description="Confidence score (0-100) that this topic has been adequately covered. "
        "70+ means well-covered, 30-69 means partially covered, below 30 means insufficient.",
    )


class EvaluatorOutput(BaseModel):
    """Structured JSON output from the hidden coverage-evaluator LLM call."""

    topic_coverage_updates: dict[str, Literal["unaddressed", "partially_covered", "fully_covered"]] = Field(
        default_factory=dict,
        description="Mapping of topic names to their updated coverage status.",
    )
    topic_confidence: dict[str, float] = Field(
        default_factory=dict,
        description="Per-topic confidence scores (0-100) reflecting how well each topic was covered in this turn.",
    )
    next_recommended_topic: str | None = Field(
        default=None,
        description="The next topic the interviewer should focus on, or None if all topics are covered.",
    )
    probing_needed: bool = Field(
        default=False,
        description="Whether the user's response was shallow and needs a probing follow-up.",
    )
    probing_hint: str | None = Field(
        default=None,
        description="A hint about what aspect needs probing, or None.",
    )
    completeness_score: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Completeness score (0-100) for the user's response. 0-30: very thin, 31-60: partial, 61-80: adequate, 81-100: substantive. Used to grade probing intensity.",
    )
    response_complete: bool = Field(
        default=True,
        description="Whether the response appears complete and coherent, vs. truncated or too short to evaluate. Derived from completeness_score >= 30.",
    )
    incompleteness_reason: str | None = Field(
        default=None,
        description="Reason if response is incomplete: 'too_short' (<3s), 'truncated_mid_sentence', 'no_audio_captured', or None.",
    )


# ---------------------------------------------------------------------------
# Pydantic model for the Interviewer LLM output
# ---------------------------------------------------------------------------

class ReportSummary(BaseModel):
    """Structured output for the post-interview report generation."""

    executive_summary: str = Field(
        description="1-2 paragraph high-level overview of key findings.",
    )
    topic_findings: dict[str, str] = Field(
        default_factory=dict,
        description="Per-topic key insights.",
    )
    key_quotes: list[str] = Field(
        default_factory=list,
        description="Representative verbatim quotes from the interviewee.",
    )
    unanswered_questions: list[str] = Field(
        default_factory=list,
        description="Topics or probes that were never resolved.",
    )
    confidence_level: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Confidence in findings based on coverage completeness.",
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict ( Phase 26: JSON report export )."""
        return self.model_dump()


class InterviewerOutput(BaseModel):
    """Structured output from the interviewer node telling it what to say and how to route."""

    utterance: str = Field(
        description="The exact conversational text the interviewer should speak. No markdown, no lists, no structural markers.",
    )
    route: Literal["listen_and_evaluate", "end"] = Field(
        description='Either "listen_and_evaluate" to continue the interview, or "end" to terminate.',
    )
    focus_topic: str | None = Field(
        default=None,
        description="Which topic this utterance is aimed at, or None for closing/filler.",
    )


class AggregatedReportSummary(BaseModel):
    """Structured output for the aggregated cross-interview report (Phase 18)."""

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
