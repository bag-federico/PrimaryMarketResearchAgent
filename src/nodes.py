"""
LangGraph nodes and routing logic for the interview graph.

Nodes:
    interviewer_node   — generates the next spoken utterance (async)
    listen_and_evaluate_node — speaks, listens, evaluates, updates state (async)

Router:
    route_graph — conditional edge after interviewer_node
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time as _time
import warnings

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src import logger
from src.schema import InterviewState, InterviewerOutput, EvaluatorOutput
from src.voice_interface import get_voice_interface

warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core._api")

# Phase 10: module-level flag set by voice.stop() to signal interview termination
_stop_requested = threading.Event()

# Phase 37: manual topic overrides from the researcher control room
# interview_id -> topic name; cleared after the interviewer picks the overridden topic
_topic_override: dict[str, str] = {}


def stop_interview() -> None:
    """Signal that the interview should be stopped.

    Sets a module-level flag checked by the graph nodes. After calling this,
    the next node iteration will route to report generation.
    """
    _stop_requested.set()


def is_stop_requested() -> bool:
    """Check whether the stop signal has been raised."""
    return _stop_requested.is_set()


# ---------------------------------------------------------------------------
# Retry helper (Phase 13b)
# ---------------------------------------------------------------------------

def _retry_invoke(llm, messages, max_retries: int | None = None, backoff_factor: float | None = None):
    """Invoke an LLM with exponential backoff on transient failures (sync).

    Retries on TimeoutError, ConnectionError, OSError, and RateLimitError.
    Returns the last result (whether successful or not).
    """
    if max_retries is None:
        max_retries = int(os.environ.get("LLM_MAX_RETRIES", "3"))
    if backoff_factor is None:
        backoff_factor = float(os.environ.get("LLM_RETRY_BACKOFF", "1.5"))

    last_exc: Exception | None = None
    for attempt in range(1 + max_retries):
        try:
            return llm.invoke(messages)
        except (TimeoutError, ConnectionError, OSError) as e:
            last_exc = e
            if attempt < max_retries:
                delay = min(backoff_factor ** attempt, 30)
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1, 1 + max_retries, e, delay,
                )
                _time.sleep(delay)
        except Exception as e:
            # RateLimitError (429) is retryable — treat like other transient errors
            if "rate_limit" in type(e).__name__.lower() or "rate" in str(e).lower():
                if attempt < max_retries:
                    delay = min(backoff_factor ** attempt, 30)
                    logger.warning(
                        "LLM rate limit hit (attempt %d/%d): %s — retrying in %.1fs",
                        attempt + 1, 1 + max_retries, e, delay,
                    )
                    _time.sleep(delay)
                else:
                    last_exc = e
                    break
            else:
                # Non-retryable: output parsing errors, auth failures, etc.
                last_exc = e
                break

    logger.error("LLM call exhausted all %d retries: %s", max_retries, last_exc)
    raise last_exc  # type: ignore[misc]


async def _retry_invoke_async(llm, messages, max_retries: int | None = None, backoff_factor: float | None = None):
    """Invoke an LLM with exponential backoff on transient failures (async).

    Uses ``asyncio.to_thread()`` so the synchronous ``llm.invoke()`` does not
    block the event loop.  Uses ``await asyncio.sleep()`` for retries.

    Retries on TimeoutError, ConnectionError, OSError, and RateLimitError.
    Returns the last result (whether successful or not).
    """
    if max_retries is None:
        max_retries = int(os.environ.get("LLM_MAX_RETRIES", "3"))
    if backoff_factor is None:
        backoff_factor = float(os.environ.get("LLM_RETRY_BACKOFF", "1.5"))

    last_exc: Exception | None = None
    for attempt in range(1 + max_retries):
        try:
            logger.debug("[LLM] invoking attempt %d/%d", attempt + 1, 1 + max_retries)
            # llm.invoke() is synchronous — run in thread pool to avoid
            # blocking the event loop (critical for WS interview flow).
            result = await asyncio.to_thread(llm.invoke, messages)
            logger.debug("[LLM] invoke returned, type=%s", type(result).__name__)
            return result
        except (TimeoutError, ConnectionError, OSError) as e:
            last_exc = e
            if attempt < max_retries:
                delay = min(backoff_factor ** attempt, 30)
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt + 1, 1 + max_retries, e, delay,
                )
                await asyncio.sleep(delay)
        except Exception as e:
            # RateLimitError (429) is retryable — treat like other transient errors
            if "rate_limit" in type(e).__name__.lower() or "rate" in str(e).lower():
                if attempt < max_retries:
                    delay = min(backoff_factor ** attempt, 30)
                    logger.warning(
                        "LLM rate limit hit (attempt %d/%d): %s — retrying in %.1fs",
                        attempt + 1, 1 + max_retries, e, delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    last_exc = e
                    break
            else:
                # Non-retryable: output parsing errors, auth failures, etc.
                last_exc = e
                break

    logger.error("LLM call exhausted all %d retries: %s", max_retries, last_exc)
    raise last_exc  # type: ignore[misc]


# Phase 16c: default temperatures per node
_DEFAULT_TEMPERATURES = {
    "interviewer": 0.7,
    "evaluator": 0.1,
    "report": 0.3,
}


def _build_llm(temperature: float | None = None, node_name: str = "interviewer"):
    """Create the LLM instance for a given node.

    Defaults to LM Studio (OpenAI-compatible) at http://127.0.0.1:1234.

    Args:
        temperature: Override default. Pass None to use node-specific default.
        node_name: One of "interviewer", "evaluator", "report".
    """
    lm_url = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234/v1")
    model = os.environ.get("LM_STUDIO_MODEL", "qwen3.6-35b-a3b-mlx")
    api_key = os.environ.get("LM_STUDIO_API_KEY", "not-needed")

    # Phase 16c: env var override per node, falling back to node-specific default
    env_temp = os.environ.get(f"{node_name.upper()}_TEMPERATURE")
    temp = float(env_temp) if env_temp is not None else (temperature if temperature is not None else _DEFAULT_TEMPERATURES.get(node_name, 0.7))

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=lm_url,
        temperature=temp,
    )
    logger.debug("LLM: model=%s url=%s temp=%.1f node=%s", model, lm_url, temp, node_name)
    return llm


def _format_topic_coverage(coverage: dict) -> str:
    """Human-readable string of topic coverage for prompt injection."""
    lines = [f"  - {topic}: {status}" for topic, status in coverage.items()]
    return "\n".join(lines)


def _history_to_text(history: list) -> str:
    """Convert LangChain message history into a single text block.

    The LM Studio model's Jinja chat template breaks when individual
    LangChain message objects (especially AIMessage) are passed in the
    messages list.  Instead we flatten the entire conversation into one
    human message so the template only ever sees SystemMessage + HumanMessage.

    Deprecated: replaced by _build_history_context() with sliding window.
    Kept for backward compatibility.
    """
    parts: list[str] = []
    for msg in history:
        role = msg.type  # 'human', 'ai', 'system'
        parts.append(f"[{role.upper()}]: {msg.content}")
    return "\n".join(parts) if parts else "(no conversation yet)"


def _build_history_context(
    history: list,
    conversation_summary: str,
    window_size: int | None = None,
) -> str:
    """Build structured conversation context using a sliding window.

    Keeps full history in ``conversation_history`` (for reports), but only
    injects the last *N* turns into the interviewer prompt.  Older context
    is summarized into a running digest stored in ``conversation_summary``.

    Args:
        history: Full LangChain message list.
        conversation_summary: Running summary from prior turns.
        window_size: Number of recent turns to include verbatim.

    Returns:
        A formatted string with the summary section (if any) and recent turns.
    """
    if window_size is None:
        window_size = int(os.environ.get("CONTEXT_WINDOW_TURNS", "6"))

    # Extract only human/AI messages (skip SystemMessage — it's prompt context)
    dialogue = [m for m in history if hasattr(m, "type") and m.type in ("human", "ai")]

    if not dialogue:
        return "(no conversation yet)"

    # Keep only the last 2*window_size messages (window_size turns = 2 messages each)
    recent = dialogue[-(window_size * 2):] if len(dialogue) > window_size * 2 else dialogue

    # Format recent turns
    turn_lines: list[str] = []
    turn_num = 0
    speaker = None
    for msg in recent:
        if speaker is None:
            turn_num += 1
            speaker = msg.type
        if msg.type != speaker:
            turn_num += 1
            speaker = msg.type
        label = "Interviewer" if speaker == "ai" else "Interviewee"
        turn_lines.append(f"  Turn {turn_num}: {label}: {msg.content}")
    recent_text = "\n".join(turn_lines)

    # Build summary section
    if conversation_summary:
        summary_section = f"Previously Covered Topics:\n{conversation_summary}"
    else:
        summary_section = "(No previously covered topics yet.)"

    from src.prompts import HISTORY_CONTEXT_TEMPLATE
    return HISTORY_CONTEXT_TEMPLATE.format(
        conversation_summary_section=summary_section,
        recent_turns=recent_text,
        window_size=window_size,
    )


async def _periodic_summarization(state: InterviewState) -> str | None:
    """Summarize the oldest conversation turns outside the sliding window.

    Called after every evaluation.  When the conversation grows beyond
    2x the window size, the oldest window-sized chunk is condensed into
    a topic-level summary and returned.

    Returns:
        The new summary string, or None if no summarization was needed.
    """
    window_size = int(os.environ.get("CONTEXT_WINDOW_TURNS", "6"))
    threshold = window_size * 2  # Summarize when history exceeds 2x window

    history = state.get("conversation_history", [])
    if len(history) <= threshold:
        return None

    target_topics = state.get("target_topics", [])
    topics_str = ", ".join(target_topics) if target_topics else "(none specified)"

    # Extract dialogue messages for the summarization LLM
    dialogue = [m for m in history if hasattr(m, "type") and m.type in ("human", "ai")]
    old_turns = dialogue[:window_size * 2]  # Oldest window-sized chunk

    # Format old turns for the prompt
    old_lines: list[str] = []
    for msg in old_turns:
        label = "Interviewer" if msg.type == "ai" else "Interviewee"
        old_lines.append(f"{label}: {msg.content}")
    old_text = "\n".join(old_lines)

    from src.prompts import SUMMARIZATION_PROMPT
    prompt = SUMMARIZATION_PROMPT.format(
        target_topics=topics_str,
        old_conversation=old_text,
    )

    llm = _build_llm(temperature=0.3, node_name="report")
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content="Summarize the conversation above."),
    ]

    try:
        result = await _retry_invoke_async(llm, messages)
        content = result.content if hasattr(result, "content") else str(result)
        return content.strip()
    except Exception as e:
        logger.warning("Periodic summarization failed: %s", e)
        return None


def _pick_next_topic(state: InterviewState) -> str | None:
    """Select the highest-priority uncovered topic.

    Legacy fallback — simple first-match by coverage status order.
    Phase 15a prefers _strategic_topic_selection.
    """
    coverage = state.get("topic_coverage", {})
    # Priority: unaddressed > partially_covered
    for status in ("unaddressed", "partially_covered"):
        for topic, current_status in coverage.items():
            if current_status == status:
                return topic
    return None


def _strategic_topic_selection(state: InterviewState) -> str | None:
    """Select the next topic using strategic heuristics (Phase 15a).

    Ordering: unaddressed > partially_covered > fully_covered
    Within each tier, breaks ties using:
      1. TOPIC_PRIORITY_ORDER env var (comma-separated list)
      2. Fewest turns so far (balance)
      3. Alphabetical (deterministic fallback)
    """
    coverage = state.get("topic_coverage", {})
    if not coverage:
        return None

    # Build priority map from env var (lower idx = higher priority)
    priority_order: dict[str, int] = {}
    raw = os.environ.get("TOPIC_PRIORITY_ORDER", "")
    if raw.strip():
        for idx, name in enumerate(raw.split(",")):
            name = name.strip()
            if name:
                priority_order[name] = idx

    # Group topics by coverage status
    tiers: dict[str, list[str]] = {"unaddressed": [], "partially_covered": [], "fully_covered": []}
    for topic, status in coverage.items():
        if status in tiers:
            tiers[status].append(topic)

    # Pick the highest-priority non-empty tier
    for status in ("unaddressed", "partially_covered", "fully_covered"):
        candidates = tiers[status]
        if not candidates:
            continue

        # Sort by: priority_order asc (lower idx = higher priority),
        # then topic_turn_counts asc (fewer turns first), then alphabetical
        turn_counts = state.get("topic_turn_counts", {})

        def sort_key(topic: str) -> tuple[int, int, str]:
            prio = priority_order.get(topic, 999)  # 999 = not in priority list
            turns = turn_counts.get(topic, 0)
            return (prio, turns, topic)

        candidates.sort(key=sort_key)
        return candidates[0]

    return None


def _get_urgency_level(state: InterviewState) -> str:
    """Determine urgency level based on time elapsed vs. time allocated (Phase 15c).

    Returns one of: "normal", "caution", "urgent", "wrap-up"
    """
    elapsed = state.get("time_elapsed_mins", 0)
    allocated = state.get("time_allocated_mins", 10)
    if allocated <= 0:
        return "wrap-up"
    ratio = elapsed / allocated
    if ratio < 0.6:
        return "normal"
    if ratio < 0.8:
        return "caution"
    if ratio < 0.95:
        return "urgent"
    return "wrap-up"


def _urgency_instruction(urgency: str) -> str:
    """Return urgency-specific instructions for the interviewer prompt (Phase 15c)."""
    if urgency == "normal":
        return ""
    if urgency == "caution":
        return (
            "\n\nCAUTION: You have reached 60-80% of your time budget. "
            "Consider wrapping up topics you've covered well and moving to uncovered areas."
        )
    if urgency == "urgent":
        return (
            "\n\nURGENT: You are past 80% of your time budget. "
            "Skip secondary topics. Focus only on uncovered or partially covered topics."
        )
    # wrap-up
    return (
        "\n\nWRAP-UP: Time is almost up. Ask one final question on the most critical "
        "uncovered topic, then begin your closing remarks. Set route to \"end\"."
    )


def _build_transition_hint(state: InterviewState) -> str:
    """Build a transition hint for the interviewer prompt (Phase 29).

    When the router picks a new topic and urgency is not urgent/wrap-up,
    inject a transition hint that encourages natural bridging between topics.

    Returns an empty string if no transition hint is needed (opening turn,
    same topic as before, urgent/wrap-up urgency, or no previous topic).
    """
    urgency = state.get("urgency_level")
    if urgency in ("urgent", "wrap-up"):
        return ""

    previous_topic = state.get("previous_topic")
    current_topic = state.get("current_topic")

    if not previous_topic or not current_topic or previous_topic == current_topic:
        return ""

    from src.prompts import TRANSITION_HINT_TEMPLATE
    return TRANSITION_HINT_TEMPLATE.format(
        previous_topic=previous_topic,
        next_topic=current_topic,
    )


def _is_time_up(state: InterviewState) -> bool:
    """Check whether the time budget has been exhausted."""
    return state.get("time_elapsed_mins", 0) >= state.get("time_allocated_mins", 10)


def _is_all_covered(state: InterviewState) -> bool:
    """Check whether all critical (unaddressed) topics are resolved.

    With a template, requires each topic to have reached its per-topic
    ``min_turns`` threshold AND ``fully_covered`` status.

    Without a template, requires at least 3 completed turns (global
    ``MIN_TURNS_BEFORE_END``) before considering early termination.
    With fewer turns, the evaluator may have marked topics as covered based on
    insufficient data — brief responses shouldn't shortcut the interview.
    """
    template = state.get("_template")
    coverage = state.get("topic_coverage", {})

    # Global minimum turns guard (legacy path) — always checked first
    if template is None:
        MIN_TURNS_BEFORE_END = int(os.environ.get("MIN_TURNS_BEFORE_END", "3"))
        if state.get("turn_count", 0) < MIN_TURNS_BEFORE_END:
            return False
        if not coverage:
            return True
        return all(s == "fully_covered" for s in coverage.values())

    # Phase 21: per-topic min_turns from template
    topic_turn_counts = state.get("topic_turn_counts", {})
    for tt in template.topics:
        status = coverage.get(tt.name, "unaddressed")
        if status != "fully_covered":
            return False
        min_t = getattr(tt, "min_turns", 1)
        actual = topic_turn_counts.get(tt.name, 0)
        if actual < min_t:
            return False
    return True


def _has_minimum_coverage(state: InterviewState) -> bool:
    """Check whether enough topics have been addressed to end gracefully.

    Returns True if at least 3/4 of topics have received at least one
    question (status is not 'unaddressed'). This prevents the interview
    from ending with most topics completely untouched.

    Uses ceiling division so that, e.g., 3 topics require all 3 addressed
    (not 2) before the interview can end via this path.
    """
    coverage = state.get("topic_coverage", {})
    if not coverage:
        return True
    import math

    addressed = sum(1 for s in coverage.values() if s != "unaddressed")
    threshold = math.ceil(len(coverage) * 3 / 4)
    return addressed >= threshold


def _keyword_match_coverage(response: str, topics: list[str]) -> dict[str, str]:
    """Detect topic coverage via keyword overlap as a fallback for the LLM evaluator.

    For each topic, checks if any word from the topic name (2+ chars) appears
    in the response (case-insensitive). Returns a dict mapping matched topics
    to "partially_covered".
    """
    if not response or not topics:
        return {}

    words = set()
    for word in response.lower().split():
        cleaned = word.strip(".,!?;:\"'()[]{}—")
        if len(cleaned) >= 2:
            words.add(cleaned)

    matched: dict[str, str] = {}
    for topic in topics:
        topic_words = {w.strip(".,!?;:\"'()[]{}—") for w in topic.lower().split()}
        topic_words = {w for w in topic_words if len(w) >= 2}
        if topic_words & words:
            matched[topic] = "partially_covered"

    return matched


def _semantic_match_coverage(response: str, topics: list[str]) -> dict[str, str]:
    """Detect topic coverage via semantic similarity as a fallback for the LLM evaluator.

    Uses ``sentence-transformers/all-MiniLM-L6-v2`` to compute cosine similarity
    between the response embedding and each topic name embedding. Topics with
    similarity above ``SEMANTIC_MATCH_THRESHOLD`` (default: 0.6) are marked
    as ``partially_covered``.

    Gracefully degrades to an empty dict if ``sentence-transformers`` is not
    installed. Embeddings are computed on each call (lazy, only triggered on
    LLM failure path) — topic embeddings are cached within the call.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except ImportError:
        return {}

    threshold = float(os.environ.get("SEMANTIC_MATCH_THRESHOLD", "0.6"))

    # Load model lazily — cached via a module-level singleton to avoid
    # re-loading on every call within the same process.
    global _semantic_model
    if "_semantic_model" not in globals():
        try:
            _semantic_model = SentenceTransformer("all-MiniLM-L6-v2")  # type: ignore[name-defined]
        except Exception as e:
            logger.warning("Failed to load semantic embedding model: %s — falling back to keyword matching", e)
            return {}

    model = _semantic_model  # type: ignore[name-defined]

    # Compute embedding for the response
    try:
        response_emb = model.encode([response], normalize_embeddings=True)
    except Exception:
        return {}

    matched: dict[str, str] = {}
    for topic in topics:
        try:
            topic_emb = model.encode([topic], normalize_embeddings=True)
            sim = float(np.dot(response_emb[0], topic_emb[0]))  # cosine sim (already normalized)
            if sim > threshold:
                matched[topic] = "partially_covered"
        except Exception:
            continue

    return matched


# ---------------------------------------------------------------------------
# Node: Interviewer
# ---------------------------------------------------------------------------

async def interviewer_node(state: InterviewState) -> InterviewState:
    """Generate the interviewer's next utterance and inject it into state."""
    logger.debug("[NODE] interviewer_node entered, turn=%d", state.get("turn_count", 0))
    # Guard: if the previous node set next_step to "end" (e.g. user quit),
    # skip generating a new utterance and let the router terminate the graph.
    if state.get("next_step") == "end":
        logger.debug("[NODE] interviewer_node: next_step=end, returning")
        return state

    llm = _build_llm(node_name="interviewer").with_structured_output(InterviewerOutput)

    target_topics = state.get("target_topics", [])
    coverage = state.get("topic_coverage", {})
    history = state.get("conversation_history", [])

    # Build the system prompt with current state context
    coverage_str = _format_topic_coverage(coverage)
    time_left = state.get("time_allocated_mins", 10) - state.get("time_elapsed_mins", 0)

    # Phase 20/21: build "Topics to Explore" and "Topic Details" from template
    template = state.get("_template")
    topics_to_explore_lines: list[str] = []
    topic_details_lines: list[str] = []
    if template:
        for tt in template.topics:
            status = coverage.get(tt.name, "unaddressed")
            if status != "fully_covered":
                topics_to_explore_lines.append(f"  - {tt.name} ({status})")
            if tt.description:
                detail_lines = [f"    Description: {tt.description}"]
                if tt.sub_questions:
                    detail_lines.append(f"    Suggested questions: {', '.join(tt.sub_questions[:3])}")
                topic_details_lines.append(f"  {tt.name}:")
                topic_details_lines.extend(detail_lines)
    topics_to_explore = "\n".join(topics_to_explore_lines) if topics_to_explore_lines else "(none — all topics covered)"
    topic_details = "\n".join(topic_details_lines) if topic_details_lines else "(none)"

    # Check if this is the opening turn
    is_opening = state.get("turn_count", 0) == 0 and not any(
        isinstance(m, HumanMessage) for m in history
    )

    # Phase 12: check if the last response was incomplete (truncated/cut off)
    last_response_incomplete = state.get("last_response_incomplete", False)

    # Phase 15c: compute urgency level
    urgency_level = _get_urgency_level(state)

    if is_opening:
        from src.prompts import OPENING_PROMPT
        system_prompt = OPENING_PROMPT.format(
            target_topics=", ".join(target_topics),
            time_allocated_mins=state.get("time_allocated_mins", 10),
        )
    else:
        from src.prompts import INTERVIEWER_SYSTEM_PROMPT

        # Phase 15c: urgency-specific instructions
        urgency = _urgency_instruction(urgency_level)

        # Phase 12: inform interviewer about incomplete last response
        incomplete_note = ""
        if last_response_incomplete:
            incomplete_note = (
                "\n\nNOTE: The user's last response was cut off mid-speech (likely due to audio recording ending prematurely). "
                "Repeat your previous question or rephrase it so the user can finish their answer."
            )

        # Phase 15b: inject probing directive if active
        probing_instruction = state.get("probing_instruction")
        probe_note = ""
        if probing_instruction:
            probe_note = (
                f"\n\nPROBE DIRECTIVE: {probing_instruction}"
            )

        # Phase 45: inject paralinguistic/emotion signal when thresholds were crossed
        voice_signal = state.get("voice_signal", "")
        if voice_signal:
            probe_note += f"\n\nRESPONDENT ENGAGEMENT SIGNAL: {voice_signal}"
            logger.debug("[interviewer_node] voice_signal injected into prompt: %s", voice_signal[:120])

        # Phase 29: build transition hint for topic switches
        transition_hint = _build_transition_hint(state)

        system_prompt = INTERVIEWER_SYSTEM_PROMPT.format(
            target_topics=", ".join(target_topics),
            topic_coverage=coverage_str,
            time_allocated_mins=state.get("time_allocated_mins", 10),
            time_elapsed_mins=state.get("time_elapsed_mins", 0),
            topics_to_explore=topics_to_explore,
            topic_details=topic_details,
        ) + urgency + incomplete_note + probe_note

    # Phase 24: Build structured conversation context with sliding window.
    # Keeps full history in state (for reports), but only injects the last
    # N turns (default: 6) into the prompt.  Older context is summarized.
    conversation_summary = state.get("conversation_summary", "")
    conversation_context = _build_history_context(history, conversation_summary)

    if is_opening:
        coverage_str = _format_topic_coverage(coverage)
        user_message = (
            f"{system_prompt}\n\n"
            f"Conversation Context:\n{conversation_context}\n\n"
            f"Topic Coverage:\n{coverage_str}\n\n"
            f"Please begin the interview with an introduction and your first question."
        )
    else:
        transition_section = f"\n\n{transition_hint}" if transition_hint else ""
        user_message = (
            f"{system_prompt}\n\n"
            f"{conversation_context}\n\n"
            f"{urgency}{incomplete_note}{probe_note}"
            f"{transition_section}"
            f"Please formulate your next question or follow-up."
        )

    # Call LLM — only SystemMessage + HumanMessage, bypasses Jinja template issues
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
    try:
        result = await _retry_invoke_async(llm, messages)
    except Exception as e:
        logger.error("Interviewer LLM call failed: %s", e)
        state["llm_error_count"] = state.get("llm_error_count", 0) + 1
        # Continue the interview with a generic follow-up instead of ending
        fallback_utterance = "Let me rephrase that. Could you share your thoughts on this?"
        return {
            "last_interviewer_utterance": fallback_utterance,
            "next_step": "listen_and_evaluate",
            "conversation_history": list(history) + [AIMessage(content=fallback_utterance)],
        }

    # Extract structured output
    if isinstance(result, InterviewerOutput):
        utterance = result.utterance
        route = result.route
        focus_topic = result.focus_topic
    else:
        # Fallback: try to parse JSON from raw string
        try:
            data = json.loads(result.content if hasattr(result, "content") else str(result))
            utterance = data.get("utterance", "Thank you for your time.")
            route = data.get("route", "listen_and_evaluate")  # Continue on parse failure
            focus_topic = data.get("focus_topic")
        except (json.JSONDecodeError, AttributeError, TypeError) as e:
            logger.warning(
                "Interviewer structured output failed, JSON fallback also failed: %s — raw: %s",
                e, str(result.content if hasattr(result, "content") else str(result))[:500],
            )
            utterance = "Thank you for your time."
            route = "listen_and_evaluate"  # Continue instead of ending
            focus_topic = None
            state["llm_error_count"] = state.get("llm_error_count", 0) + 1
            state["structured_output_failures"] = state.get("structured_output_failures", []) + ["interviewer_node"]

    # Update state
    updated_history = list(history)
    updated_history.append(AIMessage(content=utterance))

    # Determine next_step based on route
    next_step = "listen_and_evaluate" if route == "listen_and_evaluate" else "end"

    # Phase 15a: use strategic topic selection for current_topic fallback
    recommended_topic = focus_topic or state.get("current_topic")
    if not recommended_topic:
        # Phase 37: check for manual topic override from control room
        override = _topic_override.pop("__current__", None)
        if override:
            logger.info("Applying topic override: %s", override)
            recommended_topic = override
        else:
            recommended_topic = _strategic_topic_selection(state)

    return {
        "conversation_history": updated_history,
        "last_interviewer_utterance": utterance,
        "current_topic": recommended_topic,
        "next_step": next_step,
        "probing_instruction": None,  # Phase 15b: clear after use
        "urgency_level": urgency_level,  # Phase 15c
        "previous_topic": recommended_topic,  # Phase 29: track for transition hints
        "voice_signal": "",  # Phase 45: clear after consuming in prompt
    }


# ---------------------------------------------------------------------------
# Node: Listen and Evaluate
# ---------------------------------------------------------------------------

async def listen_and_evaluate_node(state: InterviewState) -> InterviewState:
    """Speak the utterance, listen for the response, evaluate coverage, update state.

    Uses async voice I/O (streaming TTS playback, VAD-based STT) so the
    event loop is not blocked during audio operations.
    """
    logger.debug("[NODE] listen_and_evaluate_node entered, utterance=%s", state.get("last_interviewer_utterance", "")[:50] if state.get("last_interviewer_utterance") else "None")
    utterance = state.get("last_interviewer_utterance", "")

    # Phase 40c: async channel (WhatsApp) pre-injects the respondent's answer.
    # When _async_input is set (even empty string), skip all voice I/O.
    async_input = state.get("_async_input")
    if async_input is not None:
        user_response = async_input
        logger.debug("[NODE] async channel: using pre-injected response len=%d", len(user_response))
        if not user_response:
            user_response = "(no response)"
    else:
        voice = get_voice_interface()

        # 1. Speak the interviewer's utterance (async — streaming TTS)
        logger.debug("[NODE] speak_async: %s", utterance[:80])
        if utterance:
            await voice.speak_async(utterance)
            logger.debug("[NODE] speak_async completed")

        # Phase 10: check if stop was requested during TTS playback
        if is_stop_requested():
            print("\n[Stop] Interview interrupted during speech — generating report.")
            return {
                "next_step": "end",
                "last_user_response": "(interrupted)",
                "conversation_history": state.get("conversation_history", []),
                "_async_input": None,
            }

        # 2. Listen for user response (async — VAD + Whisper)
        # Phase 25: voice interface may trigger stop_interview() during transcription
        # (via voice command detection + confirmation flow).
        user_response = await voice.listen_and_transcribe_async()

    # Phase 45: consume voice_signal injected by TurnEngine (WhatsApp) or LiveKit agent.
    # Append to the user response so the evaluator and interviewer both see it.
    voice_signal = state.get("voice_signal", "")
    if voice_signal:
        logger.debug("[NODE] voice_signal present: %s", voice_signal[:120])

    # Show STT result for interviewer validation
    if user_response:
        print(f"\n{'=' * 60}")
        print(f"[STT Result] \"{user_response}\"")
        print(f"{'=' * 60}")
    else:
        print("\n[STT Result] (no response captured)")

    # Phase 10/25: check if stop was requested during TTS or transcription.
    # The voice interface's confirmation handler (Phase 25) calls stop_interview()
    # after the user confirms, so this single check covers both interruption
    # during recording and confirmed voice stop commands.
    if is_stop_requested():
        # Distinguish voice command from manual interruption
        if user_response == "":
            # Voice interface returned empty after confirming a stop command
            print("\n[Stop] Interview ended via voice command — generating report.")
            return {
                "next_step": "end",
                "last_user_response": "(ended via voice command)",
                "conversation_history": state.get("conversation_history", []),
            }
        print("\n[Stop] Interview interrupted — generating report.")
        return {
            "next_step": "end",
            "last_user_response": "(interrupted)",
            "conversation_history": state.get("conversation_history", []),
        }

    # Handle quit command
    if user_response.lower() in ("quit", "exit", "q"):
        return {
            "next_step": "end",
            "last_user_response": user_response,
            "conversation_history": state.get("conversation_history", [])
            + [HumanMessage(content=user_response)],
        }

    if not user_response:
        # No response — ask a repeat or move on
        user_response = "(no response)"

    # 3. Evaluate coverage with a hidden LLM call
    llm = _build_llm(node_name="evaluator").with_structured_output(EvaluatorOutput)

    coverage = state.get("topic_coverage", {})
    coverage_str = _format_topic_coverage(coverage)
    target_topics = state.get("target_topics", [])
    target_topics_list = "\n".join(f"  - {t}" for t in target_topics) if target_topics else "(none specified)"

    # Phase 12: get response duration from voice interface
    voice = get_voice_interface()
    duration_secs = getattr(voice, "_last_response_duration_secs", 0.0) or None

    from src.prompts import EVALUATOR_SYSTEM_PROMPT
    evaluator_prompt = EVALUATOR_SYSTEM_PROMPT.format(
        target_topics_list=target_topics_list,
        user_response=user_response,
        topic_coverage=coverage_str,
        duration_secs=duration_secs if duration_secs is not None else "unknown",
    )

    try:
        # The model requires a user message in the conversation for its template to render.
        eval_messages = [SystemMessage(content=evaluator_prompt), HumanMessage(content="Please evaluate the response above.")]
        eval_result = await _retry_invoke_async(llm, eval_messages)

        if isinstance(eval_result, EvaluatorOutput):
            coverage_updates = eval_result.topic_coverage_updates
            new_confidence = eval_result.topic_confidence
            next_topic = eval_result.next_recommended_topic
            probing_needed = eval_result.probing_needed
            probing_hint = eval_result.probing_hint
            completeness_score = eval_result.completeness_score
            response_complete = eval_result.response_complete
            incompleteness_reason = eval_result.incompleteness_reason
        else:
            # Fallback: parse JSON
            try:
                data = json.loads(eval_result.content if hasattr(eval_result, "content") else str(eval_result))
                coverage_updates = data.get("topic_coverage_updates", {})
                new_confidence = data.get("topic_confidence", {})
                next_topic = data.get("next_recommended_topic")
                probing_needed = data.get("probing_needed", False)
                probing_hint = data.get("probing_hint")
                completeness_score = float(data.get("completeness_score", 100.0))
                response_complete = data.get("response_complete", True)
                incompleteness_reason = data.get("incompleteness_reason")
            except (json.JSONDecodeError, AttributeError, TypeError) as e:
                logger.warning(
                    "Evaluator structured output failed, JSON fallback also failed: %s — raw: %s",
                    e, str(eval_result.content if hasattr(eval_result, "content") else str(eval_result))[:500],
                )
                coverage_updates = {}
                new_confidence = {}
                next_topic = None
                probing_needed = False
                probing_hint = None
                completeness_score = 100.0
                response_complete = True
                incompleteness_reason = None
                state["llm_error_count"] = state.get("llm_error_count", 0) + 1
                state["structured_output_failures"] = state.get("structured_output_failures", []) + ["evaluator_node"]
    except Exception as e:
        logger.error("Evaluator LLM call failed: %s", e)
        state["llm_error_count"] = state.get("llm_error_count", 0) + 1
        coverage_updates = {}
        new_confidence = {}
        next_topic = None
        probing_needed = False
        probing_hint = None
        completeness_score = 100.0
        response_complete = True
        incompleteness_reason = None

    # Phase 31: Derive response_complete from completeness_score if not already set
    if not response_complete and completeness_score >= 30:
        response_complete = True
    elif response_complete and completeness_score < 30:
        response_complete = False

    # 4. Apply coverage updates (skip if response was incomplete)
    new_coverage = dict(coverage)
    if response_complete:
        for topic, status in coverage_updates.items():
            if topic in new_coverage:
                # Only upgrade status, never downgrade
                order = ("unaddressed", "partially_covered", "fully_covered")
                if order.index(status) > order.index(new_coverage[topic]):
                    new_coverage[topic] = status

        # Phase 21/33: Fallback chain — LLM evaluator → semantic matching → keyword matching
        if not coverage_updates:
            semantic_matches = _semantic_match_coverage(user_response, target_topics)
            if semantic_matches:
                for topic, status in semantic_matches.items():
                    if topic in new_coverage:
                        order = ("unaddressed", "partially_covered", "fully_covered")
                        if order.index(status) > order.index(new_coverage[topic]):
                            new_coverage[topic] = status
            else:
                # Graceful degradation: semantic unavailable, fall back to keyword
                keyword_matches = _keyword_match_coverage(user_response, target_topics)
                for topic, status in keyword_matches.items():
                    if topic in new_coverage:
                        order = ("unaddressed", "partially_covered", "fully_covered")
                        if order.index(status) > order.index(new_coverage[topic]):
                            new_coverage[topic] = status
    else:
        # Phase 12: response was truncated — keep coverage unchanged
        pass

    # 5. Update time, turn count, and topic turn counts
    # Phase 14c: use actual elapsed time from monotonic start, not fixed increments
    start_time = state.get("interview_start_time", _time.monotonic())
    new_elapsed = (_time.monotonic() - start_time) / 60.0
    new_turn = state.get("turn_count", 0) + 1

    # Phase 15a: track per-topic turn counts
    topic_turn_counts = dict(state.get("topic_turn_counts", {}))
    active_topic = state.get("current_topic")
    if active_topic:
        topic_turn_counts[active_topic] = topic_turn_counts.get(active_topic, 0) + 1

    # 6. Build next_recommended topic if needed
    old_topic = state.get("current_topic")
    if probing_needed and probing_hint:
        # Keep current topic for probing
        recommended = old_topic
    else:
        recommended = next_topic or _strategic_topic_selection(state)

    # Phase 36: set topic_transition_text when switching topics
    topic_transition_text: str | None = None
    if recommended is not None and recommended != old_topic:
        from src.prompts import TRANSITION_TEMPLATES
        import random
        template = random.choice(TRANSITION_TEMPLATES)
        topic_transition_text = template.format(next_topic=recommended)

    # 7. Merge confidence scores (Phase 21)
    old_confidence = dict(state.get("topic_confidence", {}))
    for topic, score in new_confidence.items():
        if topic in old_confidence:
            # Smooth update: weighted average favoring the new score
            old_confidence[topic] = 0.5 * old_confidence[topic] + 0.5 * score
        else:
            old_confidence[topic] = score

    # 8. Add user response to history.
    # For async channels (_async_input was set), the HumanMessage was already
    # appended via the add_messages reducer when ainvoke was called with
    # {"conversation_history": [HumanMessage(...)]}. Avoid double-appending.
    updated_history = list(state.get("conversation_history", []))
    if async_input is None:
        # Voice channel: append here (voice interface provided the response)
        updated_history.append(HumanMessage(content=user_response))

    # Phase 45: voice_signal stays in state; interviewer_node reads and clears it.
    # (The SystemMessage approach was removed — _build_history_context filters system msgs.)

    # Phase 24: Periodic summarization — condense oldest turns outside the window
    new_summary = state.get("conversation_summary", "")
    try:
        summary_result = await _periodic_summarization({
            "conversation_history": updated_history,
            "target_topics": target_topics,
        })
        if summary_result:
            new_summary = summary_result
    except Exception:
        pass  # Non-critical — interview continues even if summarization fails

    # 9. Determine next step
    next_step = "interviewer_speak"

    # Phase 15c: compute urgency for observability
    urgency_level = _get_urgency_level(state)

    # Phase 15b/31: pass graded probing_instruction to interviewer based on completeness score
    new_probing_instruction = None
    if probing_needed and probing_hint:
        new_probing_instruction = f"Probe deeper on: {probing_hint}"
    elif completeness_score < 30 and completeness_score > 0:
        new_probing_instruction = "Response was very thin. Probe directly: 'Could you elaborate on that?'"
    elif completeness_score < 60 and completeness_score >= 30:
        new_probing_instruction = f"Response was partial (score: {completeness_score:.0f}/100). Gentle probe: 'Interesting — can you tell me more about {probing_hint or 'this topic'}?'" if probing_hint else f"Response was partial (score: {completeness_score:.0f}/100). Gentle probe: 'Can you tell me more about this?'"
    elif completeness_score < 81 and completeness_score >= 60:
        new_probing_instruction = f"Response was adequate (score: {completeness_score:.0f}/100). Optional probe if time permits: 'Can you share any specifics about {probing_hint or 'that'}?'" if probing_hint else f"Response was adequate (score: {completeness_score:.0f}/100). Optional probe if time permits."

    # Phase 17: track consecutive probes to prevent infinite loops
    new_consecutive_probes = state.get("consecutive_probes", 0)
    if probing_needed:
        new_consecutive_probes += 1
    elif recommended != old_topic:
        # Topic changed — reset probe counter
        new_consecutive_probes = 0

    return {
        "topic_coverage": new_coverage,
        "current_topic": recommended,
        "conversation_history": updated_history,
        "time_elapsed_mins": new_elapsed,
        "turn_count": new_turn,
        "next_step": next_step,
        "last_user_response": user_response,
        "response_duration_secs": duration_secs,
        "last_response_incomplete": not response_complete,
        "completeness_score": completeness_score,  # Phase 31
        "topic_turn_counts": topic_turn_counts,  # Phase 15a
        "probing_instruction": new_probing_instruction,  # Phase 15b
        "urgency_level": urgency_level,  # Phase 15c
        "consecutive_probes": new_consecutive_probes,  # Phase 17
        "topic_confidence": old_confidence,  # Phase 21
        "conversation_summary": new_summary,  # Phase 24
        "topic_transition_text": topic_transition_text,  # Phase 36
        "_async_input": None,  # Phase 40c: clear after use so next resume starts fresh
        # voice_signal is NOT cleared here — interviewer_node reads and clears it
    }


# ---------------------------------------------------------------------------
# Node: Force Topic Switch
# ---------------------------------------------------------------------------

def force_topic_switch_node(state: InterviewState) -> InterviewState:
    """Reset probe counter and pick a new topic when probing is exhausted.

    When consecutive_probes hits MAX_CONSECUTIVE_PROBES, the current topic
    is not yielding new information. Instead of ending the interview, reset
    the counter and force exploration of a different topic.
    """
    new_topic = _strategic_topic_selection(state)
    return {
        "consecutive_probes": 0,
        "current_topic": new_topic,
        "probing_instruction": None,
    }


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def route_graph(state: InterviewState) -> str:
    """Conditional router after interviewer_node.

    Routes to:
        "listen_and_evaluate" — continue the interview loop
        "generate_report" — interview is over, produce the report
    """
    MIN_TURNS_BEFORE_END = int(os.environ.get("MIN_TURNS_BEFORE_END", "3"))
    next_step = state.get("next_step")

    # Phase 10: stop signal overrides all other routing
    if is_stop_requested():
        return "generate_report"

    # Explicit end signal from interviewer — only allowed after minimum turns
    if next_step == "end" and state.get("turn_count", 0) >= MIN_TURNS_BEFORE_END:
        return "generate_report"

    # Time budget exhausted
    if _is_time_up(state):
        return "generate_report"

    # Max turns exceeded — hard limit to prevent infinite loops
    if state.get("turn_count", 0) >= state.get("max_turns", 20):
        logger.info("Interview ended: max turns (%d) reached", state.get("max_turns", 20))
        return "generate_report"

    # Too many consecutive probes — force topic switch instead of ending
    consecutive_probes = state.get("consecutive_probes", 0)
    MAX_CONSECUTIVE_PROBES = int(os.environ.get("MAX_CONSECUTIVE_PROBES", "5"))
    if consecutive_probes >= MAX_CONSECUTIVE_PROBES:
        logger.info("Probe limit reached (%d), forcing topic switch", consecutive_probes)
        return "force_topic_switch"

    # Graceful termination: if most topics are covered, end even if not all are fully covered
    if _has_minimum_coverage(state) and state.get("turn_count", 0) >= MIN_TURNS_BEFORE_END:
        addressed = sum(1 for s in state.get("topic_coverage", {}).values() if s != "unaddressed")
        total = len(state.get("topic_coverage", {}))
        logger.info("Interview ended: minimum topic coverage met (%d/%d topics addressed)", addressed, total)
        return "generate_report"

    # All topics fully covered
    if _is_all_covered(state):
        return "generate_report"

    # Listen and evaluate node always routes back to interviewer
    # (that's handled by the non-conditional edge in build_interview_graph)
    return "listen_and_evaluate"


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_interview_graph() -> StateGraph:
    """Construct and compile the interview StateGraph."""
    # Lazy import to avoid circular dependency with reporter.py
    from src.reporter import generate_closing_node, generate_report_node

    builder = StateGraph(InterviewState)

    # Add nodes
    builder.add_node("interviewer", interviewer_node)
    builder.add_node("listen_and_evaluate", listen_and_evaluate_node)
    builder.add_node("force_topic_switch", force_topic_switch_node)
    builder.add_node("generate_closing", generate_closing_node)
    builder.add_node("generate_report", generate_report_node)

    # Entry point: start with the interviewer
    builder.set_entry_point("interviewer")

    # Conditional edge after interviewer
    builder.add_conditional_edges(
        "interviewer",
        route_graph,
        {
            "listen_and_evaluate": "listen_and_evaluate",
            "force_topic_switch": "force_topic_switch",
            "generate_report": "generate_closing",
        },
    )

    # Non-conditional edges
    builder.add_edge("listen_and_evaluate", "interviewer")
    builder.add_edge("force_topic_switch", "interviewer")
    builder.add_edge("generate_closing", "generate_report")
    builder.add_edge("generate_report", END)

    return builder
