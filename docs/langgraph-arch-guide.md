# LangGraph Agentic Flow — Guidance Document

## 1. System Overview

This is a **spoken-market-research interview agent** built on LangGraph's `StateGraph`. A single interview consists of a loop between an LLM-powered interviewer and a human respondent, with voice I/O (STT/TTS) handling real-time audio. After the interview ends, a closing statement is spoken and a structured report is generated. Multiple interviews can be aggregated into a consolidated cross-interview analysis.

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Interview Graph                                │
│                                                                     │
│   ┌──────────────┐                                                  │
│   │ interviewer  │──────────────┐                                   │
│   │  (LLM)       │              │  route_graph()                    │
│   └──────────────┘              │                                   │
│        ▲                        ▼                                   │
│        │           ┌─────────────────────┐                         │
│        │           │ listen_and_evaluate │                         │
│        │           │  (TTS + STT + LLM)  │                         │
│        │           └─────────────────────┘                         │
│        │                        │                                   │
│        │                  always back                             │
│        └────────────────────────┘                                   │
│                                                                     │
│   route_graph() routes to:                                          │
│     "listen_and_evaluate" — continue loop                           │
│     "force_topic_switch" — reset probe counter, pick new topic      │
│     "generate_closing" — spoken goodbye                             │
│     "generate_report" — write .md file                              │
│                                                                     │
│   listen_and_evaluate → always → "interviewer"                      │
│   force_topic_switch → always → "interviewer"                       │
│   generate_closing → always → "generate_report" → END               │
└─────────────────────────────────────────────────────────────────────┘
```

**Multi-interview aggregation** (`--aggregate <directory>`):
Scans a directory for interview reports (`.md`) or states (`.json`), parses findings from each, and produces a consolidated report identifying consensus findings, divergent views, common themes, and overall market sentiment.

---

## 2. State Schema (`InterviewState`)

The entire graph shares a single `TypedDict, total=False` state with `Annotated` reducers for safe field merging:

| Field | Type | Purpose |
|---|---|---|
| `target_topics` | `list[str]` | Research objectives to cover |
| `topic_coverage` | `Annotated[dict, _merge_topic_coverage]` | Per-topic status: `unaddressed` / `partially_covered` / `fully_covered`. Never downgrades. |
| `current_topic` | `str \| None` | Active topic focus |
| `conversation_history` | `Annotated[list[AnyMessage], add_messages]` | Full LangChain message history |
| `time_allocated_mins` | `float` | Total time budget |
| `time_elapsed_mins` | `Annotated[float, ...]` | Actual cumulative minutes (monotonic, not fixed increments) |
| `turn_count` | `Annotated[int, ...]` | Completed interviewer-respondent rounds |
| `next_step` | `Literal[...]` | Routing control variable |
| `last_interviewer_utterance` | `str \| None` | Text to feed to TTS |
| `last_user_response` | `str \| None` | Latest transcribed respondent text |
| `report_path` | `str \| None` | Output path for the .md report |
| `response_duration_secs` | `float \| None` | Duration of last audio response |
| `last_response_incomplete` | `bool` | Whether last response was truncated |
| `interview_start_time` | `float` | Monotonic timestamp when interview started |
| `llm_error_count` | `Annotated[int, ...]` | Number of LLM call failures |
| `structured_output_failures` | `Annotated[list[str], ...]` | Nodes that fell back from structured output to JSON |
| `topic_turn_counts` | `Annotated[dict[str, int], ...]` | Per-topic turn counts for balanced exploration |
| `probing_instruction` | `str \| None` | Active probing directive; cleared after use |
| `urgency_level` | `Literal["normal", "caution", "urgent", "wrap-up"] \| None` | Current urgency based on time remaining |
| `consecutive_probes` | `Annotated[int, ...]` | Consecutive probing turns; resets on topic change |
| `max_turns` | `Annotated[int, ...]` | Hard limit on total turns |
| `topic_confidence` | `Annotated[dict[str, float], ...]` | Per-topic confidence scores (0-100) |
| `_template` | `InterviewTemplate \| None` | YAML template with topic-specific sub-questions and settings |
| `conversation_summary` | `str` | Running topic-level summary of conversations outside the sliding window (Phase 24) |

### Reducers

| Field | Reducer | Behavior |
|---|---|---|
| `conversation_history` | `add_messages` | LangGraph built-in — appends messages, handles updates/deletes |
| `topic_coverage` | `_merge_topic_coverage` | Custom — upgrades status, never downgrades |
| `time_elapsed_mins` | `lambda a, b: b if b is not None else a` | Additive — node value replaces |
| `turn_count` | `lambda a, b: b if b is not None else a` | Additive |
| `llm_error_count` | `lambda a, b: b if b is not None else a` | Additive |
| `structured_output_failures` | `lambda a, b: (a or []) + (b or [])` | List append |
| `topic_turn_counts` | `lambda a, b: {**a, **(b or {})}` | Dict merge |
| `topic_confidence` | `lambda a, b: {**a, **(b or {})}` | Dict merge |

---

## 3. Node Descriptions

### 3.1 `interviewer_node` (LLM-driven question generation)

**Responsibility**: Generate the interviewer's next utterance with strategic topic selection, urgency awareness, and structured probing.

**Flow**:
1. Checks if `next_step == "end"` — if so, returns state unchanged (router terminates).
2. Builds an LLM instance (`ChatOpenAI` pointing to LM Studio/Ollama) with **node-specific temperature** (interviewer: 0.7).
3. Determines if this is the opening turn (`turn_count == 0`) and uses `OPENING_PROMPT`, otherwise `INTERVIEWER_SYSTEM_PROMPT`.
4. Injects current state context:
   - Topic coverage status (formatted as list)
   - Time remaining and urgency level (`normal` / `caution` / `urgent` / `wrap-up`)
   - Incomplete-response flag (repeats question if last response was cut off)
   - Probing directive (if evaluator flagged a shallow answer)
   - Topics to explore and template-based topic details (sub-questions, descriptions)
5. Builds structured conversation context via `_build_history_context()`: keeps full history in state (for reports), but only injects the last N turns (default: 6, configurable via `CONTEXT_WINDOW_TURNS` env var) into the prompt. Older context is summarized into a "Previously Covered Topics" digest stored in `conversation_summary`.
6. Calls LLM with structured output (`InterviewerOutput` Pydantic model).
7. Falls back to JSON parsing if structured output fails, then to a generic follow-up if both fail.
8. Updates state: appends AI message to history, sets `next_step`, updates `current_topic` via strategic selection.

**Structured output model** (`InterviewerOutput`):
```python
utterance: str          # Text to speak
route: Literal["listen_and_evaluate", "end"]  # Continue or terminate
focus_topic: str | None  # Which topic this targets
```

**Strategic topic selection** (`_strategic_topic_selection`):
- Groups topics by coverage status (unaddressed > partially_covered > fully_covered)
- Within each tier, breaks ties using: `TOPIC_PRIORITY_ORDER` env var → fewest turns so far → alphabetical
- Respects per-topic `min_turns` from templates when applicable

**Graduated urgency** (`_get_urgency_level`):
- `< 60%` elapsed: normal (no instruction injected)
- `60-80%`: caution (start wrapping up well-covered topics)
- `80-95%`: urgent (focus only on uncovered/partially covered topics)
- `> 95%`: wrap-up (one final question, then close)

### 3.2 `listen_and_evaluate_node` (Voice I/O + coverage evaluation)

**Responsibility**: Speak the utterance, listen for the response, evaluate coverage, update state.

**Flow**:
1. **Speak**: Calls `voice.speak_async(utterance)` — streaming TTS playback.
2. **Stop check**: If `_stop_requested` is set (user interruption), routes to report.
3. **Listen**: Calls `voice.listen_and_transcribe_async()` — VAD-based recording + Whisper STT.
4. **Stop check**: Another interruption check during recording.
5. **Quit handling**: If user says "quit"/"exit"/"q", routes to report.
6. **Evaluate**: Hidden LLM call with `EvaluatorOutput` schema to assess topic coverage from the response. Includes response duration as a signal for completeness detection.
7. **Apply coverage**: Upgrades topic status (never downgrades). Skips coverage updates if response was incomplete. Fallback chain when LLM returns no updates: semantic matching (`_semantic_match_coverage` with `sentence-transformers/all-MiniLM-L6-v2`, configurable threshold via `SEMANTIC_MATCH_THRESHOLD`) → keyword matching (graceful degradation if `sentence-transformers` not installed).
8. **Update time/turns**: Computes actual elapsed time from `time.monotonic()` start timestamp (not fixed increments). Increments turn count and per-topic turn counts.
9. **Determine next topic**: Uses evaluator's recommendation or `_strategic_topic_selection()`.
10. **Track probing**: Increments `consecutive_probes` when probing is needed; resets when topic changes.
11. **Smooth confidence merge**: Averages old and new confidence scores per topic.
12. **Periodic summarization** (Phase 24): When conversation history exceeds `2 * CONTEXT_WINDOW_TURNS` messages, calls `_periodic_summarization()` to condense the oldest chunk into a topic-level summary stored in `conversation_summary`. Uses report temperature (0.3). Non-critical — interview continues even if summarization fails.
13. **Always routes back** to `interviewer_node`.

**Structured output model** (`EvaluatorOutput`):
```python
topic_coverage_updates: dict[str, Literal[...]]  # Updated statuses
topic_confidence: dict[str, float]                # Per-topic confidence (0-100)
next_recommended_topic: str | None                # Next topic to explore
probing_needed: bool                              # Shallow answer detected
probing_hint: str | None                          # What aspect to probe
response_complete: bool                           # Was the response coherent?
incompleteness_reason: str | None                 # "too_short", "truncated_mid_sentence", "no_audio_captured"
```

### 3.3 `force_topic_switch_node` (Probe limit recovery)

**Responsibility**: Reset the probe counter and force exploration of a new topic when consecutive probing is exhausted.

**Flow**:
1. Calls `_strategic_topic_selection()` to pick a new topic.
2. Resets `consecutive_probes` to 0.
3. Clears `probing_instruction`.
4. Routes back to `interviewer_node`.

**When triggered**: When `consecutive_probes >= MAX_CONSECUTIVE_PROBES` (default: 5), the router routes to this node instead of ending the interview. This prevents the death spiral where the evaluator flags brief-but-complete answers as needing probing, the interviewer probes, the pattern repeats, and the interview terminates prematurely.

### 3.4 `generate_closing_node` (Spoken goodbye)

**Responsibility**: Generate and speak a closing statement before the report is written.

**Flow**:
1. Calls LLM to generate a brief, professional closing statement (2-3 sentences) that thanks the participant, mentions covered topics, and optionally acknowledges uncovered topics.
2. Falls back to a hardcoded message if LLM is unavailable.
3. Calls `voice.speak_async(closing_text)` so the user hears the goodbye.
4. Appends the closing message to `conversation_history`.
5. Routes to `generate_report_node`.

**Crash recovery**: On `KeyboardInterrupt` or exception, `generate_closing_node` is called in the `finally` block (voice may already be closed, so speaking is skipped but the text is still generated for the report).

### 3.5 `generate_report_node` (Post-interview report)

**Responsibility**: Generate interview reports from the completed interview.

**Flow**:
1. Builds a readable transcript from `conversation_history`. Flags responses that appear truncated (lack terminal punctuation or end with ellipsis).
2. Formats coverage status for prompt injection.
3. Includes completeness warnings for truncated responses.
4. Calls LLM with structured output (`ReportSummary` Pydantic model) with **node-specific temperature** (report: 0.3).
5. Writes the requested format(s) to disk based on `report_format` parameter:
   - `"md"` (default): Writes `.md` report with sections: header, coverage, executive summary, topic findings, key quotes, unanswered items, full transcript.
   - `"json"`: Writes `.json` file with `report_metadata` (date, topics, duration, turns, confidence), `topic_coverage`, `conversation_summary`, and all `ReportSummary` fields.
   - `"both"`: Writes both `.md` and `.json` files.

**Structured output model** (`ReportSummary`):
```python
executive_summary: str              # 1-2 paragraph overview
topic_findings: dict[str, str]      # Per-topic insights
key_quotes: list[str]               # Representative verbatim quotes
unanswered_questions: list[str]     # Unresolved topics
confidence_level: Literal["high", "medium", "low"]
to_dict()                         # Serializes to plain dict (Phase 26)
```

**JSON report schema** (Phase 26):
```json
{
  "report_metadata": {"date": "...", "topics": [...], "duration_mins": 10.0, "turn_count": 5, "confidence_level": "medium"},
  "topic_coverage": {"pricing": "fully_covered", ...},
  "conversation_summary": "...",
  "executive_summary": "...",
  "topic_findings": {...},
  "key_quotes": [...],
  "unanswered_questions": [...],
  "confidence_level": "medium"
}
```

---

## 4. Routing Logic (`route_graph`)

The conditional edge after `interviewer_node` decides the next step:

```
route_graph(state):
  1. If _stop_requested (interruption)      → "generate_report"
  2. If interviewer said route="end"         → "generate_report" (min turns guard)
  3. If time_elapsed >= time_allocated       → "generate_report"
  4. If turn_count >= max_turns              → "generate_report"
  5. If consecutive_probes >= MAX_PROBES     → "force_topic_switch"
  6. If minimum coverage met (3/4 topics)    → "generate_report"
  7. If all topics fully_covered (min turns) → "generate_report"
  8. Otherwise                              → "listen_and_evaluate"
```

**Termination guards**:
- `MIN_TURNS_BEFORE_END` (default: 3): Interviewer cannot end before 3 completed turns. Prevents brief responses from shortcutting the interview.
- `max_turns` (default: 20): Hard limit prevents infinite loops.
- `MAX_CONSECUTIVE_PROBES` (default: 5): When hit, forces topic switch instead of ending.
- `_has_minimum_coverage()`: Ends gracefully when 3/4 of topics have been addressed (ceiling division). Prevents ending with most topics untouched.
- `_is_all_covered()`: With templates, checks per-topic `min_turns` AND `fully_covered` status. Without templates, uses global `MIN_TURNS_BEFORE_END`.

**Graceful termination chain**: The interview can end via multiple paths (time, turns, coverage, probe limit), but all pass through `generate_closing` → `generate_report`, ensuring the user always hears a goodbye.

---

## 5. Voice Interface Abstraction

Three implementations share the `VoiceInterface` ABC:

| Interface | Mode | STT | TTS | Turn-taking |
|---|---|---|---|---|
| `MockVoiceInterface` | `VOICE_MODE=mock` | `input()` | `print()` | Terminal |
| `AIVoiceInterface` | `VOICE_MODE=real` | WhisperCppSTT / whisper-cli subprocess | KokoroMLXTTS | Custom RMS VAD |
| `LiveKitVoiceInterface` | `VOICE_MODE=livekit` | WhisperCppSTT | KokoroMLXTTS | LiveKit Agent + Silero VAD |

### VAD Configuration (`VADConfig`)

All VAD parameters are consolidated into a single dataclass loaded from environment variables:

| Parameter | Default | Env Var | Description |
|---|---|---|---|
| `speech_threshold` | 0.03 | `VOICE_SPEECH_THRESHOLD` | Fixed absolute speech detection threshold (RMS). Normal speech RMS ~0.05-0.3. Room noise typically < 0.01-0.03. |
| `silence_timeout` | 10.0 | `VOICE_SILENCE_TIMEOUT` | Seconds of silence before recording stops. |
| `max_recording_secs` | 60.0 | `VOICE_MAX_RECORDING_SECS` | Maximum recording duration. |
| `pre_roll` | 0.5 | `VOICE_VAD_PRE_ROLL` | Seconds buffered before speech starts. |
| `post_roll` | 0.5 | `VOICE_VAD_POST_ROLL` | Seconds buffered after silence. |
| `hysteresis_multiplier` | 1.5 | `VOICE_VAD_HYSTERESIS_MULTIPLIER` | Multiplier above speech_threshold to reset silence counter. |

### Key behaviors:
- **Speech detection**: Uses a fixed absolute threshold (`speech_threshold=0.03`) instead of noise-floor-dependent calculation. 0.03 sits above typical room noise floors (< 0.01-0.03) while reliably catching normal speech (RMS ~0.05-0.3).
- **Hysteresis**: Two-tier threshold — `speech_threshold` triggers speech detection, `hysteresis_threshold` (1.5x) resets silence counter. Brief filler sounds between thresholds don't extend the recording window.
- **Pulsing indicator**: During silence timeout, shows "Still listening..." with dot animation so the user knows the mic is still active.
- **Interruption support**: `stop()` sets a threading event that breaks recording loops and halts TTS playback.
- **Language auto-detection**: Whisper detects language, switches TTS voice via `_voice_map`.
- **Voice-first stop commands** (Phase 25): All three interfaces share `_STOP_COMMANDS` (`"stop interview"`, `"end interview"`, `"end session"`, `"that's all"`, `"done"`, `"stop"`, `"finish"`, `"end"`), `_CONFIRMATION_RESPONSES` (`"yes"`, `"yeah"`, `"yep"`, `"sure"`, `"confirm"`, `"ok"`, `"okay"`), and `_CONTINUE_RESPONSES` (`"continue"`, `"no"`, `"nah"`, `"nope"`, `"keep going"`, `"not yet"`). On a stop command match, the interface plays `CONFIRMATION_PROMPT`, listens for a response, and calls `stop_interview()` on confirmation. Single-word commands require exact match; multi-word commands use substring matching to avoid false positives.
- **Local LiveKit server**: Auto-starts if credentials are not configured.

---

## 6. Prompt Architecture

Five prompts drive the LLM calls:

| Prompt | Used By | Purpose |
|---|---|---|
| `OPENING_PROMPT` | `interviewer_node` (turn 0) | Introduction + first question |
| `INTERVIEWER_SYSTEM_PROMPT` | `interviewer_node` (subsequent) | Question generation with state context |
| `EVALUATOR_SYSTEM_PROMPT` | `listen_and_evaluate_node` | Hidden coverage assessment |
| `REPORT_GENERATION_PROMPT` | `generate_report_node` | Structured report synthesis |
| `AGGREGATED_REPORT_PROMPT` | Aggregator | Cross-interview analysis |

Two additional templates support sliding window context management (Phase 24):

| Prompt | Used By | Purpose |
|---|---|---|
| `HISTORY_CONTEXT_TEMPLATE` | `interviewer_node` (via `_build_history_context`) | Formats conversation context with "Previously Covered Topics" digest and recent turns |
| `SUMMARIZATION_PROMPT` | `_periodic_summarization()` | Condenses oldest conversation chunk into a 2-3 sentence per-topic digest |

One template supports voice-first interview termination (Phase 25):

| Prompt | Used By | Purpose |
|---|---|---|
| `CONFIRMATION_PROMPT` | `AIVoiceInterface._handle_voice_stop_confirmation()`, `LiveKitVoiceInterface._handle_voice_stop_confirmation()` | Plays "Are you sure you want to end the interview? Say 'yes' to confirm or 'continue' to keep going." |

### Prompt injection points in `INTERVIEWER_SYSTEM_PROMPT`:
- **Urgency instructions** (appended dynamically based on time elapsed)
- **Incomplete response note** (repeat question if last response was cut off)
- **Probe directive** (specific guidance when evaluator flags shallow answer)
- **Topics to explore** (uncovered/partially covered topics with status)
- **Topic details** (from template: description + suggested sub-questions)

### Evaluator completeness criteria:
- Flags truncated when: ends mid-sentence without terminal punctuation AND grammatically incomplete, ends with ellipsis, or duration < 1s
- Lenient: short but complete answers (3+ words, clear subject, addresses topic) are NOT flagged
- Special case: "(no response)" → `probing_needed=false` (interviewer already repeats the question)
- "When in doubt, don't probe" directive

---

## 7. Implementation Details

### 7.1 LLM Configuration

| Node | Default Temperature | Env Var Override |
|---|---|---|
| Interviewer | 0.7 | `INTERVIEWER_TEMPERATURE` |
| Evaluator | 0.1 | `EVALUATOR_TEMPERATURE` |
| Report | 0.3 | `REPORT_TEMPERATURE` |

LLM calls use `_retry_invoke()` (sync) or `_retry_invoke_async()` (async) with configurable retries (default: 3) and exponential backoff (default: 1.5x). Both helpers retry on `TimeoutError`, `ConnectionError`, `OSError`, and rate-limit errors (429 responses). Non-retryable exceptions (output parsing errors, auth failures) break immediately. Async nodes (`interviewer_node`, `listen_and_evaluate_node`, `_periodic_summarization`) use `_retry_invoke_async()` with `await asyncio.sleep()` to keep the event loop responsive. Sync nodes (`generate_report_node`) use `_retry_invoke()` with blocking `time.sleep()`.

### 7.2 CLI Flags

| Flag | Description |
|---|---|
| `--topics` | Comma-separated research topics |
| `--time` | Time budget in minutes |
| `--voice` | Voice mode: `mock` or `real` |
| `--interruptions` | Allow user interruptions during AI speech |
| `--endpointing` | Min endpointing delay (seconds) |
| `--max-endpointing` | Max endpointing delay (seconds) |
| `--report` | Output path for the .md report |
| `--auto-report` | Always generate report, even with no conversation data |
| `--log-level` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `--log-file` | Path to write JSON log file |
| `--resume` | Resume interrupted interview by thread_id |
| `--topic-priority` | Comma-separated topic priority order |
| `--max-turns` | Hard limit on total turns |
| `--max-probes` | Max consecutive probing turns |
| `--visualize` | Print Mermaid diagram and exit |
| `--aggregate` | Directory to aggregate interview reports |
| `--aggregate-output` | Output path for aggregated report |
| `--template` | YAML interview template file |

### 7.3 Graph Persistence

LangGraph `MemorySaver` checkpointer enables resume via `--resume <thread_id>`. Checkpoints are keyed by `thread_id` and retain final state after interview completion. For disk-backed persistence, `SqliteSaver` is available via the `langgraph-checkpoint-sqlite` package.

### 7.4 Structured Logging

`src.__init__.py` provides `setup_logging()` with:
- **Console handler**: Human-readable format
- **File handler** (optional): JSON-formatted logs to file
- Configurable via `--log-level` and `--log-file` CLI flags

### 7.5 Template System

YAML-based `InterviewTemplate` with per-topic configuration:

```yaml
name: "SaaS Pricing Research"
time_allocated_mins: 15
topics:
  - name: "Current pricing model"
    description: "How the respondent structures their software spending"
    sub_questions:
      - "What pricing model do you currently use?"
      - "How satisfied are you with the value proposition?"
    min_turns: 2
    priority: 1
```

Loaded via `--template <path>`. Backward compatible: flat topic lists are wrapped as default templates.

---
