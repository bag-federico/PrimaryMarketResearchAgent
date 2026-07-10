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
│        │                  always back                               │
│        └────────────────────────┘                                   │
│                                                                     │
│   route_graph() returns one of:                                     │
│     "listen_and_evaluate" → listen_and_evaluate node                │
│     "force_topic_switch"  → force_topic_switch node                 │
│     "generate_report"     → mapped by edge table to generate_closing│
│                                                                     │
│   NOTE: route_graph() never returns "generate_closing" directly.    │
│   The conditional_edges map {"generate_report": "generate_closing"} │
│   so all termination paths pass through the closing node first.     │
│                                                                     │
│   force_topic_switch → always → "interviewer"                       │
│   generate_closing   → always → "generate_report" → END             │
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
| `completeness_score` | `float` | Response completeness (0–100). Drives graded probing intensity (Phase 31). |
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
| `previous_topic` | `str \| None` | The topic covered in the immediately preceding turn (Phase 29) |
| `topic_transition_text` | `str \| None` | A natural-language transition cue shown to the respondent on topic switches (Phase 36) |
| `_async_input` | `str \| None` | Pre-injected respondent answer for async channels (WhatsApp). When set, `listen_and_evaluate_node` skips all voice I/O and uses this string directly. `None` = voice channel. Cleared after use. |
| `voice_signal` | `str` | Natural-language paralinguistic signal generated by `build_voice_signal_text()` from `VoiceMetadata`. Set by `TurnEngine` (WhatsApp) or `_run_interview` (LiveKit) after acoustic/text analysis. Read and cleared by `interviewer_node` — appended as `RESPONDENT ENGAGEMENT SIGNAL: …` in the system prompt. Empty string = no notable signal (ordinary answers produce no injection). |

### Reducers

| Field | Reducer | Behavior |
|---|---|---|
| `conversation_history` | `add_messages` | LangGraph built-in — appends messages, handles updates/deletes |
| `topic_coverage` | `_merge_topic_coverage` | Custom — upgrades status, never downgrades |
| `time_elapsed_mins` | `lambda a, b: b if b is not None else a` | Node value replaces |
| `turn_count` | `lambda a, b: b if b is not None else a` | Node value replaces |
| `llm_error_count` | `lambda a, b: b if b is not None else a` | Node value replaces |
| `structured_output_failures` | `lambda a, b: (a or []) + (b or [])` | List append |
| `topic_turn_counts` | `lambda a, b: {**a, **(b or {})}` | Dict merge |
| `topic_confidence` | `lambda a, b: {**a, **(b or {})}` | Dict merge |
| `completeness_score` | _(none — plain overwrite)_ | Node value replaces |
| `previous_topic` | _(none — plain overwrite)_ | Node value replaces |
| `topic_transition_text` | _(none — plain overwrite)_ | Node value replaces |

---

## 3. Node Descriptions

### 3.1 `interviewer_node` (LLM-driven question generation)

**Responsibility**: Generate the interviewer's next utterance with strategic topic selection, urgency awareness, and structured probing.

**Flow**:
1. Checks if `next_step == "end"` — if so, returns state unchanged (router terminates).
2. Builds an LLM instance (`ChatOpenAI` pointing to LM Studio) with **node-specific temperature** (interviewer: 0.7).
3. Determines if this is the opening turn (`turn_count == 0`) and uses `OPENING_PROMPT`, otherwise `INTERVIEWER_SYSTEM_PROMPT`.
4. Injects current state context:
   - Topic coverage status (formatted as list)
   - Time remaining and urgency level (`normal` / `caution` / `urgent` / `wrap-up`)
   - Incomplete-response flag (repeats question if last response was cut off)
   - Probing directive (if evaluator flagged a shallow answer)
   - Topics to explore and template-based topic details (sub-questions, descriptions)
5. Builds structured conversation context via `_build_history_context()`: keeps full history in state (for reports), but only injects the last N turns (default: 6, configurable via `CONTEXT_WINDOW_TURNS` env var) into the prompt. Older context is summarized into a "Previously Covered Topics" digest stored in `conversation_summary`.
6. Checks `_topic_override` dict for a researcher-issued override; applies and clears it if present (Phase 37).
7. Calls LLM with structured output (`InterviewerOutput` Pydantic model).
8. Falls back to JSON parsing if structured output fails, then to a generic follow-up if both fail.
9. Updates state: appends AI message to history, sets `next_step`, updates `current_topic` via strategic selection.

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
7. **Apply coverage**: Upgrades topic status (never downgrades). Skips coverage updates if response was incomplete. `response_complete` is overridden by `completeness_score`: if `completeness_score < 30` the response is treated as incomplete regardless of LLM flag; if `completeness_score >= 30` it is treated as complete (Phase 31). Fallback chain when LLM returns no updates: semantic matching (`_semantic_match_coverage` with `sentence-transformers/all-MiniLM-L6-v2`, configurable threshold via `SEMANTIC_MATCH_THRESHOLD`) → keyword matching (graceful degradation if `sentence-transformers` not installed).
8. **Update time/turns**: Computes actual elapsed time from `time.monotonic()` start timestamp (not fixed increments). Increments turn count and per-topic turn counts.
9. **Determine next topic**: Uses evaluator's recommendation or `_strategic_topic_selection()`.
10. **Track probing**: Increments `consecutive_probes` when probing is needed; resets when topic changes.
11. **Graded probing instruction** (Phase 31): `probing_instruction` is set based on `completeness_score` tier, not just a binary probing flag:
    - `< 30`: Direct probe — "Response was very thin. Probe directly: 'Could you elaborate on that?'"
    - `30–60`: Gentle probe — "Response was partial (score N/100). Gentle probe: 'Can you tell me more?'"
    - `60–81`: Optional probe — "Response was adequate (score N/100). Optional probe if time permits."
    - `≥ 81`: No probing instruction set — move on.
12. **Confidence merge** (Phase 21): Averages old and new confidence scores per topic with equal 50/50 weighting: `0.5 * old + 0.5 * new`.
13. **Periodic summarization** (Phase 24): When conversation history exceeds `2 * CONTEXT_WINDOW_TURNS` messages, calls `_periodic_summarization()` to condense the oldest chunk into a topic-level summary stored in `conversation_summary`. Uses report temperature (0.3). Non-critical — interview continues even if summarization fails.
14. **Always routes back** to `interviewer_node`.

**Structured output model** (`EvaluatorOutput`):
```python
topic_coverage_updates: dict[str, Literal[...]]  # Updated statuses
topic_confidence: dict[str, float]                # Per-topic confidence (0-100)
next_recommended_topic: str | None                # Next topic to explore
probing_needed: bool                              # Shallow answer detected
probing_hint: str | None                          # What aspect to probe
completeness_score: float                         # 0-100; < 30 = very thin, 31-60 = partial, 61-80 = adequate, 81-100 = substantive
response_complete: bool                           # Overridden by completeness_score >= 30 (Phase 31)
incompleteness_reason: str | None                 # "too_short", "truncated_mid_sentence", "no_audio_captured", or None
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

The conditional edge after `interviewer_node` decides the next step. The function returns string keys; `build_interview_graph()` maps `"generate_report"` → `generate_closing` node so all termination paths pass through the spoken goodbye before the report is written.

```
route_graph(state):
  1. If _stop_requested (interruption)                           → "generate_report"
  2. If interviewer said route="end" AND turn_count >= MIN_TURNS → "generate_report"
  3. If time_elapsed >= time_allocated                           → "generate_report"
  4. If turn_count >= max_turns                                  → "generate_report"
  5. If consecutive_probes >= MAX_PROBES                         → "force_topic_switch"
  6. If minimum coverage met (3/4 topics) AND turn_count >= MIN  → "generate_report"
  7. If all topics fully_covered (+ per-topic min_turns if template) → "generate_report"
  8. Otherwise                                                   → "listen_and_evaluate"
```

**Edge mapping in `build_interview_graph()`**:
```python
builder.add_conditional_edges(
    "interviewer",
    route_graph,
    {
        "listen_and_evaluate": "listen_and_evaluate",
        "force_topic_switch":  "force_topic_switch",
        "generate_report":     "generate_closing",   # ← route "generate_report" goes to closing first
    },
)
```
This means `route_graph` never needs to return `"generate_closing"` explicitly; returning `"generate_report"` is the single termination signal, and the edge table guarantees the closing node always runs.

**Termination guards**:
- `MIN_TURNS_BEFORE_END` (default: 3): Interviewer cannot end before 3 completed turns. Prevents brief responses from shortcutting the interview. If `route="end"` with fewer turns, the router falls through to the next condition and continues the interview.
- `max_turns` (default: 20 for CLI, 100 for LiveKit web): Hard limit prevents infinite loops.
- `MAX_CONSECUTIVE_PROBES` (default: 5): When hit, forces topic switch instead of ending.
- `_has_minimum_coverage()`: Ends gracefully when 3/4 of topics have been addressed (ceiling division). Prevents ending with most topics untouched.
- `_is_all_covered()`: With templates, checks per-topic `min_turns` AND `fully_covered` status. Without templates, uses global `MIN_TURNS_BEFORE_END`.

**Graceful termination chain**: All termination paths return `"generate_report"` from `route_graph`, which the conditional edge resolves to `generate_closing`. The graph always routes `generate_closing → generate_report → END`.

### LiveKit agent loop (Phase 44)

The LiveKit web channel (`src/api/livekit_agent.py`) uses its own asyncio turn loop instead of the compiled LangGraph graph. After Phase 44, its termination logic intentionally mirrors `route_graph` rules 6 and 7:

```python
# After evaluating each respondent turn:
all_covered = all(s == "fully_covered" for s in topic_coverage.values())
addressed   = sum(1 for s in topic_coverage.values() if s != "unaddressed")
threshold   = math.ceil(len(topic_coverage) * 3 / 4)   # same as _has_minimum_coverage
if (all_covered or addressed >= threshold) and turn_count >= MIN_TURNS_BEFORE_END:
    break  # → closing TTS → report
```

Two additional fixes keep the LiveKit loop consistent with the graph path:
- **Evaluator order**: evaluation runs BEFORE topic selection and question generation (already correct in the graph: `listen_and_evaluate → interviewer`)
- **Snapshot fidelity**: `topic_confidence` and `topic_turn_counts` in the WebSocket broadcast are now live dicts, replacing hardcoded `{t: 50}` / `{}`

### Phase 45 — voice_signal field and paralinguistic flow

A new `voice_signal: str` field was added to `InterviewState`. This carries a natural-language description of the respondent's paralinguistic signals (acoustic emotion, pause timing, hesitation count, text–acoustic divergence) into the LLM context. The signal only fires when at least one metric exceeds its threshold — ordinary neutral responses produce `""` and inject nothing into the prompt.

**Flow for WhatsApp channel:**
```
TurnEngine._handle_inbound_locked()
  ↓ analyse_voice() [voice note] or analyse_text_only() [text]   [asyncio.to_thread]
  ↓ build_voice_signal_text(meta)  → e.g. "Engagement signal: spoke slowly (78 wpm);
  │                                          expressed negative sentiment (text valence=−0.45)"
  ↓ ainvoke({"_async_input": answer, "voice_signal": signal, ...})   [if signal non-empty]
  ↓
listen_and_evaluate_node()
  reads voice_signal from state (for observability only — does not modify history)
  ↓
interviewer_node()
  voice_signal = state.get("voice_signal", "")
  if voice_signal:
      probe_note += "\n\nRESPONDENT ENGAGEMENT SIGNAL: " + voice_signal
  → appended to system prompt before LLM call
  → returns {"voice_signal": ""}   ← cleared after use
```

**Flow for LiveKit voice channel:**
```
livekit_agent._run_interview()
  utterance_audio → transcribe_audio() → transcript
  ↓ analyse_voice(wav_bytes, transcript, pause_ms)   [asyncio.to_thread]
  ↓ build_voice_signal_text(meta)
  ↓ _generate_utterance(..., voice_signal=signal)
      if voice_signal:
          urgency_instruction += "\n\n" + voice_signal
      → injected into get_interviewer_prompt() call
```

**Metadata persistence and display:**
- `update_turn_voice_metadata(turn_id, meta)` writes 17 columns to `interview_turns` after every respondent turn.
- `_get_transcript()` (WhatsApp session detail API) enriches checkpoint messages with `voice_meta` from the DB before returning — the frontend receives it pre-attached per message.
- `TranscriptionFeed` renders a `VoiceSignalBadge` below each respondent bubble when `voice_meta` is present: sentiment emoji + score, acoustic valence, word count, speaking rate, arousal flag, SME divergence warning.
- `POST /api/analysis/backfill-text-meta` retroactively computes VADER + hesitation for pre-Phase-45 turns.

**`_persist_turns` turn_number stability:**
`TurnEngine` is instantiated per webhook call, so `_turn_counters` would always reset to `{}`. Fix: `_persist_turns` queries `MAX(turn_number)` from the DB and uses `MAX+1` / `MAX+2` for the respondent/interviewer slots. This is resilient to process restarts and correct across debounced multi-message turns.

**text–acoustic divergence and SME flagging:**
The `sme_review_flag` column on `interview_turns` is set when `|text_valence − acoustic_valence| / 2 > 0.35` AND a specific directional pattern is detected (positive words with negative/high-arousal tone). Researchers retrieve flagged turns via `GET /api/analysis/sme-review`. The dimensional emotion model is `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (downloaded once from HuggingFace, ~1.2 GB); text sentiment uses VADER (no download).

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
| `speech_threshold` | 0.01 | `VOICE_SPEECH_THRESHOLD` | Fixed absolute speech detection threshold (RMS). Normal speech RMS ~0.05-0.3. Room noise typically < 0.01. |
| `silence_timeout` | 3.0 | `VOICE_SILENCE_TIMEOUT` | Seconds of silence before recording stops. |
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

One set of templates supports topic transitions (Phase 36):

| Prompt | Used By | Purpose |
|---|---|---|
| `TRANSITION_TEMPLATES` | `listen_and_evaluate_node` | Pool of natural-language transition phrases; one is randomly selected when topic changes and stored in `topic_transition_text` |
| `TRANSITION_HINT_TEMPLATE` | `_build_transition_hint()` | Prompt injection that encourages the interviewer to bridge from previous to current topic |

### Prompt injection points in `INTERVIEWER_SYSTEM_PROMPT`:
- **Urgency instructions** (appended dynamically based on time elapsed)
- **Incomplete response note** (repeat question if last response was cut off)
- **Probe directive** (specific guidance when evaluator flags shallow answer)
- **Topics to explore** (uncovered/partially covered topics with status)
- **Topic details** (from template: description + suggested sub-questions)
- **Transition hint** (when `previous_topic` differs from `current_topic` and urgency is not urgent/wrap-up)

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

The LLM backend is configured via:

| Env Var | Default | Purpose |
|---|---|---|
| `LM_STUDIO_URL` | `http://127.0.0.1:1234/v1` | OpenAI-compatible endpoint (LM Studio or Ollama) |
| `LM_STUDIO_MODEL` | `qwen3.6-35b-a3b-mlx` | Model identifier passed to ChatOpenAI |
| `LM_STUDIO_API_KEY` | `not-needed` | API key (LM Studio ignores it; required by the SDK) |

LLM calls use `_retry_invoke()` (sync) or `_retry_invoke_async()` (async) with configurable retries (default: 3) and exponential backoff (default: 1.5x). Both helpers retry on `TimeoutError`, `ConnectionError`, `OSError`, and rate-limit errors (429 responses). Non-retryable exceptions (output parsing errors, auth failures) break immediately. Async nodes (`interviewer_node`, `listen_and_evaluate_node`, `_periodic_summarization`) use `_retry_invoke_async()` with `await asyncio.sleep()` to keep the event loop responsive. Sync nodes (`generate_report_node`) use `_retry_invoke()` with blocking `time.sleep()`.

`_retry_invoke_async()` uses `asyncio.to_thread(llm.invoke, messages)` because `ChatOpenAI.invoke()` is synchronous — running it directly would block the event loop during voice I/O.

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
| `--serve` | Run FastAPI web server instead of CLI interview |
| `--serve-port` | Port for web server (default: 8000) |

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

### 7.6 Topic Override Mechanism (Phase 37)

Researcher-issued topic overrides bypass the strategic topic selection in `interviewer_node`. The mechanism uses a module-level dict in `nodes.py`:

```python
_topic_override: dict[str, str] = {}  # interview_id → topic name
```

**Flow**:
1. Researcher calls `POST /api/interviews/{id}/override-topic {"topic": "pricing"}` from the Control Room.
2. The route handler sets `_topic_override["__current__"] = topic`.
3. On the next call to `interviewer_node`, before falling through to `_strategic_topic_selection()`, the node calls `_topic_override.pop("__current__", None)` — consuming and clearing the override in a single atomic operation.
4. If a non-None value is found, it becomes `recommended_topic` and is logged.

The override is cleared after one turn regardless of whether the interviewer honored it, preventing stale overrides from persisting across multiple turns.

---

## 8. Web Backend & Transport Layer (Phase 35a)

The web backend provides a FastAPI-based HTTP + WebSocket server that serves as the entry point for the React dashboard.

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│                        Frontend                          │
│  ┌─────────────────────┐  ┌──────────────────────────┐  │
│  │ Respondent Focus    │  │ Researcher Control Room  │  │
│  │ Mode (React)        │  │ (React)                  │  │
│  └─────────┬───────────┘  └──────────┬───────────────┘  │
│            │                         │                   │
│            │ HTTP + LiveKit WS       │ HTTP + WS         │
│            └──────────┬──────────────┘                   │
│                       ▼                                  │
│            ┌───────────────────────┐                     │
│            │  FastAPI Server       │                     │
│            │  (src/api/)           │                     │
│            │                       │                     │
│            │  REST: /api/interviews│                     │
│            │  WS:  /ws/researcher  │                     │
│            │  Auth: JWT/API Key    │                     │
│            └──────────┬────────────┘                     │
│                       │                                  │
│                       ▼                                  │
│            ┌───────────────────────┐                     │
│            │  LangGraph App        │                     │
│            │  (existing src/)      │                     │
│            └───────────────────────┘                     │
└──────────────────────────────────────────────────────────┘
```

### Components

| Component | File | Purpose |
|---|---|---|
| App Factory | `src/api/__init__.py` | `create_api_app()` — FastAPI app with CORS, static files, router mounting |
| Server | `src/api/server.py` | ASGI setup, health check, frontend serving, uvicorn entry point |
| REST Routes | `src/api/routes.py` | `/api/health`, `/api/interviews`, `/api/reports`, `/api/aggregate` |
| WebSocket | `src/api/websocket.py` | `/ws/researcher/{id}` and `/ws/respondent/{id}` endpoints, `StateBroadcaster` |
| Researcher WS | `src/api/researcher_ws.py` | Researcher-specific WebSocket message handling |
| Interview WS | `src/api/interview_ws.py` | Interview-scoped WebSocket utilities |
| Auth | `src/api/auth.py` | JWT tokens, API key mode, dev credentials, ASGI middleware |
| LiveKit Agent | `src/api/livekit_agent.py` | WebRTC agent: VAD, STT, TTS, LangGraph pipeline (see Section 9) |
| LiveKit Endpoint | `src/api/livekit_endpoint.py` | JWT token generation for respondent and agent room access |

### REST Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Health check — `{"status": "ok", "interviews_running": N}` |
| GET | `/api/interviews` | List all interviews (running + completed) |
| GET | `/api/interviews/{id}` | Get interview state |
| POST | `/api/interviews` | Start new interview — body: `{"topics": [...], "time_allocated_mins": 10}` |
| POST | `/api/interviews/{id}/stop` | Stop running interview |
| POST | `/api/interviews/livekit` | Start LiveKit-mode interview — launches `LiveKitInterviewAgent` |
| POST | `/api/interviews/livekit/{id}/stop` | Stop LiveKit interview — instant, returns `report_path` |
| GET | `/api/reports` | List generated reports |
| GET | `/api/reports/{id}` | Get report (md + json) |
| POST | `/api/aggregate` | Trigger aggregation — query: `?directory=reports` |

### WebSocket State Broadcasting

The `StateBroadcaster` class in `src/api/websocket.py` exposes two broadcast methods:

**`broadcast_state(interview_id, state)`** — Serializes `InterviewState` to a full snapshot and sends `{"type": "state", "data": {...}}` to all researcher clients. Called after each LangGraph node via `astream()` when a `state_callback` is set.

**`broadcast_agent_status(interview_id, status)`** — Sends a lightweight `{"type": "agent_status", "status": "thinking|speaking|listening"}` message. This is a separate channel from the full state snapshot; the frontend `useResearcherWS` hook updates `agentStatus` only from this message type, not from embedded fields in state messages. Called at each TTS/STT transition in `livekit_agent.py`.

A single global `broadcaster` instance is shared by `livekit_agent.py` and the WebSocket route handlers.

### State Snapshot Format

```json
{
  "topic_coverage": {"pricing": "fully_covered", ...},
  "urgency_level": "normal",
  "time_elapsed_mins": 5.2,
  "time_allocated_mins": 15.0,
  "turn_count": 3,
  "current_topic": "pricing",
  "conversation_summary": "...",
  "completeness_score": 85.0,
  "last_user_response": "...",
  "last_interviewer_utterance": "...",
  "previous_topic": "market entry",
  "topic_transition_text": "Let me move on to a different topic — pricing.",
  "topic_confidence": {"pricing": 82.5, ...},
  "topic_turn_counts": {"pricing": 3, ...},
  "conversation_history": [{"type": "HumanMessage", "content": "..."}, ...],
  "timestamp": 1234567890.0
}
```

The researcher WebSocket sends full snapshots including the last 50 conversation history messages (content truncated at 500 chars each), topic confidence scores, and per-topic turn counts — enabling the Control Room dashboard's live transcription feed and coverage map.

### WebSocket Message Types

| `type` field | Direction | Payload | Purpose |
|---|---|---|---|
| `"initial"` | Server → client | `{"interview_id": "...", "timestamp": ...}` | Sent immediately on researcher WS connect |
| `"connected"` | Server → client | `{"session_id": "...", "timestamp": ...}` | Sent immediately on respondent WS connect |
| `"state"` | Server → researcher | Full snapshot (see above) | After each LangGraph node execution |
| `"agent_status"` | Server → researcher/respondent | `{"status": "thinking\|speaking\|listening"}` | At each TTS/STT phase transition |
| `"ping"` | Server → client | `{}` | Keepalive every 20 seconds |

**Ping implementation note**: The researcher WS sends pings via a separate `asyncio.create_task(_ping())` rather than wrapping `ws.receive()` in `asyncio.wait_for()`. This avoids a Python 3.12+ bug where `asyncio.timeout()` internals inject `CancelledError` into `ws.receive()`, corrupting Starlette's WebSocket state machine.

### Authentication

Two modes:
- **Production**: API key via `RESEARCHER_API_KEY` env var
- **Development**: JWT tokens via username/password (default: researcher/researcher)

Both modes accept `Authorization: Bearer <token>` headers and `?api_key=...` query parameters. Public endpoints (`/health`, `/docs`, `/openapi.json`, `/redoc`) skip auth.

### CLI

```bash
# Start the API server
python -m src.main --serve
python -m src.main --serve --serve-port 9000

# Existing CLI behavior preserved
python -m src.main --topics A,B,C --time 15
```

### Interview Lifecycle via API

```
POST /api/interviews/livekit {"topics": [...], "time_mins": 60}
  → Launches LiveKitInterviewAgent as asyncio.Task
  → Returns {"interview_id": "abc123", "status": "running"}

WebSocket /ws/researcher/abc123
  → Receives {"type": "state", "data": {...}} after each graph step
  → Receives {"type": "agent_status", "status": "..."} at phase transitions

POST /api/interviews/livekit/abc123/stop
  → Calls stop_gracefully() → sentinel in utterance queue → instant return
  → Returns {"status": "stopped", "report_path": "interview_report_....md"}

POST /api/interviews/abc123/override-topic {"topic": "pricing"}
  → Sets _topic_override["__current__"] in nodes.py
  → Consumed on next interviewer_node call

GET /api/reports/abc123
  → Returns generated .md and .json reports
```

### Respondent Session (Phase 36)

The respondent interface is a React single-page application served by Vite (`frontend/`). It connects to the backend via WebSocket and LiveKit for real-time voice interaction.

```
Respondent Browser (React SPA)
  ├── HTTP: GET /interview/:id  → RespondentView page
  ├── WebSocket: /ws/respondent/{id} → receives agent_status messages
  ├── LiveKit: room "respondent-{id}" → audio capture/playback
  └── Components:
      ├── SpeechOrb — 4-state animated orb driven by agent_status messages
      ├── TopicTransition — fade overlay on topic switch (from topic_transition_text)
      ├── CoverageDigest — slide-in side panel with topic status tiles; auto-collapses after 10s
      └── ConnectionStatus — top-bar connection quality indicator
```

**Respondent WebSocket flow:**
1. Page loads → `RespondentView` mounts → `useInterviewState` hook opens WebSocket to `/ws/respondent/{id}`
2. Server sends initial `{"type": "connected"}` message
3. `livekit_agent.py` pushes `{"type": "agent_status"}` at each TTS/STT phase transition
4. `SpeechOrb` state is driven entirely by `agent_status` messages — never by LiveKit track presence (the agent's track is always published, even in silence)
5. `TopicTransition` shows a full-screen overlay when `topic_transition_text` changes and `current_topic` differs from `previous_topic`
6. Interview ends → show thank you screen

### Researcher Control Room (Phase 37)

The Control Room is a React page (`/researcher/:interviewId`) that gives researchers a real-time view of ongoing interviews. It connects via `/ws/researcher/{id}` and receives full state snapshots after each graph step.

```
Researcher Browser (React SPA)
  ├── HTTP: GET /researcher/:interviewId → ControlRoom page
  ├── WebSocket: /ws/researcher/{id} → receives state + agent_status messages
  ├── Components:
  │   ├── TopicCoverageMap — grid of topic tiles with status/confidence
  │   ├── UrgencyHUD — ring + bar timer; color and pulse escalate through 4 urgency levels
  │   ├── CompletenessScore — animated SVG gauge (0-100); green ≥60, amber 30-59, red <30
  │   ├── TranscriptionFeed — rolling conversation transcript (last 50 messages)
  │   ├── CoverageDigest — slide-in panel with topic tiles and conversation summary
  │   ├── InterviewControls — stop/override topic buttons
  │   └── InterviewList — multi-interview sidebar with auto-refresh
  └── Hook: useResearcherWS — WebSocket with auto-reconnect; handles both "state" and "agent_status" message types
```

**Control Room state flow:**
1. Page loads → `useResearcherWS` opens WebSocket to `/ws/researcher/{id}`
2. Server sends `{"type": "initial"}` then full `{"type": "state"}` snapshots after each graph step
3. `SpeechOrb` / respondent-facing `agentStatus` is updated only from `{"type": "agent_status"}` messages — not from the `agent_status` field embedded in state snapshots
4. `UrgencyHUD` updates ring and bar from `time_elapsed_mins / time_allocated_mins`; ring color and pulse speed escalate: normal (blue, static) → caution (amber, 1.5s pulse) → urgent (orange, 1s pulse) → wrap-up (red, 0.6s pulse)
5. `CompletenessScore` animates to the new value over 500ms on each state update
6. `CoverageDigest` auto-shows for 10 seconds when `conversation_summary` changes
7. Researcher can call `POST /api/interviews/{id}/override-topic` to force topic focus

---

## 9. LiveKit Audio Pipeline (Phase 36-livekit)

The `src/api/livekit_agent.py` module implements the backend participant that joins a LiveKit room and drives the interview conversation loop outside of the LangGraph graph's voice interface abstraction. This is the primary audio path for web-mode interviews.

### Architecture

```
Respondent Browser
  └── publishes mic audio → LiveKit room
                                  ↓
                     InterviewAudioSubscriber
                     (Silero VAD, 1.5s silence)
                                  ↓
                       transcribe_audio()
                       (Whisper via subprocess)
                                  ↓
                     LangGraph interviewer_node
                     (generates next utterance)
                                  ↓
                        synthesize_tts()
                        (KokoroTTS via tts_venv)
                                  ↓
                     InterviewAudioPublisher
                     (publishes TTS track to room)
                                  ↓
                  Respondent Browser plays TTS audio

Parallel path → StateBroadcaster.broadcast_state()
             → StateBroadcaster.broadcast_agent_status()
             → /ws/researcher/{id} → Control Room
```

### Key Classes

**`LiveKitInterviewAgent`**: Top-level agent task. Owns the LiveKit room connection, the `InterviewAudioSubscriber`, and the main interview loop. Calls `_run_interview_turn()` for each respondent utterance. Exposes `stop_gracefully()` for instant termination — injects a `b""` sentinel into the utterance queue so the blocked `async for` in the subscriber loop wakes immediately; then writes the report and cancels the task.

**`InterviewAudioSubscriber`**: Subscribes to the respondent's audio track. Runs two concurrent tasks:
- `_push_frames()`: Reads `AudioFrame` events from the LiveKit track and feeds them to the Silero VAD stream.
- `_consume_vad()`: Reads `VADEventType.END_OF_SPEECH` events from the stream; accumulates frames into a complete utterance and puts it in `_utterance_queue`.

Exposes `suppress()` / `resume()` for echo suppression: VAD events are discarded during TTS playback, and any echo utterances that slipped through the queue are drained on `resume()`.

**`InterviewAudioPublisher`**: Creates a `rtc.AudioSource` and publishes a local audio track to the room. `capture_pcm16()` streams WAV audio to the room at real-time pace (10ms frames via `AudioSource.capture_frame()`), which inherently paces at the correct playback speed.

### TTS Pipeline (`synthesize_tts`)

Calls `TTS_VENV_PYTHON TTS_HELPER --text "..."` as a subprocess. The helper returns raw float32 PCM at 24kHz. This is converted via `_pcm_f32_to_wav()` to a RIFF WAV (with sample rate in header) so `capture_pcm16()` can read the sample rate correctly. Duration is calculated via `_wav_duration_secs()` which reads the WAV header — not from byte count (which would assume wrong sample rate).

Falls back to macOS `say` if `TTS_VENV_PYTHON` or `TTS_HELPER` env vars are not set.

### STT Pipeline (`transcribe_audio`)

Receives raw `bytes` (int16 PCM) from the subscriber. Writes to a temp WAV file using `soundfile` with `int16` dtype. Calls `WHISPER_BIN --model WHISPER_MODEL --output-txt` as a subprocess and reads the `.txt` output. Strips timestamp prefixes via regex: `r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*"`.

### Echo Suppression

Without suppression, the respondent's speakers pick up the agent's TTS audio, VAD fires on the echo, and the echo is queued as the next "respondent answer" — one turn behind, compounding each turn. `suppress()` is called before `capture_pcm16()` starts; `resume()` is called after `asyncio.sleep(0.5)` tail buffer. `resume()` also drains any utterances in the queue that arrived during playback.

### Agent Status Broadcasts

At each phase transition, `livekit_agent.py` calls `await broadcaster.broadcast_agent_status(interview_id, status)`:
- `"thinking"` — after `END_OF_SPEECH`, before STT + LLM complete
- `"speaking"` — before `capture_pcm16()` starts streaming TTS
- `"listening"` — after `resume()` restores VAD

The respondent's `SpeechOrb` and researcher's agent status indicator both update from these messages.

### Environment Variables (LiveKit)

| Env Var | Purpose |
|---|---|
| `LIVEKIT_URL` | LiveKit server URL — must use `127.0.0.1` not `localhost` (macOS resolves `localhost` → `::1` which fails ICE) |
| `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | JWT signing credentials |
| `VAD_SILENCE_DURATION` | Silero VAD silence threshold in seconds (default: 1.5) |
| `VAD_MIN_SPEECH` | Minimum speech duration to register as utterance (default: 0.2) |
| `WHISPER_BIN` | Path to `whisper-cli` binary |
| `WHISPER_MODEL` | Path to Whisper `.bin` model file |
| `TTS_VENV_PYTHON` | Python interpreter in `tts_venv` (has KokoroTTS installed) |
| `TTS_HELPER` | Path to `tts_helper.py` |

---

## 10. WhatsApp Async Channel (Phases 40a–40f)

The WhatsApp channel reuses the same LangGraph interview graph as the voice channel, with three architectural adaptations: durable checkpoint persistence, per-turn graph interruption, and a new `_async_input` bypass for voice I/O.

### 10.1 Core design principle

> One inbound WhatsApp message = one interviewer turn.

The graph pauses after every `interviewer_node` execution using `interrupt_after=["interviewer"]`. Each `ainvoke` call either starts the graph fresh (opening question) or resumes it from the last checkpoint (evaluate prior answer → generate next question → pause again).

```
First call (is_fresh = True):
  interviewer_node → [PAUSE] → checkpoint saved
  → opening question returned

Subsequent calls (is_fresh = False):
  resume with _async_input = respondent_answer
  listen_and_evaluate_node (skips all voice I/O) → evaluates answer
  interviewer_node → [PAUSE] → checkpoint saved
  → next question returned
```

### 10.2 `_async_input` field

`InterviewState` carries a `_async_input: str | None` field. When set, `listen_and_evaluate_node` uses it directly instead of calling `voice.speak_async()` and `voice.listen_and_transcribe_async()`. The field is cleared to `None` at the end of the node so it does not persist into the checkpoint.

```python
async_input = state.get("_async_input")
if async_input is not None:
    user_response = async_input          # WhatsApp path: skip all voice I/O
else:
    await voice.speak_async(utterance)   # Voice path
    user_response = await voice.listen_and_transcribe_async()
```

For async channel turns, `HumanMessage(content=respondent_input)` is appended to `conversation_history` at `ainvoke` call time via the `add_messages` reducer. The node therefore skips the append to avoid double-adding the same message.

### 10.3 Checkpoint persistence (`AsyncSqliteSaver`)

The voice channel uses `MemorySaver` (in-process, lost on restart). The WhatsApp channel uses `AsyncSqliteSaver` backed by a WAL-mode SQLite file — so interviews survive server restarts and concurrent reads (researcher dashboard) never block the write path (turn engine).

**Critical implementation note:** `AsyncSqliteSaver.get()` raises `InvalidStateError` when called from an async context. Always use `await checkpointer.aget(config)` to read the checkpoint. Using the synchronous form silently fails (caught by a bare `except Exception: pass`), making `is_fresh` permanently `True` and restarting the interview from zero on every turn.

```python
# WRONG — raises InvalidStateError in async context, caught silently
previous = checkpointer.get(config)

# CORRECT
previous = await checkpointer.aget(config)
```

The singleton is managed in `src/persistence/checkpointer.py`:

```python
async def get_async_checkpointer() -> AsyncSqliteSaver:
    """Lazily initialise the process-wide checkpointer (WAL mode)."""
    ...

async def close_async_checkpointer() -> None:
    """Close on shutdown or in tests (enables clean restart simulation)."""
    ...
```

### 10.4 `TurnEngine`

`src/channels/whatsapp/turn_engine.py` owns the per-session graph lifecycle.

```
TurnEngine
  ├── _session_topics[interview_id]   → topics set at kickoff, used for initial state
  ├── _graph_apps[interview_id]       → compiled LangGraph app (lazy, per session)
  ├── _initial_states[interview_id]   → initial InterviewState dict (built once)
  ├── _phone_locks[phone]             → asyncio.Lock (serializes concurrent turns)
  └── _advance_graph(interview_id, respondent_input, ...)
        ├── lazy build: _build_graph_session() if not cached
        ├── await checkpointer.aget(config) → is_fresh?
        ├── if fresh:   ainvoke(initial_state)   → opening question
        └── if resume:  ainvoke({_async_input: answer, conversation_history: [HumanMessage],
                                  voice_signal: signal})   ← non-empty only when signal detected
```

**`_persist_turns` turn_number allocation**: `TurnEngine` is recreated on every webhook call (the webhook opens fresh DB connections per request). An in-memory `_turn_counters` dict would therefore always start at `{}` — causing every inbound turn after the first to try `turn_number=1`, hit the `UNIQUE(interview_id, turn_number, role)` constraint, and be silently skipped by `INSERT OR IGNORE`. The fix: `_persist_turns` queries `MAX(turn_number)` from `interview_turns` at call time and uses `MAX+1` for the respondent slot and `MAX+2` for the interviewer slot. This is correct after process restarts and requires no in-memory state.

**Per-phone locking:** all turns for the same phone number are serialized via an `asyncio.Lock`. If three messages arrive simultaneously (e.g., rapid multi-tap), they queue and execute one at a time in arrival order. No state corruption, no duplicate turns.

**Topic persistence across restarts:** On first graph build, `_session_topics[interview_id]` provides the topics. On engine restart (new process), `_session_topics` is empty — but the checkpoint already contains `target_topics` in its state, so the resumed graph uses the correct topics automatically.

### 10.5 Session lifecycle

```
create()         → status: "invited"
                    one active row per phone enforced by SQLite partial unique index

handle_start()   → status: "active"
                    first interviewer turn runs immediately

handle_inbound() → turn_count += 1
                    last_inbound_at updated (renews 24h window)

turn_budget hit  → send closing → status: "completed"

keyword opt-out  → status: "opted_out"  (terminal)

window closed    → status: "awaiting_respondent"
                    sender raises WindowClosedError → caller queues nudge template

expiry           → status: "expired"  (terminal, via sweeper)
```

Allowed transitions are enforced by `WASessionRepository.transition()`. Illegal moves raise `ValueError`.

### 10.6 Message shaping

WhatsApp requires different formatting than voice:

| Voice | WhatsApp |
|---|---|
| Long, natural speech | ≤ 2 sentences |
| Multiple questions per turn | Maximum 1 question mark |
| Markdown in prompts is fine | All markdown stripped |
| Structural markers ("Firstly…") | Removed |

`WhatsAppShaper.shape(utterance)` applies these rules as a post-processor after the LLM generates the question. The same interviewer LLM and prompt are used; shaping is a presentation-layer concern only.

### 10.7 Webhook security

`POST /api/webhooks/twilio/whatsapp` validates every inbound request:

1. **Signature** — `X-Twilio-Signature` validated against `PUBLIC_BASE_URL + path + sorted(form_params)` using `RequestValidator(auth_token)`. Returns 403 on failure.
2. **Idempotency** — `MessageSid` claimed in `wa_inbound_dedup` table. Duplicate delivery (same SID) → 200, no processing.
3. **Abuse guard** — phones with no active session (`invited`, `active`, or `awaiting_respondent`) are silently dropped with 200.
4. **Fast ack** — all three checks run inline (< 1ms each). Actual processing dispatches to `asyncio.create_task()` (background). Twilio requires a 2xx within 15 seconds.

### 10.8 Opt-out and Twilio TCPA reserved words

STOP, STOPALL, UNSUBSCRIBE, CANCEL, END, QUIT are intercepted by Twilio/carriers at the TCPA compliance layer before the webhook fires. The turn engine's `_OPT_OUT_KEYWORDS` also contains `"stop"` — this is redundant in production (Twilio unsubscribes the number first) but harmless, as we still want the session marked `opted_out`.

**Sandbox testing:** typing STOP unsubscribes the tester from the sandbox sender. Use `baja` or `salir` to test our opt-out logic without triggering the Twilio carrier-level unsubscribe.

### 10.9 Environment variables (WhatsApp)

| Variable | Default | Purpose |
|---|---|---|
| `WHATSAPP_CHANNEL_ENABLED` | `false` | Enables the channel and webhook router |
| `WHATSAPP_MODE` | `echo` | `echo` = reflect inbound (sandbox test); `interview` = live |
| `WHATSAPP_INVITE_TEXT` | (see config.py) | Freeform invite body; `{topics}` substituted. Empty = use template SID |
| `TWILIO_ACCOUNT_SID` | required | Twilio account identifier |
| `TWILIO_AUTH_TOKEN` | required | Signing secret (never logged) |
| `TWILIO_WHATSAPP_FROM` | required | Sender e.g. `whatsapp:+14155238886` |
| `TWILIO_INVITE_CONTENT_SID` | required | Template SID for invite (used if `WHATSAPP_INVITE_TEXT` is empty) |
| `TWILIO_NUDGE_CONTENT_SID` | required | Template SID for idle nudge |
| `PUBLIC_BASE_URL` | required | Public HTTPS URL for Twilio webhook (ngrok/cloudflared) |
| `CHECKPOINT_DB_PATH` | `./data/checkpoints.sqlite` | SQLite file for checkpoints and sessions |
| `WHATSAPP_QUIET_HOURS` | `22-08` | Block template sends (`HH-HH`) |
| `WHATSAPP_ACCEPT_VOICE_NOTES` | `true` | Transcribe inbound voice notes via Whisper |
| `WHATSAPP_DEBOUNCE_SECONDS` | `8` | Window to concatenate rapid multi-message answers |
| `TWILIO_SIGNATURE_VALIDATION` | `on` | Set to `off` for local dev without signature (never in production) |
