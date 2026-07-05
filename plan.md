# Primary Market Research Voice Agent — Implementation Plan

## Overview

Build a LangGraph-based market research interviewer agent with local voice I/O using the `aivoice_engine` package. The agent conducts live spoken interviews, dynamically adapting questions, probing shallow answers, tracking topic coverage, and managing time.

---

## Phase 1: State Schema & Pydantic Models

**Goal:** Define `InterviewState` and structured output models for the coverage evaluator.

**Files:** `src/schema.py`

**Status: COMPLETED** — All types import, instantiate, and serialize correctly.

---

## Phase 2: AIVOICE Package Wrapper (Mock + Real)

**Goal:** Create a unified `VoiceInterface` abstraction with mock and real implementations.

**Files:** `src/voice_interface.py`

**Status: COMPLETED** — MockVoiceInterface works. AIVoiceInterface properly wraps KokoroMLXTTS.stream() for TTS and whisper-cli for STT per AIVOICE_PACKAGE.md. Falls back to mock when package unavailable.

---

## Phase 3: LangGraph Nodes & Routing Logic

**Goal:** Implement all graph nodes and the conditional router.

**Files:** `src/nodes.py`, `src/prompts.py`

**Status: COMPLETED** — Graph compiles, all nodes and router are callable.

**Key fixes applied:**
- **LM Studio integration:** Switched from `ChatOllama` to `ChatOpenAI` pointing at `http://127.0.0.1:1234/v1` (your OpenAI-compatible endpoint, no API key)
- **Jinja template workaround:** The qwen3.6-35b-a3b-mlx model's Jinja chat template breaks when individual LangChain message objects (especially `AIMessage`) are passed. Fixed by flattening conversation history into a single `HumanMessage` via `_history_to_text()`.
- **Quit guard:** Added early return in `interviewer_node` when `next_step == "end"` so the graph terminates immediately without generating a follow-up utterance after user types "quit".

---

## Phase 4: Graph Construction & Main Entry Point

**Goal:** Wire everything together, create the compiled graph, and build the CLI entry point.

**Files:** `src/graph.py`, `src/main.py`

**Status: COMPLETED** — CLI parsing, graph compilation, and state creation all validated.

---

## Phase 5: Integration with Real AIVOICE Package

**Goal:** Swap mock voice for real `aivoice_engine` pipeline.

**Files:** `src/voice_interface.py` (AIVoiceInterface already implemented)

**Status: COMPLETED** — Package installed, assets copied, paths resolved, full integration validated.

**What was done:**
1. Fixed `pyproject.toml` in `/Users/federicobaguear/AIVoice/` to add `[tool.setuptools.packages.find]`
2. Installed via `pip install /Users/federicobaguear/AIVoice`
3. Installed `livekit-plugins-silero` (missing dependency)
4. Copied `models/`, `tts_venv/`, `tts_helper.py` to project root
5. Created `.env` with absolute paths for `WHISPER_BIN`, `WHISPER_MODEL`, `TTS_VENV_PYTHON`, `TTS_HELPER`
6. Updated `AIVOICE_PACKAGE.md` with correct paths and installation steps
7. Updated `AIVoiceInterface` to use `aivoice_engine.config` for path resolution

---

## Phase 6: Adopt LiveKit Agent for Streaming Voice I/O

**Goal:** Replace the synchronous, blocking `AIVoiceInterface` pipeline with the LiveKit `Agent` from `aivoice_engine`. The current implementation cuts responses too fast and ignores the streaming/interruption capabilities already built into the `aivoice_engine` package.

**Files:** `src/voice_interface.py`, `src/nodes.py` (async), `src/graph.py` (async)

**Status: COMPLETED**

---

## Phase 6a: Voice Interface — Async Methods & Subprocess Fallback

**Goal:** Wire async voice methods into the interview loop and add robust STT fallback.

**Files:** `src/voice_interface.py`

**Status: COMPLETED**

**What was done:**
1. Added `speak_async()` and `listen_and_transcribe_async()` to `AIVoiceInterface` — delegate to `_speak_async()` and `_transcribe_async()`
2. Added `speak_async()` and `listen_and_transcribe_async()` to `MockVoiceInterface` — non-blocking stubs
3. Sync `speak()` and `listen_and_transcribe()` now delegate to async versions via `asyncio.run()`
4. Added `_transcribe_subprocess()` — whisper-cli subprocess fallback when `aivoice_engine` STT is unavailable
5. `_transcribe_async()` — checks `_use_subprocess_stt` flag, falls back to whisper-cli on ImportError
6. Lowered VAD `_VAD_NOISE_MARGIN` from 5.0 → 2.0 (speech threshold = 2× noise floor instead of 5×)
7. Added debug logging: noise floor, speech threshold, recording stats (max_rms, duration)
8. Fixed duplicate `KokoroMLXTTS` import in `__init__`
9. Made `factory` import lazy in `aivoice_engine/__init__.py` — won't fail if `livekit` is missing
10. `aivoice_engine` import now succeeds even without `livekit`/`soundfile` in system Python

---

## Phase 6b: Async LangGraph Nodes & Interview Loop

**Goal:** Convert `nodes.py` and `graph.py` to async so voice I/O (streaming TTS, VAD-based STT) runs without blocking the event loop.

**Files:** `src/nodes.py`, `src/graph.py`, `src/voice_interface.py`, `src/main.py`

**Status: COMPLETED**

**What was done:**
1. `AIVoiceInterface` — added `speak_async()` and `listen_and_transcribe_async()` methods that delegate to `_speak_async()` and `_transcribe_async()`
2. `AIVoiceInterface` — sync `speak()` and `listen_and_transcribe()` now delegate to async versions via `asyncio.run()`
3. `MockVoiceInterface` — added `speak_async()` and `listen_and_transcribe_async()` for async node compatibility
4. `interviewer_node` — converted to `async def` (LLM call remains sync via `llm.invoke()`, but the node itself is async-compatible)
5. `listen_and_evaluate_node` — converted to `async def`, uses `await voice.speak_async()` and `await voice.listen_and_transcribe_async()`
6. `graph.py` — added `run_interview_async()` using `app.ainvoke(state)` on the compiled graph (LangGraph 0.2+ compiled graphs support `ainvoke` with async nodes)
7. `graph.py` — kept `run_interview()` as `asyncio.run(run_interview_async())` wrapper for backward compat
8. `main.py` — switched to `asyncio.run(main())` calling `await run_interview_async()`
9. Added CLI flags: `--interruptions` (sets `VOICE_ALLOW_INTERRUPTIONS=1`), `--endpointing` (sets `VOICE_MIN_ENDPOINTING_DELAY`), `--max-endpointing` (sets `VOICE_MAX_ENDPOINTING_DELAY`)
10. Router `route_graph` and helper functions remain synchronous (pure state inspection, no I/O)

**Why async nodes matter:**
- Voice I/O operations (TTS playback, VAD recording, STT transcription) can now yield control back to the event loop
- Future integration with LiveKit Agent's `AgentSession` can run alongside LangGraph without blocking
- The async voice interface layer (Phase 6a) is now properly wired into the graph execution path

---

**What was done (Phase 6a — original voice interface layer):**

**Goal:** Convert `nodes.py` and `graph.py` to async so voice I/O (streaming TTS, VAD-based STT) runs without blocking the event loop.

**Files:** `src/nodes.py`, `src/graph.py`, `src/voice_interface.py`, `src/main.py`

**Status: COMPLETED**

**What was done:**
1. `AIVoiceInterface` — added `speak_async()` and `listen_and_transcribe_async()` methods that delegate to `_speak_async()` and `_transcribe_async()`
2. `AIVoiceInterface` — sync `speak()` and `listen_and_transcribe()` now delegate to async versions via `asyncio.run()`
3. `MockVoiceInterface` — added `speak_async()` and `listen_and_transcribe_async()` for async node compatibility
4. `interviewer_node` — converted to `async def` (LLM call remains sync via `llm.invoke()`, but the node itself is async-compatible)
5. `listen_and_evaluate_node` — converted to `async def`, uses `await voice.speak_async()` and `await voice.listen_and_transcribe_async()`
6. `graph.py` — added `run_interview_async()` using `app.ainvoke(state)` on the compiled graph (LangGraph 0.2+ compiled graphs support `ainvoke` with async nodes)
7. `graph.py` — kept `run_interview()` as `asyncio.run(run_interview_async())` wrapper for backward compat
8. `main.py` — switched to `asyncio.run(main())` calling `await run_interview_async()`
9. Added CLI flags: `--interruptions` (sets `VOICE_ALLOW_INTERRUPTIONS=1`), `--endpointing` (sets `VOICE_MIN_ENDPOINTING_DELAY`), `--max-endpointing` (sets `VOICE_MAX_ENDPOINTING_DELAY`)
10. Router `route_graph` and helper functions remain synchronous (pure state inspection, no I/O)

**Why async nodes matter:**
- Voice I/O operations (TTS playback, VAD recording, STT transcription) can now yield control back to the event loop
- Future integration with LiveKit Agent's `AgentSession` can run alongside LangGraph without blocking
- The async voice interface layer (Phase 6a) is now properly wired into the graph execution path

---

**What was done (Phase 6a — voice interface layer):**
1. `AIVoiceInterface.speak()` — replaced subprocess + `tts_helper.py` with `KokoroMLXTTS._synthesize_to_pcm()` (async, uses aivoice_engine TTS)
2. `AIVoiceInterface.listen_and_transcribe()` — replaced subprocess + `whisper-cli` with `WhisperCppSTT._recognize_impl()` (async, uses aivoice_engine STT with sample-rate conversion, stereo-to-mono, language detection)
3. Added `_transcribe_async()` — converts float32 audio to LiveKit `AudioFrame`, calls `WhisperCppSTT`, extracts text + language
4. Added `_speak_async()` — calls `KokoroMLXTTS._synthesize_to_pcm()`, converts PCM bytes to float32 for sounddevice playback
5. Added `set_voice()` method — enables cross-module voice switching when `WhisperCppSTT` detects language changes
6. Added `KokoroMLXTTS()` instance in `__init__` — stored as `self._tts` for TTS calls
7. Adjusted VAD parameters to be less aggressive:
   - `_VAD_NOISE_MARGIN`: 3.0 → 5.0 (harder to trigger speech, prevents premature cutoff)
   - `_VAD_SILENCE_TIMEOUT`: 0.8 → 1.5s (longer silence before stop, prevents cutting mid-sentence)
   - `_VAD_PRE_ROLL`: 0.3 → 0.5s (more pre-speech buffer)
   - `_VAD_POST_ROLL`: 0.2 → 0.3s (more post-speech buffer)
8. Cleaned up unused imports (`subprocess`, `tempfile`, `soundfile`)
9. Singleton cache for `get_voice_interface()` (device selection happens once)

**Why the current approach is insufficient:**

| Problem | Current Implementation | LiveKit Agent provides |
|---|---|---|
| **TTS blocking** | `speak()` calls `tts_helper.py` subprocess → full WAV synthesis → `sd.wait()` blocks until playback finishes. AI is silent during synthesis. | `KokoroMLXTTS.synthesize()` → `_KokoroChunkedStream` pushes 100ms audio chunks incrementally. Audio starts playing while TTS is still generating. |
| **STT/VAD quality** | Custom RMS-based VAD with hardcoded thresholds (noise floor, silence timeout, margin). Fragile to ambient noise, cuts speech prematurely. | `silero.VAD.load()` — production-grade neural VAD, integrated into `factory.py` via `create_agent()`. |
| **Turn detection** | Manual silence counter (`_VAD_SILENCE_TIMEOUT`, `_VAD_NOISE_MARGIN`). No configurable endpointing delays. | `TurnDetectionMode` with `min_endpointing_delay` / `max_endpointing_delay` — properly configured by the agent. |
| **Interruptions** | None. AI speaks full utterance before listening begins. User must wait. | `allow_interruptions=True` — user can interrupt mid-speech, agent handles gracefully. |
| **Language switching** | Post-hoc voice swap after STT completes (`_voice_map.get(lang)`). | Integrated via `WhisperCppSTT._tts` cross-module link — voice updates during the pipeline. |
| **Flow model** | Synchronous, blocking: `speak()` → `sd.wait()` → `_record_audio_with_vad()` → whisper subprocess → LLM call → repeat. Each step serially blocks the thread. | Fully async pipeline: STT → LLM → TTS all streaming in parallel through `AgentSession`. |

**What needs to happen:**

1. **`AIVoiceInterface.speak()`** — Use `KokoroMLXTTS.synthesize()` and consume `_KokoroChunkedStream` to push audio chunks via LiveKit's `AudioEmitter`, not the `tts_helper.py` subprocess path. The TTS already has `_KokoroChunkedStream` and `_KokoroSynthesizeStream` ready — they just need to be wired into playback.

2. **`AIVoiceInterface.listen_and_transcribe()`** — Replace the custom `sounddevice` VAD loop with `WhisperCppSTT` + `silero.VAD` from `aivoice_engine`. The STT class already handles sample-rate conversion, stereo-to-mono, and language-aware voice switching.

3. **Interview loop** — Convert `nodes.py` and `graph.py` to async so the LiveKit agent's `AgentSession` can drive the turn-taking loop with proper VAD-based endpointing instead of manual `sd.wait()` + manual recording.

4. **Configuration** — Expose `allow_interruptions`, `min_endpointing_delay`, `max_endpointing_delay` as env vars or CLI flags so the user can tune responsiveness.

**Key aivoice_engine components to reuse:**
- `aivoice_engine.KokoroMLXTTS` — TTS with streaming chunk support
- `aivoice_engine.WhisperCppSTT` — STT with VAD-segmented audio, sample-rate conversion, language switching
- `aivoice_engine.create_agent()` — wires STT + TTS + Silero VAD + LLM into a `livekit.agents.voice.agent.Agent`
- `livekit.agents.voice.agent_session.AgentSession` — manages the async turn-taking loop

---

## Phase 7: Report Generation

**Goal:** Add a `generate_report_node` that produces a structured `.md` file with interview flow and executive summary after the interview ends.

**Files:** `src/schema.py`, `src/nodes.py`, `src/graph.py`, `src/main.py`, `src/reporter.py`, `src/prompts.py`

**Status: COMPLETED**

**What was done:**
1. Added `report_path: str | None` field to `InterviewState` (removed planned `interview_flow` — derived directly from `conversation_history` instead)
2. Created `ReportSummary` Pydantic model with `executive_summary`, `topic_findings`, `key_quotes`, `unanswered_questions`, `confidence_level`
3. Created `src/reporter.py` — `generate_report_node` that:
   - Extracts transcript from `conversation_history` (HumanMessage = Interviewee, AIMessage = Interviewer)
   - Calls LLM with `ReportSummary` structured output
   - Writes `.md` file with sections: Header, Topic Coverage, Executive Summary, Topic Findings, Key Quotes, Unanswered Items, Full Transcript
4. Wrote `REPORT_GENERATION_PROMPT` in `src/prompts.py`
5. Graph wiring in `nodes.py`:
   - `route_graph` returns `"generate_report"` instead of `END` when interview ends
   - Added `generate_report` node + conditional edge in `build_interview_graph`
   - `generate_report` → `END` unconditional edge
6. Added `--report <path>` CLI flag in `main.py`
7. Added crash recovery in `graph.py` — generates report on KeyboardInterrupt or exception if conversation data exists
8. `_default_state` accepts `report_path` parameter, passed through from `run_interview_async`

---

## Phase 8: Interview Flow Enhancements

**Goal:** Fix the silence-interruption bug where user responses are cut off mid-sentence due to aggressive VAD endpointing.

**Files:** `src/voice_interface.py`, `src/nodes.py`, `src/prompts.py`

**Status: COMPLETED**

**What was done:**
1. `_VAD_SILENCE_TIMEOUT` moved from class constant to instance attribute, default 1.5 → 3.0s
2. Added `VOICE_SILENCE_TIMEOUT` env var (default 3.0) — user can tune for slower/faster speakers
3. Added `_VAD_MAX_RECORDING_SECS` instance attribute, default 60s, configurable via `VOICE_MAX_RECORDING_SECS`
4. Added max duration guard in `_do_record` loop — kills recording if it exceeds the limit
5. Added pulsing "Still listening..." indicator during silence window (every 0.8s with dot count)
6. Updated `INTERVIEWER_SYSTEM_PROMPT` — instruction to repeat question once on "(no response)" before moving on

**Root cause:**
- The RMS-based VAD uses a fixed silence timeout (`_VAD_SILENCE_TIMEOUT = 1.5s`) that is too short for natural speech patterns
- Users naturally pause 1-2 seconds between thoughts, which triggers the VAD to stop recording prematurely
- The noise margin (now 2.0) combined with the short silence timeout creates a "brittle endpointing" problem — speech is detected correctly, but recording stops at the first brief pause

**Fixes:**

1. **Increase default silence timeout** — `_VAD_SILENCE_TIMEOUT`: 1.5 → 3.0s
   - Natural speech typically has 2-3 second pauses between clauses
   - 3.0s gives users breathing room without waiting too long

2. **Add configurable silence timeout via env var** — `VOICE_SILENCE_TIMEOUT`
   - Default: 3.0
   - User can tune: `VOICE_SILENCE_TIMEOUT=4.0` for slower speakers, `VOICE_SILENCE_TIMEOUT=2.0` for faster interviews

3. **Add max recording duration** — `_VAD_MAX_RECORDING_SECS` (default: 60s)
   - Prevents runaway recordings if speech is never detected
   - Configurable via `VOICE_MAX_RECORDING_SECS`

4. **Add adaptive noise floor tracking**
   - Current implementation uses a fixed 2-second noise floor estimation at the start
   - Improve: periodically re-sample noise floor during recording (every 5s) to adapt to changing ambient conditions
   - Prevents threshold drift when background noise changes mid-recording

5. **Add "recording still active" indicator during silence**
   - Show a pulsing indicator during the silence window so the user knows the mic is still listening
   - Prevents users from stopping early thinking the recording already ended

6. **Interviewer prompt enhancement** — Add instruction to handle "(no response)" gracefully
   - If STT returns empty, the interviewer should prompt again rather than moving to a new topic
   - Update `EVALUATOR_SYSTEM_PROMPT` to handle empty responses explicitly

7. **LiveKit Agent integration (future)** — Phase 6's remaining items mention replacing custom VAD with `silero.VAD` from `aivoice_engine`
   - This is the long-term fix; the custom RMS VAD will be replaced entirely
   - Until then, the above tuning mitigates the issue

**VAD parameter table (proposed):**

| Parameter | Current | Proposed | Notes |
|---|---|---|---|
| `_VAD_SILENCE_TIMEOUT` | 1.5s | 3.0s | Default for natural speech |
| `_VAD_NOISE_MARGIN` | 2.0 | 2.0 | Tuned in Phase 6b |
| `_VAD_PRE_ROLL` | 0.5s | 0.5s | OK as-is |
| `_VAD_POST_ROLL` | 0.3s | 0.3s | OK as-is |
| `_VAD_MAX_RECORDING_SECS` | N/A | 60s | New safety limit |

**VAD parameter defaults (instance-level, configurable via env vars):**

| Parameter | Default | Env Var |
|---|---|---|
| `_VAD_SILENCE_TIMEOUT` | 3.0s | `VOICE_SILENCE_TIMEOUT` |
| `_VAD_MAX_RECORDING_SECS` | 60s | `VOICE_MAX_RECORDING_SECS` |

---

## File Structure

```
PrimaryMarketResearchAgent/
├── plan.md
├── src/
│   ├── __init__.py          # Logging setup (Phase 17c)
│   ├── schema.py            # Phase 1 + Phase 17 (consecutive_probes, max_turns)
│   ├── voice_interface.py   # Phase 2 (Mock + AIVoiceInterface) + Phase 17 (VAD timeout)
│   ├── prompts.py           # Phase 3 + Phase 17 (lenient evaluator, anti-premature-end)
│   ├── nodes.py             # Phase 3 (interviewer, evaluator, router) + Phase 17 (probe tracking)
│   ├── graph.py             # Phase 4 + Phase 17 (new state defaults)
│   └── main.py              # Phase 4 (CLI entry point) + Phase 17 (new flags)
├── tests/                   # Phase 17b
│   ├── __init__.py
│   ├── test_graph.py        # Graph logic unit tests
│   ├── test_evaluator.py    # Evaluator model tests
│   └── test_voice_interface.py  # Voice config tests
├── reports/                     # Generated .md reports (default CWD)
├── requirements.txt
└── .env.example
```

---

## Phase 9b: Fix LiveKit Connection & Voice Interface Routing

**Goal:** Fix the cascading failures that prevented the app from starting and connecting to the LiveKit server.

**Files:** `src/voice_interface.py`, `src/main.py`, `.env`

**Status: COMPLETED**

**What was done:**
1. **Fixed `LIVEKIT_URL` protocol** — `https://localhost:7880` → `ws://localhost:7880` (LiveKit uses WebSocket, not HTTPS)
2. **Fixed `ensure_local_livekit_server()` crash** — `import subprocess as _sub` was inside the `else` block (no-credentials path), causing `UnboundLocalError` when credentials were pre-set in `.env`. Moved import to function top so it's always available.
3. **Added server reachability check** — When credentials are pre-set in `.env`, the function now TCP-connects to validate the server is actually reachable. If unreachable, falls through to start the local server and override env vars. Previously returned `True` immediately for any pre-set credentials, even if no server was running.
4. **Fixed `wait_for_playout()` hanging** — `SpeechHandle.wait_for_playout()` had no timeout, hanging forever when the audio pipeline didn't confirm playback. Added `asyncio.wait_for()` with estimated duration based on text length (`len(text) / 3.0 * 1.5`).
5. **Fixed `VOICE_MODE=real` interface routing** — `get_voice_interface()` tried `LiveKitVoiceInterface` first, but its `RoomIO` audio pipeline doesn't work in local mode (no remote participant, so audio never reaches the speaker). Changed to use `AIVoiceInterface` directly for `VOICE_MODE=real`.
6. **Added non-interactive device auto-detection** — `AIVoiceInterface.__init__` prompted for audio device selection via `input()`, which blocks in non-interactive contexts. Added `sys.stdin.isatty()` check: if not a TTY, skips prompting and auto-detects devices.
7. **Fixed JWT key length warning** — `devkey`/`mysecret` were only 8 chars; SHA256 requires 32+ bytes. Replaced with `secrets.token_urlsafe(32/48)` keys. Updated both `.env` and `_DEFAULT_LIVEKIT_API_KEY`/`_DEFAULT_LIVEKIT_API_SECRET` in `voice_interface.py`.
8. **Fixed diagnostic message** — Updated `main.py` voice interface info display to show the actual interface name (`AIVoiceInterface` / `LiveKitVoiceInterface` / `MockVoiceInterface`) instead of the misleading "LiveKit: **ACTIVE**" message when using `AIVoiceInterface`.

**Result:** The app now:
- Starts the local LiveKit server automatically when no server is reachable
- Uses `AIVoiceInterface` for `VOICE_MODE=real` (local mic/speaker via sounddevice + Kokoro/Whisper)
- TTS plays audio correctly, recording captures speech, full interview loop works end-to-end

---

## Phase 9: Replace Custom VAD with LiveKit Agent Turn-Taking

**Goal:** Replace the custom RMS-based VAD recording loop with the `AgentSession` from `aivoice_engine`, which uses production-grade Silero VAD, proper turn detection, and streaming STT/TTS.

**Files:** `src/voice_interface.py` (major rewrite), `src/nodes.py`, `src/graph.py`

**Status: COMPLETED**

**What was done:**
1. Added `LiveKitVoiceInterface` class implementing `VoiceInterface` ABC:
   - Uses `AgentSession` with `turn_detection="manual"` for controlled interview turn-taking
   - `speak_async()` calls `session.say()` with the agent's built-in TTS pipeline
   - `listen_and_transcribe_async()` uses agent's internal VAD (via `AudioRecognition._wait_for_user_silence()`) for listening endpointing + `session.commit_user_turn()` for STT transcript
   - `aclose()` closes the LiveKit session, RoomIO, and room connection
   - Lazy session startup via `_ensure_started()`
2. Added `aclose()` method to `VoiceInterface` ABC (no-op default) and all implementations
3. Updated `get_voice_interface()` factory with three modes:
   - `VOICE_MODE=livekit` → `LiveKitVoiceInterface` (requires LiveKit server)
   - `VOICE_MODE=real` → tries `LiveKitVoiceInterface`, falls back to `AIVoiceInterface`
   - `VOICE_MODE=mock` → `MockVoiceInterface` (unchanged)
4. Updated `run_interview_async()` in `graph.py` to call `voice.aclose()` in finally block
5. Added LiveKit configuration to `.env`: `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
6. Added `RoomIO` in `_ensure_started()` for mic capture and speaker playback (sends audio to LiveKit room)
7. Added sync `speak()` and `listen_and_transcribe()` wrappers to `LiveKitVoiceInterface`
8. Removed unused `room_io` import from `_ensure_started()`

**Configuration env vars:**
| Var | Default | Description |
|---|---|---|
| `LIVEKIT_URL` | (required for livekit mode) | LiveKit server WebSocket URL |
| `LIVEKIT_API_KEY` | (required) | LiveKit API key for JWT generation |
| `LIVEKIT_API_SECRET` | (required) | LiveKit API secret for JWT generation |
| `VOICE_ALLOW_INTERRUPTIONS` | `True` | Passed to `session.say()` |
| `VOICE_MIN_ENDPOINTING_DELAY` | `0.5` | Min silence (s) before committing turn |
| `VOICE_MAX_RECORDING_SECS` | `60` | Max recording duration for LiveKit mode |

**No breaking changes:** `VOICE_MODE=real` (current default) falls back to `AIVoiceInterface` — existing behavior preserved.

**Bug fix — interview stopping after one turn:**
- **Root cause:** `listen_and_transcribe_async()` created a VAD stream but never fed it audio frames, so `vad_stream.__anext__()` never fired and the method returned empty string after the first turn
- **Fix:** Removed the broken VAD monitoring loop entirely. Now uses the agent's internal `AudioRecognition._wait_for_user_silence()` which taps into the same Silero VAD that processes RoomIO audio — no separate mic capture needed
- **RoomIO:** Added `RoomIO` to `_ensure_started()` with `audio_enabled=True` for both input and output — this is what captures mic audio and sends it to the LiveKit room for STT processing
- **Turn flow:** `speak_async()` → `session.say()` plays TTS → `listen_and_transcribe_async()` waits for agent idle → waits for user silence via agent's VAD → `commit_user_turn(skip_reply=True)` gets STT transcript → graph routes back to interviewer

**Root cause of speech cutoffs:**
- The current `_do_record()` in `voice_interface.py` uses a hand-rolled RMS-based VAD loop that records audio into a Python list, then concatenates it into an ndarray
- This approach has fundamental limitations:
  - RMS threshold is a single-pass noise floor estimate — it doesn't adapt to speech dynamics
  - Silence detection uses a fixed counter — no semantic awareness of speech patterns
  - The recording is blocking: `sd.InputStream.read()` blocks the thread until the silence timeout fires
  - No natural language endpointing — it can't tell the difference between a pause mid-sentence and a completed thought
- The result: the VAD fires at natural speech pauses (1-3s between clauses), cutting responses mid-sentence

**Current implementation analysis:**
- `_do_record()` (voice_interface.py:424-543): custom RMS VAD loop with `sd.InputStream`
- `listen_and_transcribe_async()` (voice_interface.py:291-316): calls `_record_audio_with_vad()` → `_transcribe_async()`
- `_transcribe_async()` (voice_interface.py:367-398): converts PCM → LiveKit `AudioFrame` → `WhisperCppSTT._recognize_impl()`
- This is a hybrid approach: uses LiveKit `AudioFrame` + `WhisperCppSTT` but wraps them in a custom VAD loop

**What LiveKit Agent provides:**
- `livekit.agents.voice.agent.AgentSession` — manages the full async turn-taking loop
- `silero.VAD` — neural VAD trained on real speech, far superior to RMS thresholding
- `TurnDetectionMode` with configurable `min_endpointing_delay` / `max_endpointing_delay`
- Built-in interruption handling (`allow_interruptions`)
- Streaming: STT → LLM → TTS all run in parallel, audio starts playing while TTS is still generating
- The `create_agent()` factory in `aivoice_engine/factory.py` already wires everything together

**Design:**

1. **New `LiveKitVoiceInterface` class** — wraps `AgentSession` from `aivoice_engine`:
   - Uses `create_agent()` from `aivoice_engine.factory` to create a `livekit.agents.voice.agent.Agent`
   - The Agent internally creates an `AgentSession` that manages the full STT→LLM→TTS loop
   - For the interview use case, we need to control turn-taking from the graph (not from the Agent's own LLM prompt)
   - Approach: use `AgentSession` directly with a custom `ConversationHandler` or use the Agent with a system prompt that instructs it to ask one question at a time and wait for responses

2. **Fallback strategy** — if LiveKit is not available:
   - Fall back to the current custom VAD loop (unchanged from Phase 8)
   - This maintains compatibility for development/testing without LiveKit installed

3. **Voice interface factory update** — `get_voice_interface()`:
   - `VOICE_MODE=real` → try `LiveKitVoiceInterface`, fall back to `AIVoiceInterface` (current custom VAD)
   - `VOICE_MODE=livekit` → raise error if LiveKit unavailable
   - `VOICE_MODE=mock` → unchanged

4. **Node compatibility** — the `listen_and_evaluate_node` interface doesn't change:
   - Still calls `await voice.speak_async(utterance)` then `await voice.listen_and_transcribe_async()`
   - The LiveKit implementation wraps `AgentSession` and drives the turn-taking internally

5. **Configuration** — existing env vars continue to work:
   - `VOICE_ALLOW_INTERRUPTIONS` → passed to `AgentSession` constructor
   - `VOICE_MIN_ENDPOINTING_DELAY` → passed to `TurnDetectionMode`
   - `VOICE_MAX_ENDPOINTING_DELAY` → passed to `TurnDetectionMode`

**Key aivoice_engine components to use:**
- `aivoice_engine.factory.create_agent(stt, tts)` → `livekit.agents.voice.agent.Agent`
- `livekit.agents.voice.agent_session.AgentSession` — the async turn-taking engine
- `livekit.plugins.silero.VAD` — production-grade neural VAD (loaded inside `create_agent`)

**Why this fixes the cutoff problem:**
- Silero VAD uses a neural model trained on real speech patterns, not RMS amplitude
- Turn detection uses configurable endpointing delays (min/max) instead of a fixed silence counter
- The AgentSession handles natural speech pauses intelligently — it waits for semantic completion, not just amplitude drops
- Streaming TTS means audio starts playing while LLM is still generating, reducing perceived latency

---

## Phase 10: Interviewer "Stop" Functionality

**Goal:** Add a "stop" command that immediately ends the interview and jumps to report generation, interrupting any ongoing speech or recording.

**Files:** `src/nodes.py`, `src/voice_interface.py`, `src/main.py`, `src/graph.py`

**Status: COMPLETED**

**What was done:**
1. Added `async stop()` method to `VoiceInterface` ABC (no-op default)
2. `MockVoiceInterface.stop()` — prints informational message (no-op)
3. `AIVoiceInterface.stop()` — calls `sd.stop()` to halt TTS playback + sets `_recording_cancelled` threading event
4. `AIVoiceInterface.__init__` — added `_recording_cancelled` threading.Event and `_playback_stream` tracker
5. `AIVoiceInterface._do_record()` — checks `_recording_cancelled` at top of main loop; clears event after aborting
6. `LiveKitVoiceInterface.stop()` — clears pending user turns and cancels active speech handle
7. `nodes.py` — added `stop_interview()` / `is_stop_requested()` module-level functions with `threading.Event` flag
8. `route_graph()` — checks `is_stop_requested()` before all other routing conditions; routes to `generate_report`
9. `listen_and_evaluate_node()` — checks `is_stop_requested()` after `speak_async()` and after `listen_and_transcribe_async()`; returns `next_step="end"` if stop was requested
10. `run_interview_async()` — on `KeyboardInterrupt`, calls `await voice.stop()` before returning state
11. Added `--auto-report` CLI flag — always generates a report even with no conversation data
12. `run_interview_async()` accepts `auto_report: bool` parameter; report generation triggers on `conversation_history or auto_report`

**Behavior before this phase:**
- User can type "quit"/"exit"/"q" during the STT result echo (nodes.py:225) — but only if they're fast enough
- During active TTS playback, the user can't interrupt — `sd.wait()` blocks
- During active recording, the user can't cancel — the VAD loop runs to completion
- `KeyboardInterrupt` (Ctrl-C) works between nodes and triggers crash recovery (Phase 7), but not during active voice I/O

**Stop flow (implemented):**
```
User presses Ctrl-C during interview
  → KeyboardInterrupt caught in run_interview_async
  → voice.stop() called:
      - AIVoiceInterface: sd.stop() halts TTS, _recording_cancelled aborts VAD loop
      - LiveKitVoiceInterface: clears user turns, cancels active speech handle
      - MockVoiceInterface: prints message (no-op)
  → Current node checks is_stop_requested() after voice ops → returns next_step="end"
  → route_graph() sees stop signal → routes to generate_report
  → Report generated with existing conversation history
  → Coverage summary printed
  → Exit
```

---

## Phase 11: Fix VAD Endpointing — Responses Cut Mid-Sentence

**Goal:** Eliminate the systematic mid-sentence cutoffs observed in interview transcripts. The RMS-based VAD fires at natural speech pauses (1-2s), truncating responses before completion.

**Files:** `src/voice_interface.py`

**Status: COMPLETED**

**What was done:**
1. Increased `_VAD_POST_ROLL` from 0.3s → 0.5s (more buffer after silence before stopping recording)
2. Added speech activity hysteresis — two thresholds:
   - `speech_threshold` (noise × 2.0): triggers speech detection when waiting
   - `hysteresis_threshold` (noise × 3.0): required to reset silence counter
   - Brief filler sounds between these thresholds don't reset the silence counter, preventing premature extension of the recording window
3. Added `speech_active` and `speech_above_hysteresis` state variables to track hysteresis state
4. Added explicit duration logging: `[STT] "text" (duration: X.Xs)` in `listen_and_transcribe_async`
5. Exposed `_last_response_duration_secs` as instance attribute on all VoiceInterface implementations (AIVoiceInterface, LiveKitVoiceInterface, MockVoiceInterface)

**VAD parameter table (current):**

| Parameter | Value | Env Var |
|---|---|---|
| `_VAD_SILENCE_TIMEOUT` | 5.0s | `VOICE_SILENCE_TIMEOUT` |
| `_VAD_NOISE_MARGIN` | 2.0 | `VOICE_NOISE_MARGIN` — **now configurable** |
| `_VAD_PRE_ROLL` | 0.5s | (none) |
| `_VAD_POST_ROLL` | 0.5s | (none) — **increased from 0.3s** |
| `_VAD_MAX_RECORDING_SECS` | 60s | `VOICE_MAX_RECORDING_SECS` |
| Hysteresis multiplier | 1.5× speech threshold | (hardcoded) — **new** |
| `_VAD_ADAPTIVE_WINDOW` | 5.0s | (hardcoded) — **new** |

**Additional VAD fix (adaptive noise + diagnostics):**
- **Adaptive noise floor tracking**: During the waiting-for-speech phase, the noise floor is re-estimated every 5 seconds. This adapts to changing ambient conditions (e.g., a door closing, HVAC cycling) that would otherwise make the initial threshold stale
- **`VOICE_NOISE_MARGIN` env var**: Users can lower the speech threshold multiplier when speech isn't detected. Default is 2.0× noise floor. Try `VOICE_NOISE_MARGIN=1.2` if the VAD consistently misses speech in quiet rooms
- **Timeout diagnostics**: When recording times out without detecting speech, the VAD now prints a diagnostic showing the max RMS observed vs. the threshold, with a suggestion to speak louder or lower the margin

---

## Phase 12: Improve Coverage Evaluator for Truncated/Incomplete Responses

**Goal:** Prevent the coverage evaluator from drawing conclusions from truncated or incomplete responses.

**Files:** `src/schema.py`, `src/nodes.py`, `src/prompts.py`, `src/reporter.py`, `src/graph.py`

**Status: COMPLETED**

**Current VAD parameters (as of codebase):**
| Parameter | Value | Env Var |
|---|---|---|
| `_VAD_SILENCE_TIMEOUT` | 5.0s | `VOICE_SILENCE_TIMEOUT` |
| `_VAD_NOISE_MARGIN` | 2.0 | (none) |
| `_VAD_PRE_ROLL` | 0.5s | (none) |
| `_VAD_POST_ROLL` | 0.3s | (none) |
| `_VAD_MAX_RECORDING_SECS` | 60s | `VOICE_MAX_RECORDING_SECS` |

**What's been done (Phase 8 + Phase 9b + Phase 11 fixes):**
- `_VAD_SILENCE_TIMEOUT` increased from 1.5s → 3.0s → 5.0s
- `_VAD_NOISE_MARGIN` tuned from 5.0 → 2.0, now configurable via `VOICE_NOISE_MARGIN`
- `_VAD_PRE_ROLL` set to 0.5s
- `_VAD_POST_ROLL` increased from 0.3s → 0.5s
- Pulsing "Still listening..." indicator added during silence window
- `VOICE_SILENCE_TIMEOUT`, `VOICE_MAX_RECORDING_SECS`, and `VOICE_NOISE_MARGIN` env vars added
- Speech activity hysteresis (two-tier threshold) added
- Adaptive noise floor re-estimation added (every 5s during waiting-for-speech)
- Timeout diagnostics with max_rms vs. threshold comparison added

**Remaining long-term work:**
- Phase 9's `LiveKitVoiceInterface` with `silero.VAD` would replace the RMS VAD entirely with a neural VAD, which is fundamentally more robust
- Until then, the adaptive noise tracking + hysteresis + configurable margin provide a much more resilient RMS-based approach

**Design:** (expanded from original plan)
1. Increase `_VAD_POST_ROLL` from 0.3s → 0.5s (simple config change)
2. Add speech activity hysteresis (require 200ms RMS spike above threshold before resetting silence counter)
3. Add audio duration logging: `[STT] "text" (duration: 4.2s)`
4. **Adaptive noise floor tracking**: Re-estimate noise floor every 5 seconds during waiting-for-speech phase
5. **`VOICE_NOISE_MARGIN` env var**: Lower threshold multiplier when speech isn't detected (default 2.0, try 1.2)
6. **Timeout diagnostics**: Show max_rms vs. threshold when recording times out, with actionable suggestions
7. Long-term: `LiveKitVoiceInterface` with `silero.VAD` replaces RMS VAD entirely (Phase 9)

---

## Phase 12: Improve Coverage Evaluator for Truncated/Incomplete Responses

**Goal:** Prevent the coverage evaluator from drawing conclusions from truncated or incomplete responses.

**Files:** `src/schema.py`, `src/nodes.py`, `src/prompts.py`, `src/reporter.py`, `src/graph.py`

**Status: COMPLETED**

**What was done:**
1. Added `response_duration_secs: float | None` and `last_response_incomplete: bool` to `InterviewState`
2. Added `response_complete: bool` and `incompleteness_reason: str | None` to `EvaluatorOutput` Pydantic model
3. Rewrote `EVALUATOR_SYSTEM_PROMPT` — now includes duration signal and completeness criteria:
   - Flags truncated responses: duration < 3s, < 5 words without subject/verb, mid-sentence ending, filler words without completion
   - Instructs evaluator to skip coverage updates for truncated responses and set `probing_needed=true`
4. Updated `listen_and_evaluate_node`:
   - Reads `_last_response_duration_secs` from voice interface
   - Passes duration to evaluator prompt as `{duration_secs}`
   - Extracts `response_complete` and `incompleteness_reason` from evaluator result
   - Skips coverage updates when `response_complete=false`
   - Sets `last_response_incomplete` flag in returned state
5. Updated `interviewer_node`:
   - Checks `last_response_incomplete` from state
   - Injects note into system prompt: "The user's last response was cut off mid-speech. Repeat your previous question or rephrase it."
6. Updated `_default_state` in `graph.py` with new field defaults (`response_duration_secs=None`, `last_response_incomplete=False`)
7. Updated `_build_transcript` in `reporter.py`:
   - Appends `[...]` to interviewee responses that lack terminal punctuation or end with ellipsis
   - Prevents presenting fragments as findings in the final report
8. Updated `generate_report_node`:
   - Passes `last_response_incomplete` and `response_duration_secs` to report prompt
   - Instructs LLM not to draw conclusions from incomplete responses

---

## Phase 13: Error Handling & Reliability

**Goal:** Replace broad exception swallowing with specific error handling, add retry logic for LLM calls, and make structured output failures visible.

**Files:** `src/nodes.py`, `src/reporter.py`, `src/graph.py`

**Status: COMPLETED**

### 13a: Specific Exception Handling

**Problem:** Multiple nodes catch `Exception` and return empty defaults, making debugging impossible:

```python
# Current (nodes.py:330-336)
except Exception:
    coverage_updates = {}
    next_topic = None
    probing_needed = False
    ...
```

**Changes:**
1. Replace bare `except Exception` with specific exceptions (`json.JSONDecodeError`, `ValueError`, `langchain_core.exceptions.OutputParserException`)
2. Add `logging.warning()` calls that include the exception type and a truncated message context
3. Keep the fallback behavior (return empty defaults) but make failures visible in logs
4. Add error counters to `InterviewState` for observability (e.g., `llm_error_count: int`)

### 13b: Retry Logic for LLM Calls

**Problem:** Any transient network error, timeout, or rate limit causes immediate interview failure.

**Changes:**
1. Create a `retry_invoke()` helper in `src/nodes.py`:
   - Configurable retry count (default 3) and backoff factor (default 1.5)
   - Max delay cap of 30s between retries
   - Retries on: `TimeoutError`, `ConnectionError`, `APIConnectionError`, `RateLimitError`
2. Apply to all three LLM call sites:
   - `interviewer_node` — LLM call for question generation
   - `listen_and_evaluate_node` — evaluator LLM call
   - `generate_report_node` — report generation LLM call
3. Add `LLM_MAX_RETRIES` and `LLM_RETRY_BACKOFF` env vars for tuning
4. Log each retry attempt with attempt number and delay

### 13c: Structured Output Fallback Diagnostics

**Problem:** When `with_structured_output` fails, the code silently falls back to JSON parsing from `result.content`. This degrades quality without any indication.

**Changes:**
1. Add `logging.warning()` when structured output parsing fails, including the raw model response (truncated to 500 chars)
2. Add a `structured_output_failures: list[str]` field to `InterviewState` to track which nodes fell back
3. After the interview, print a warning in the summary: `"[Warning] X LLM calls fell back to JSON parsing — output quality may be degraded"`
4. Consider a single retry with `temperature=0.0` before falling back to JSON parsing

### Files Modified

| File | Changes |
|---|---|
| `src/nodes.py` | Specific exceptions, retry helper, logging, error counters |
| `src/reporter.py` | Specific exceptions, retry helper, logging |
| `src/schema.py` | Add `llm_error_count: int` to `InterviewState` |
| `src/graph.py` | Print structured output failure summary |

---

## Phase 14: State Management & Persistence

**Goal:** Add LangGraph checkpointing for crash recovery, use annotated state with reducers for safer merges, and track actual elapsed time.

**Files:** `src/schema.py`, `src/graph.py`, `src/nodes.py`

**Status: COMPLETED**

### 14a: LangGraph Checkpointing

**Problem:** If the process crashes mid-interview, all conversation history is lost. The current "crash recovery" in `graph.py` only generates a report from whatever state was returned — it doesn't resume the interview.

**What was done:**
1. Added `MemorySaver` checkpointer in `graph.py` (`_build_checkpointer()`)
2. Graph compiled with `checkpointer=MemorySaver()` — `app = graph.compile(checkpointer=checkpointer)`
3. `run_interview_async()` accepts `resume_thread_id` parameter; checkpoints keyed by `thread_id`
4. Added `--resume <thread_id>` CLI flag in `main.py` — loads last checkpoint and continues from where the interview left off
5. On clean exit, checkpoint is retained; on process restart, user can resume
6. Graceful handling: if checkpoint exists but has no conversation data, starts fresh with a log message

### 14b: Annotated State with Reducers

**Problem:** `InterviewState` is a `TypedDict, total=False`. Nodes return partial dicts that LangGraph merges. If a node forgets a field, it gets dropped from state. No validation at the graph level.

**What was done:**
1. Converted `InterviewState` to annotated `TypedDict` with reducer functions in `schema.py`:
   - `conversation_history: Annotated[list[AnyMessage], add_messages]` — LangGraph's built-in message reducer
   - `topic_coverage: Annotated[dict, _merge_topic_coverage]` — custom merge, never downgrades status
   - `time_elapsed_mins: Annotated[float, lambda a, b: b if b is not None else a]` — additive reducer
   - `turn_count: Annotated[int, lambda a, b: b if b is not None else a]` — additive reducer
   - `llm_error_count: Annotated[int, lambda a, b: b if b is not None else a]` — additive reducer
   - `structured_output_failures: Annotated[list[str], lambda a, b: (a or []) + (b or [])]` — list append
2. Prevents accidental field drops — LangGraph merges using the reducer instead of replacing the entire dict
3. Backward compatible — nodes still return dicts, LangGraph handles the merge correctly

### 14c: Actual Elapsed Time Tracking

**Problem:** `time_elapsed_mins` increments by a fixed `TIME_PER_TURN` (1.5 min) regardless of actual time. This is fine for mock mode but inaccurate for real voice interviews where TTS playback and STT transcription consume variable time.

**What was done:**
1. Added `interview_start_time: float` to `InterviewState` (set to `time.monotonic()` at graph entry in `_default_state()`)
2. Added `_get_elapsed_mins()` helper in `graph.py` — computes `(time.monotonic() - start_time) / 60.0`
3. In `listen_and_evaluate_node`, computes `time_elapsed_mins` from actual elapsed time: `(_time.monotonic() - start_time) / 60.0`
4. `route_graph` uses actual elapsed time for time budget checks via `_is_time_up(state)`
5. `time_elapsed_mins` is an `Annotated[float, ...]` channel — the actual value from the node replaces the prior value

### Files Modified

| File | Changes |
|---|---|
| `src/schema.py` | Added `interview_start_time: float`, converted to annotated TypedDict with reducers |
| `src/graph.py` | Added `MemorySaver` checkpointer, resume logic, `_get_elapsed_mins()`, `--resume` support |
| `src/nodes.py` | Actual time tracking via `time.monotonic()` in `listen_and_evaluate_node` |
| `src/main.py` | Added `--resume` argument, passes `resume_thread_id` to `run_interview_async` |

---

## Phase 15: Interview Quality Enhancements

**Goal:** Improve topic selection strategy, add structured probing, and implement graduated time pressure.

**Files:** `src/nodes.py`, `src/prompts.py`

**Status: COMPLETED**

### 15a: Smart Topic Selection

**Problem:** `_pick_next_topic()` simply picks the first unaddressed topic in iteration order. A better strategy would consider balance and dependencies.

**What was done:**
1. Added `_strategic_topic_selection(state)` in `nodes.py`:
   - **Balance**: Prioritizes topics with fewer turns (`topic_turn_counts`)
   - **Priority ordering**: Respects `TOPIC_PRIORITY_ORDER` env var (comma-separated, lower index = higher priority)
   - **Fallback**: Still respects `unaddressed > partially_covered > fully_covered` ordering, breaks ties using priority → turn count → alphabetical
2. Added `topic_turn_counts: Annotated[dict[str, int], ...]` to `InterviewState` with merge reducer
3. `listen_and_evaluate_node` increments `topic_turn_counts` for the active topic each turn
4. `interviewer_node` uses `_strategic_topic_selection` as fallback when no `focus_topic` is set
5. Added `--topic-priority` CLI flag in `main.py` → sets `TOPIC_PRIORITY_ORDER` env var
6. Kept `_pick_next_topic()` as legacy fallback

### 15b: Structured Probing

**Problem:** The evaluator sets `probing_needed=True` and provides a `probing_hint`, but the interviewer prompt only says "ask a probing follow-up" generically. The `probing_hint` is visible in the prompt but there's no explicit mechanism to ensure probing happens.

**What was done:**
1. Added `probing_instruction: str | None` field to `InterviewState`
2. `listen_and_evaluate_node`: when `probing_needed=True`, sets `probing_instruction = f"Probe deeper on: {probing_hint}"` in the returned state
3. `interviewer_node`: reads `probing_instruction` from state, injects into system prompt as `PROBE DIRECTIVE: {probing_instruction}`
4. `interviewer_node`: clears `probing_instruction` to `None` after use (returned in state)
5. When probing is active, `listen_and_evaluate_node` keeps `current_topic` instead of switching topics

### 15c: Graduated Time Pressure

**Problem:** The urgency flag triggers at 80% time remaining with a single message. This is binary — either the interviewer is relaxed or panicking. A graduated approach gives smoother behavior.

**What was done:**
1. Added `_get_urgency_level(state)` → returns `"normal"`, `"caution"`, `"urgent"`, or `"wrap-up"` based on elapsed/allocated ratio:
   - `< 60%`: normal
   - `60-80%`: caution
   - `80-95%`: urgent
   - `> 95%`: wrap-up
2. Added `_urgency_instruction(urgency)` → returns urgency-specific text for prompt injection
3. `interviewer_node`: computes `urgency_level`, injects urgency instruction into system prompt
4. Added `urgency_level: Literal["normal", "caution", "urgent", "wrap-up"] | None` to `InterviewState`
5. Both `interviewer_node` and `listen_and_evaluate_node` set `urgency_level` in returned state
6. Wrap-up instruction instructs interviewer to set `route="end"` after one final question
7. Added `_URGENCY_INSTRUCTIONS` dict in `prompts.py` as reference

### Files Modified

| File | Changes |
|---|---|
| `src/schema.py` | Added `topic_turn_counts`, `probing_instruction`, `urgency_level` fields |
| `src/nodes.py` | Added `_strategic_topic_selection`, `_get_urgency_level`, `_urgency_instruction`; updated both nodes |
| `src/prompts.py` | Added `_URGENCY_INSTRUCTIONS` reference dict |
| `src/main.py` | Added `--topic-priority` CLI flag |
| `src/graph.py` | Updated `_default_state` with new field defaults |

---

## Phase 16: Voice & Audio Cleanup

**Goal:** Consolidate VAD configuration, fix LiveKit private API access, and differentiate model temperatures by node.

**Files:** `src/voice_interface.py`, `src/nodes.py`, `src/reporter.py`

**Status: COMPLETED**

### 16a: VAD Configuration Consolidation

**Problem:** VAD thresholds lived in two places: class attributes (`_VAD_NOISE_MARGIN = 2.0`) and env var reads (`VOICE_NOISE_MARGIN`). New users saw conflicting defaults in the code vs. the `.env` file.

**What was done:**
1. Created `VADConfig` dataclass in `src/voice_interface.py` with all VAD parameters:
   - `noise_margin`, `silence_timeout`, `max_recording_secs`, `pre_roll`, `post_roll`, `adaptive_window`, `hysteresis_multiplier`, `noise_window`, `chunk_size`
2. Added `load_vad_config()` function — resolves all values from env vars (`VOICE_NOISE_MARGIN`, `VOICE_SILENCE_TIMEOUT`, `VOICE_MAX_RECORDING_SECS`, `VOICE_VAD_*`) with defaults
3. Replaced all scattered `os.environ.get()` reads in `AIVoiceInterface._do_record()` with `self._vad_config.<field>` references
4. Added `_print_vad_config()` diagnostic in `AIVoiceInterface.__init__` — prints full VAD config on startup
5. Added backward-compat aliases (`_VAD_NOISE_MARGIN`, `_VAD_SILENCE_TIMEOUT`, etc.) on `AIVoiceInterface` for external code that may reference old attributes
6. Exported `VADConfig` and `load_vad_config` from the module for test usage

### 16b: Fix LiveKit Private API Access

**Problem:** `LiveKitVoiceInterface.listen_and_transcribe_async()` accessed private attributes (`self._session._activity._audio_recognition._wait_for_user_silence()`) to wait for user silence. This is a breaking risk with any LiveKit SDK update.

**What was done:**
1. Replaced the private API access with `commit_user_turn(skip_reply=True, stt_flush_duration=2.0)` which already incorporates VAD-based endpointing in manual turn-detection mode
2. Removed the separate "wait for user silence" step — `commit_user_turn()` implicitly waits for the user to speak and the VAD to detect endpointing before returning the transcript
3. Added a `# TODO` comment with a link to the LiveKit agents issue tracker for future public API improvements

### 16c: Temperature Differentiation by Node

**Problem:** All LLM calls used the same `temperature=0.7`. The coverage evaluator and report generator benefit from lower temperatures for consistency, while the interviewer needs higher creativity.

**What was done:**
1. Extended `_build_llm()` in `src/nodes.py` with `node_name` parameter and `_DEFAULT_TEMPERATURES` dict:
   - `interviewer`: 0.7 (creative, conversational)
   - `evaluator`: 0.1 (consistent, deterministic)
   - `report`: 0.3 (balanced)
2. Updated `interviewer_node` → `_build_llm(node_name="interviewer")`
3. Updated `listen_and_evaluate_node` → `_build_llm(node_name="evaluator")`
4. Replaced duplicate `_build_llm()` in `src/reporter.py` with shared `_build_llm(node_name="report")`
5. Added env var overrides: `INTERVIEWER_TEMPERATURE`, `EVALUATOR_TEMPERATURE`, `REPORT_TEMPERATURE`

### Files Modified

| File | Changes |
|---|---|
| `src/voice_interface.py` | `VADConfig` dataclass, `load_vad_config()`, `_print_vad_config()`, consolidated config, removed private LiveKit API |
| `src/nodes.py` | Temperature differentiation via `node_name` param, `_DEFAULT_TEMPERATURES`, env var overrides |
| `src/reporter.py` | Removed duplicate `_build_llm()`, uses shared function with `node_name="report"` |

---

## Phase 17: Testing & Observability

**Goal:** Add graph visualization, unit tests for graph logic, structured logging, and fix the critical bug where interviews stop after 2 turns.

**Files:** `tests/`, `src/nodes.py`, `src/graph.py`, `src/main.py`, `src/schema.py`, `src/prompts.py`, `src/voice_interface.py`

**Status: COMPLETED**

### 17a: Graph Visualization

**Changes:**
1. Added `--visualize` CLI flag to `main.py`
2. Compiles the graph and prints the Mermaid diagram to stdout
3. Usage: `python -m src.main --visualize > graph.mermaid`

### 17b: Unit Tests for Graph Logic

**Changes:**
1. Created `tests/test_graph.py` with tests for:
   - `route_graph()` — all routing conditions (stop signal, end route, time up, max turns, probe limit, all covered, continue)
   - `_pick_next_topic()` / `_strategic_topic_selection()` — priority ordering, tie-breaking
   - `_is_time_up()` — boundary conditions (exactly at limit, 1s before, 1s after)
   - `_is_all_covered()` — respects `MIN_TURNS_BEFORE_END` guard
   - `_history_to_text()` — empty history, mixed message types, long history
2. Created `tests/test_evaluator.py` with tests for:
   - `EvaluatorOutput` Pydantic model — valid inputs, truncated responses, edge cases
   - `CoverageUpdate` Pydantic model — valid statuses, invalid rejection
   - `_merge_topic_coverage` reducer — upgrade, downgrade prevention, new topics
3. Created `tests/test_voice_interface.py` with tests for:
   - `MockVoiceInterface` — basic speak/listen round-trip
   - `VADConfig` — env var resolution, default values, invalid env fallback
   - `_format_topic_coverage()` — empty dict, single topic, multiple topics

**48 tests, all passing.**

### 17c: Structured Logging

**Problem:** All output goes to `print()`. No log levels, no file output, no structured format for production deployments.

**Changes:**
1. `src/__init__.py` — `setup_logging()` with console (human-readable) and file (JSON) handlers
2. `src/nodes.py` — `logger.info()` for node transitions, `logger.warning()` for retries, `logger.error()` for LLM failures
3. `src/graph.py` — `logger.info()` for checkpoint resume, `logger.error()` for report generation failures
4. `src/voice_interface.py` — `logger.debug()` for VAD diagnostics
5. Added `--log-level` CLI flag (default `INFO`, options: `DEBUG`, `INFO`, `WARNING`, `ERROR`)
6. Added `--log-file` CLI flag — writes JSON-formatted logs to file

### 17d: Critical Bug Fix — Interview Stops After 2 Turns

**Problem:** The interview consistently stopped after 2 questions with no graceful end. Root causes identified and fixed:

**Root Cause 1: Infinite Probing Loop**
- When the evaluator marked a response as incomplete, `probing_needed=True` was set
- The interviewer probed, but there was no limit on consecutive probes
- After enough probes, the LLM decided to end the interview (no topics left to explore productively)
- **Fix:** Added `consecutive_probes` counter to `InterviewState`, incremented on each probe, reset on topic change
- `route_graph()` now checks `consecutive_probes >= MAX_CONSECUTIVE_PROBES` (default: 2) and routes to `generate_report`
- Configurable via `MAX_CONSECUTIVE_PROBES` env var and `--max-probes` CLI flag

**Root Cause 2: No Hard Turn Limit**
- Without a turn limit, the interview could run indefinitely or end unpredictably
- **Fix:** Added `max_turns` field to `InterviewState` (default: 20)
- `route_graph()` checks `turn_count >= max_turns` and routes to `generate_report`
- Configurable via `MAX_INTERVIEW_TURNS` env var and `--max-turns` CLI flag

**Root Cause 3: VAD Silence Timeout Too Aggressive (5s)**
- The RMS-based VAD fires at natural speech pauses (1-2s between clauses)
- A 5-second silence timeout meant the VAD could cut responses at the first brief pause
- **Fix:** Increased default `_VAD_SILENCE_TIMEOUT` from 5.0s to 10.0s
- Configurable via `VOICE_SILENCE_TIMEOUT` env var

**Root Cause 4: Evaluator Too Strict on Response Completeness**
- The evaluator flagged responses as truncated if: duration < 3s, < 5 words, no terminal punctuation, or filler words
- Spoken responses are naturally brief and often lack terminal punctuation
- This caused most responses to be marked incomplete, triggering probes → infinite loop
- **Fix:** Rewrote `EVALUATOR_SYSTEM_PROMPT` to be lenient:
  - Only flag as truncated when clearly cut off (mid-sentence with ellipsis, < 1s duration, empty)
  - Short but complete answers are NOT flagged as truncated
  - Added explicit instruction: "A short but complete answer should NOT be flagged as truncated"

**Root Cause 5: Interviewer Tends to End Prematurely**
- The interviewer prompt didn't instruct against ending early
- After a few turns with incomplete responses, the LLM chose `route="end"`
- **Fix:** Added instruction #7 to `INTERVIEWER_SYSTEM_PROMPT`: "DO NOT end the interview unless ALL topics are fully covered or time is genuinely up. It is better to ask one more question than to end prematurely."

**Files Modified:**

| File | Changes |
|---|---|
| `src/schema.py` | Added `consecutive_probes` and `max_turns` fields with reducers |
| `src/graph.py` | Added defaults for new fields in `_default_state()` |
| `src/nodes.py` | Added max turns and probe limit checks to `route_graph()`, probe tracking in `listen_and_evaluate_node()` |
| `src/prompts.py` | Lenient evaluator prompt, anti-premature-end interviewer instruction |
| `src/voice_interface.py` | VAD silence timeout: 5.0s → 10.0s |
| `src/main.py` | Added `--max-turns`, `--max-probes`, `--visualize` CLI flags |

### Files Modified

| File | Changes |
|---|---|
| `tests/test_graph.py` | New — graph logic unit tests |
| `tests/test_evaluator.py` | New — evaluator model tests |
| `tests/test_voice_interface.py` | New — voice config tests |
| `src/__init__.py` | Logging setup |
| `src/nodes.py` | Replace `print()` with `logger`, probe tracking, max turns/probe limit routing |
| `src/graph.py` | Replace `print()` with `logger`, new state defaults |
| `src/voice_interface.py` | Replace `print()` with `logger`, VAD config increase |
| `src/prompts.py` | Lenient evaluator, anti-premature-end interviewer instruction |
| `src/main.py` | Add `--visualize`, `--log-level`, `--log-file`, `--max-turns`, `--max-probes` flags |

### 17e: VAD Speech Detection Fix — Responses Not Detected

**Problem:** In real-mode interviews, the VAD consistently failed to detect speech, producing "Recording timeout" and "no speech detected" even when the user was speaking. This caused every turn to return "(no response)", which triggered probing → probe limit hit → interview ended after 2 turns.

**Root Cause:** The speech detection threshold was calculated as `noise_rms × noise_margin` (2.0×). In real rooms, ambient noise elevates the noise floor, so `noise_rms × 2.0` can exceed normal speech RMS (~0.05-0.3), making speech undetectable. The adaptive noise tracking only increased the noise floor (guarded at 2×), never decreased it — so a high initial measurement stayed permanently high.

**Fix:**
1. Added `speech_threshold: float = 0.015` to `VADConfig` — a fixed absolute threshold that reliably catches speech regardless of room conditions (normal speech RMS is ~0.05-0.3, room noise is typically < 0.01)
2. Replaced `speech_threshold = max(noise_rms * vad.noise_margin, 1e-4)` with `speech_threshold = vad.speech_threshold` in `_do_record()`
3. Removed the broken adaptive noise floor tracking loop (it was making things worse)
4. Updated VAD config diagnostic to show `speech_threshold` instead of `noise_margin`
5. Updated timeout diagnostic to reference `VOICE_SPEECH_THRESHOLD` env var
6. Added `VOICE_SPEECH_THRESHOLD` env var for tuning (default: 0.015)

**Files Modified:**
| File | Changes |
|---|---|
| `src/voice_interface.py` | Added `speech_threshold` field, fixed threshold calculation, removed adaptive noise tracking |

### 17f: Evaluator "(no response)" Handling

**Problem:** When the VAD failed to detect speech, the response was "(no response)". The evaluator flagged this as truncated → `probing_needed=true` → interviewer probed → "(no response)" again → probe limit hit → interview ended. This created a death spiral.

**Fix:**
1. Updated `EVALUATOR_SYSTEM_PROMPT` with a special case for "(no response)":
   - `response_complete = false`, `incompleteness_reason = "no_audio_captured"`
   - **`probing_needed = false`** — do NOT probe; the interviewer already repeats the question on "(no response)" per its prompt instructions
2. Probing is now reserved only for genuinely shallow/incomplete answers, not for audio capture failures

**Files Modified:**
| File | Changes |
|---|---|
| `src/prompts.py` | Added "(no response)" special case in evaluator prompt |

---

## Phase 18: Multi-Interview Aggregation

**Goal:** Aggregate findings across multiple interviews to produce consolidated market research insights.

**Files:** `src/aggregator.py`, `src/main.py`, `src/schema.py`, `src/prompts.py`

**Status: COMPLETED**

### 18a: Multi-Interview Report Collector

**What was done:**
1. Created `src/aggregator.py` with functions:
   - `_parse_report_to_summary()` — parses existing `.md` interview reports into `InterviewSummary`
   - `_parse_state_to_summary()` — converts saved JSON interview states into `InterviewSummary`
   - `_collect_interviews()` — scans a directory for `interview_report_*.md` and `interview_state_*.json` files
   - `generate_aggregated_report()` — passes merged findings to LLM for consolidated cross-interview analysis
   - `write_aggregated_report()` — writes `.md` report with sections: Executive Summary, Consensus Findings, Divergent Views, Common Themes, Overall Sentiment, Key Quotes, Individual Summaries, Methodology Note
2. Coverage rate computation per topic across interviews
3. Quote collection across all interviews with interview source attribution

### 18b: Aggregated Report Generation

**What was done:**
1. Created `AGGREGATED_REPORT_PROMPT` in `src/prompts.py` — instructs LLM to identify consensus, divergence, and cross-cutting themes
2. `generate_aggregated_report()` in `src/aggregator.py`:
   - Builds structured input from all interview summaries
   - Pre-computes coverage rates per topic
   - Calls LLM with structured output for `AggregatedReportSummary`
   - Falls back to pre-computed coverage rates on LLM failure
3. Added `AggregatedReportSummary` Pydantic model in `src/schema.py`:
   - `consensus_findings: dict[str, str]` — topics where most interviews agree
   - `divergent_views: list[str]` — topics with notable disagreement
   - `common_themes: list[str]` — cross-cutting themes
   - `overall_sentiment: str` — high-level market sentiment
   - `sample_size_note: str` — confidence disclaimer based on N

### CLI Usage
```bash
# Aggregate reports from a directory
python -m src.main --aggregate ./reports/ --aggregate-output consolidated_report.md

# Aggregate with auto-generated output path
python -m src.main --aggregate ./reports/
```

### Files Modified

| File | Changes |
|---|---|
| `src/aggregator.py` | New — report parsing, collection, aggregation, report writing |
| `src/prompts.py` | Added `AGGREGATED_REPORT_PROMPT` |
| `src/schema.py` | Added `AggregatedReportSummary` Pydantic model |
| `src/main.py` | Added `--aggregate`, `--aggregate-output` CLI flags, `datetime` import |

---

## Phase 18a: Interview Termination Safety Fixes

**Goal:** Fix the critical bug where interviews stop after 2 turns with the 3rd question crashing and no graceful end.

**Files:** `src/nodes.py`, `src/prompts.py`

**Status: PARTIAL — Root cause addressed in Phase 19**

### Root Causes Identified

1. **Structured output fallback defaulted to `route="end"`** — When the LLM's structured output parsing failed and the JSON fallback also failed, the code defaulted to `route="end"`, immediately terminating the interview.

2. **LLM call failure defaulted to interview end** — When the LLM call exhausted all retries, the fallback utterance ended the interview instead of continuing with a generic follow-up.

3. **Interviewer could unilaterally end before minimum turns** — The router's `next_step == "end"` check had no turn count guard, allowing the LLM to end the interview before sufficient data was collected.

4. **Evaluator created new topic names** — The evaluator prompt didn't include the target topic list, so the LLM created new topic names (e.g., "value_proposition" instead of "pricing"), causing coverage updates to be lost.

5. **Probe limit terminated instead of switching topics** — When `consecutive_probes` hit `MAX_CONSECUTIVE_PROBES` (default 2), the router routed to `generate_report`, ending the interview. This was the primary cause of 3-turn interviews.

### Fixes Applied

1. **Structured output fallback** — Changed default from `route="end"` to `route="listen_and_evaluate"` in both JSON fallback and full failure paths.

2. **LLM failure recovery** — Changed LLM retry exhaustion to return a generic follow-up question and continue the interview (`next_step="listen_and_evaluate"`) instead of ending.

3. **Minimum turns guard on interviewer end** — Added `MIN_TURNS_BEFORE_END` check to the `next_step == "end"` routing condition. Interviewer can only end after 3+ turns.

4. **Evaluator topic awareness** — Added `{target_topics_list}` to `EVALUATOR_SYSTEM_PROMPT` with explicit instruction to use exact topic names. Updated `listen_and_evaluate_node` to pass `target_topics` to the prompt.

5. **Phase 19: Probe limit fix** — The probe-limit-as-termination bug was fully addressed in Phase 19: increased `MAX_CONSECUTIVE_PROBES` default to 5, added `force_topic_switch_node` that resets the counter and picks a new topic, and added `_has_minimum_coverage` for graceful termination.

### Files Modified

| File | Changes |
|---|---|
| `src/nodes.py` | Fallback route="listen_and_evaluate", LLM failure recovery, MIN_TURNS_BEFORE_END guard in route_graph, target_topics_list in evaluator prompt |
| `src/prompts.py` | EVALUATOR_SYSTEM_PROMPT: added target_topics_list, explicit topic name matching instruction |

### Root Causes Identified

1. **Structured output fallback defaulted to `route="end"`** — When the LLM's structured output parsing failed and the JSON fallback also failed, the code defaulted to `route="end"`, immediately terminating the interview.

2. **LLM call failure defaulted to interview end** — When the LLM call exhausted all retries, the fallback utterance ended the interview instead of continuing with a generic follow-up.

3. **Interviewer could unilaterally end before minimum turns** — The router's `next_step == "end"` check had no turn count guard, allowing the LLM to end the interview before sufficient data was collected.

4. **Evaluator created new topic names** — The evaluator prompt didn't include the target topic list, so the LLM created new topic names (e.g., "value_proposition" instead of "pricing"), causing coverage updates to be lost.

### Fixes Applied

1. **Structured output fallback** — Changed default from `route="end"` to `route="listen_and_evaluate"` in both JSON fallback and full failure paths.

2. **LLM failure recovery** — Changed LLM retry exhaustion to return a generic follow-up question and continue the interview (`next_step="listen_and_evaluate"`) instead of ending.

3. **Minimum turns guard on interviewer end** — Added `MIN_TURNS_BEFORE_END` check to the `next_step == "end"` routing condition. Interviewer can only end after 3+ turns.

4. **Evaluator topic awareness** — Added `{target_topics_list}` to `EVALUATOR_SYSTEM_PROMPT` with explicit instruction to use exact topic names. Updated `listen_and_evaluate_node` to pass `target_topics` to the prompt.

### Files Modified

| File | Changes |
|---|---|
| `src/nodes.py` | Fallback route="listen_and_evaluate", LLM failure recovery, MIN_TURNS_BEFORE_END guard in route_graph, target_topics_list in evaluator prompt |
| `src/prompts.py` | EVALUATOR_SYSTEM_PROMPT: added target_topics_list, explicit topic name matching instruction |

---

## Phase 18b: Interview Closing Statement

**Goal:** Ensure the interviewer delivers a proper closing statement ("thank you, that concludes our interview") before the report is generated. Previously, the interview ended abruptly with the last utterance being a question.

**Files:** `src/reporter.py`, `src/nodes.py`, `src/graph.py`

**Status: COMPLETED**

### Problem

When `route_graph` returned `"generate_report"`, the graph jumped directly to `generate_report_node` which writes the report file. The user heard the interviewer's last question, then silence — no goodbye, no summary.

### Fix

1. Added `generate_closing_node()` in `src/reporter.py`:
   - Calls LLM to generate a brief, professional closing statement (2-3 sentences)
   - Thanks the participant, mentions covered topics, wishes them well
   - Falls back to hardcoded message if LLM is unavailable
   - Appends closing utterance to conversation history
2. Graph wiring in `src/nodes.py`:
   - `route_graph` now routes `"generate_report"` → `"generate_closing"`
   - Added `generate_closing` node + unconditional edge → `generate_report` → END
3. Crash recovery in `src/graph.py`:
   - On KeyboardInterrupt/exception, generates closing statement before report (mirrors normal flow)

### Flow

```
route_graph → generate_report
becomes:
route_graph → generate_closing (say goodbye) → generate_report (write file) → END
```

### Files Modified

| File | Changes |
|---|---|
| `src/reporter.py` | Added `generate_closing_node()` |
| `src/nodes.py` | Graph wiring: closing_node between route and report, closing import |
| `src/graph.py` | Crash recovery: closing statement before report on interrupt/crash |

---

## Phase 19: Interview Flow Robustness Fixes

**Goal:** Fix the critical bug where interviews stop after only 2-3 questions. The interviewee's brief but complete spoken answers trigger the evaluator's `probing_needed=True` flag, which increments the `consecutive_probes` counter. With `MAX_CONSECUTIVE_PROBES=2`, the router terminated the interview instead of continuing.

**Files:** `src/prompts.py`, `src/nodes.py`, `src/reporter.py`, `tests/test_graph.py`

**Status: COMPLETED**

### Root Causes

1. **`consecutive_probes` terminated instead of switching topics** — When the limit was hit, `route_graph()` returned `"generate_report"`, ending the interview. It should reset the counter and force a new topic.

2. **Evaluator flagged brief-but-complete answers as needing probing** — The prompt didn't clearly distinguish between "shallow" and "incomplete", so short spoken responses (1-2 sentences) triggered probing every turn.

3. **No coverage-before-end guarantee** — The interview could end with topics still `unaddressed`.

### Changes

1. **Enhanced evaluator prompt** (`src/prompts.py`): Added explicit "brief but complete" examples and a "when in doubt, don't probe" directive. The prompt now clearly distinguishes between responses that are complete but brief (e.g., "We use enterprise licensing.") vs. responses needing probing (e.g., "It depends.").

2. **Added `force_topic_switch_node`** (`src/nodes.py`): New node that resets `consecutive_probes` to 0 and picks a new topic via `_strategic_topic_selection`. When the probe limit is reached, the interview switches topics instead of ending.

3. **Increased `MAX_CONSECUTIVE_PROBES` default** from 2 to 5: Gives the evaluator more room to probe on topics that warrant it, while still providing a safety net.

4. **Added `_has_minimum_coverage()`** (`src/nodes.py`): Returns True if at least 2/3 of topics have been addressed. Integrated into `route_graph()` as a graceful termination condition — the interview ends when minimum coverage is met even if not all topics are fully covered.

5. **Enhanced closing statement** (`src/reporter.py`): `generate_closing_node` now mentions which topics were not fully explored in the closing utterance.

6. **Updated tests** (`tests/test_graph.py`): Added 13 new tests for `force_topic_switch_node`, `_has_minimum_coverage`, and new routing conditions. Total: 61 tests (up from 48).

### Files Modified

| File | Changes |
|---|---|
| `src/prompts.py` | Added "brief but complete" guidance to `EVALUATOR_SYSTEM_PROMPT` |
| `src/nodes.py` | Added `force_topic_switch_node`, `_has_minimum_coverage`; updated `route_graph` (probe limit → force_topic_switch, MAX_CONSECUTIVE_PROBES=5, graceful termination); wired `force_topic_switch` in `build_interview_graph` |
| `src/reporter.py` | Enhanced `generate_closing_node` to mention uncovered topics |
| `tests/test_graph.py` | Added 13 new tests for new logic |

---

## Phase 20: Configurable Topic Templates

**Goal:** Allow users to define custom interview structures with topic-specific question sets, probing strategies, and time allocations.

**Files:** `src/templates.py`, `src/main.py`, `src/prompts.py`

**Status: COMPLETED**

**What was done:**
1. Created `src/templates.py` with `TopicTemplate` and `InterviewTemplate` dataclasses
2. YAML template loader with PyYAML support and minimal fallback parser
3. `flat_topics_to_template()` — backward compatibility: flat topic lists wrapped as default templates
4. `interviewer_node` uses template sub-questions in topic details section (nodes.py:328-344)
5. `--template <path>` CLI flag in `main.py` (line 138-143)
6. Template loaded in main.py and passed to `_default_state()` → stored in `InterviewState._template`
7. Template topic details injected into interviewer prompt: description + suggested sub-questions
8. Backward compatible: flat topic list still works via `flat_topics_to_template()`

**Files Modified:**

| File | Changes |
|---|---|
| `src/templates.py` | New — TopicTemplate, InterviewTemplate, YAML loader, flat_topics_to_template |
| `src/prompts.py` | Added `{topic_details}` section to INTERVIEWER_SYSTEM_PROMPT |
| `src/schema.py` | Added `_template: Any` field to InterviewState |
| `src/nodes.py` | Template-aware topic details injection in interviewer_node |
| `src/main.py` | Added `--template` CLI flag, template loading logic |
| `src/graph.py` | Template passed through _default_state |

**Changes:**
1. Create `src/templates.py` — `InterviewTemplate` dataclass:
   ```python
   @dataclass
   class TopicTemplate:
       name: str
       description: str  # What this topic is about
       sub_questions: list[str]  # Suggested follow-up angles
       min_turns: int  # Minimum turns before considering covered
       priority: int  # 1 = highest
   ```
2. Template file format (YAML):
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
3. `interviewer_node` uses template sub-questions when generating utterances
4. `topic_coverage` evaluator uses `min_turns` per topic instead of global `MIN_TURNS_BEFORE_END`
5. `main.py` — Add `--template <path>` CLI flag
6. Backward compatible: flat topic list still works (uses default template)

### Files Modified

| File | Changes |
|---|---|
| `src/templates.py` | New — InterviewTemplate, TopicTemplate, YAML loader |
| `src/prompts.py` | Template-aware interviewer prompt variants |
| `src/schema.py` | Add `template` field to InterviewState |
| `src/main.py` | Add `--template` CLI flag |

---

## Phase 21: Topic Coverage Accuracy

**Goal:** Improve the evaluator's ability to correctly identify topic coverage from user responses, and make the interviewer topic-aware.

**Files:** `src/prompts.py`, `src/nodes.py`, `src/schema.py`

**Status: COMPLETED**

### What was done:
1. **Evaluator prompt includes target topics** — `{target_topics_list}` with explicit instruction to use exact names (prompts.py:67-75)
2. **Keyword matching fallback** — `_keyword_match_coverage()` word overlap (nodes.py:281-304)
3. **Interviewer topic awareness** — `{topics_to_explore}` + template `{topic_details}` (prompts.py:18-22, nodes.py:328-344)
4. **Coverage confidence scoring** — Added `topic_confidence` to `EvaluatorOutput`, `InterviewState`, merged in `listen_and_evaluate_node`
5. **Per-topic `min_turns`** — `_is_all_covered()` now checks template `min_turns` per topic when a template is present; falls back to global `MIN_TURNS_BEFORE_END` for flat topic lists

### Files Modified

| File | Changes |
|---|---|
| `src/prompts.py` | EVALUATOR_SYSTEM_PROMPT: added target_topics_list, explicit topic name matching |
| `src/nodes.py` | `_keyword_match_coverage()`, keyword fallback, topic details injection, per-topic `min_turns` in `_is_all_covered` |
| `src/schema.py` | Added `topic_confidence` field to InterviewState |
| `tests/test_graph.py` | Added 4 tests for per-topic `min_turns` behavior |

---

## Improvement Priority Matrix

| Phase | Category | Priority | Impact | Effort |
|---|---|---|---|---|
| **13a** | Error handling | HIGH | Debugging becomes possible | Low |
| **13b** | Retry logic | HIGH | Fragile under network issues → robust | Low |
| **13c** | Structured output diagnostics | HIGH | Quality degradation becomes visible | Low |
| **14a** | State checkpointing | HIGH | Interview data survives crashes | Medium |
| **14b** | Annotated state with reducers | MEDIUM | Prevents silent state corruption | Medium |
| **14c** | Actual time tracking | MEDIUM | Accurate reports and timing | Medium |
| ~~14a~~ | ~~State checkpointing~~ | ~~HIGH~~ | ~~Interview data survives crashes~~ | ~~Medium~~ |
| ~~14b~~ | ~~Annotated state with reducers~~ | ~~MEDIUM~~ | ~~Prevents silent state corruption~~ | ~~Medium~~ |
| ~~14c~~ | ~~Actual time tracking~~ | ~~MEDIUM~~ | ~~Accurate reports and timing~~ | ~~Medium~~ |
| ~~15a~~ | ~~Smart topic selection~~ | ~~MEDIUM~~ | ~~Better interview quality~~ | ~~Medium~~ |
| ~~15b~~ | ~~Structured probing~~ | ~~MEDIUM~~ | ~~Ensures shallow answers get follow-ups~~ | ~~Low~~ |
| ~~15c~~ | ~~Graduated urgency~~ | ~~LOW~~ | ~~Smoother interview pacing~~ | ~~Low~~ |
| ~~16a~~ | ~~VAD config consolidation~~ | ~~LOW~~ | ~~Cleaner code, fewer confusing defaults~~ | ~~Low~~ |
| ~~16b~~ | ~~LiveKit private API fix~~ | ~~MEDIUM~~ | ~~Prevents breaking changes on SDK update~~ | ~~Medium~~ |
| ~~16c~~ | ~~Temperature differentiation~~ | ~~LOW~~ | ~~Better output quality per node~~ | ~~Low~~ |
| ~~17a~~ | ~~Graph visualization~~ | ~~LOW~~ | ~~Developer debugging aid~~ | ~~Low~~ |
| ~~17b~~ | ~~Unit tests~~ | ~~MEDIUM~~ | ~~Regression prevention~~ | ~~Medium~~ |
| ~~17c~~ | ~~Structured logging~~ | ~~MEDIUM~~ | ~~Production-ready observability~~ | ~~Medium~~ |
| ~~17d~~ | ~~Critical bug fix (interview stops after 2 turns)~~ | ~~CRITICAL~~ | ~~Interviews now complete 3+ turns reliably~~ | ~~Medium~~ |
| ~~17e~~ | ~~VAD speech detection fix~~ | ~~CRITICAL~~ | ~~Speech now detected reliably in real rooms~~ | ~~Low~~ |
| ~~17f~~ | ~~"(no response)" evaluator handling~~ | ~~HIGH~~ | ~~Audio failures no longer trigger death spiral~~ | ~~Low~~ |
| **18a** | Multi-interview aggregation | HIGH | Cross-interview insights for market research | Medium |
| **18b** | Aggregated report generation | MEDIUM | Consolidated findings from multiple interviews | Medium |
| **18a-fix** | Interview termination safety | CRITICAL | Partial fix — probe-limit bug addressed in Phase 19 | Low |
| **18b** | Interview closing statement | HIGH | Interviewer now says goodbye before ending | Low |
| **19** | Interview flow robustness | CRITICAL | Interviews complete 5+ turns, cover all topics | Low |
| **20** | Configurable topic templates | LOW | User-defined interview structures | Low |
| **21** | Topic coverage accuracy | MEDIUM | Better evaluator precision for spoken responses | Medium |
| ~~22~~ | ~~LangGraph pipeline integration~~ | ~~MEDIUM~~ | ~~Full graph integration test with mock voice~~ | ~~Medium~~ |
| **23** | Closing statement + minimum coverage threshold | HIGH | Closing now spoken; premature end prevented | Low |
| **35a** | Web backend & transport layer | HIGH | REST API + WebSocket state streaming for dashboard | Medium |
| **36** | Respondent "Focus Mode" + all fixes | CRITICAL | Full web interview flow: device selection, TTS playback, mic capture, STT transcription | Low |
| **36fix4** | TTS audio stuck loop fix | CRITICAL | `_monitor_tts_queue` QueueEmpty crash + event race condition + WS draining bug | Low |
| **36fix5** | TTS backend fallback | CRITICAL | `aivoice_engine` import fails → TTS returns None → interview hangs | Low |
| **36fix6** | TTS subprocess event loop blocking | CRITICAL (documented but not applied) | `asyncio.to_thread()` claim was wrong — subprocess I/O is already async | Low |
| **36fix7** | TTS helper CLI argument parsing | CRITICAL | `--text` flag not parsed → TTS synthesizes literal `"--text"` → empty output | Low |
| **36fix8** | STT practical endpointing | CRITICAL | Per-frame transcription → Whisper gets 16KB fragments → always empty. Fixed: buffer frames, 1.5s silence flush + 15s hard timeout + 600KB buffer cap + `expect_tts` signal on flush | Low |
| **36fix9** | STT whisper-cli flag mismatch | CRITICAL | whisper-cli 1.9.1 doesn't support `-ofmt text` flag — causes error → help text printed to stdout → empty transcript. Fixed: removed `-ofmt`, use `-otxt` which writes transcript to stdout; strip timestamps from output. Also: `-of` appends `.txt` causing double extension. | Low |
| **36fix2** | Audio selection + interview readiness | CRITICAL | Added microphone/speaker device selection, agent readiness polling, waiting state, connection status feedback, greeting broadcast | Low |

---

## Phase 36fix2: Audio Selection + Interview Readiness

**Goal:** Fix the two critical issues preventing the interview from working:
1. No audio device selection — respondents had no way to choose or verify their microphone/speaker
2. Interview not starting — no feedback that the agent was ready, no waiting state, greeting played before respondent joined

**Files:** `frontend/src/pages/RespondentView.tsx`, `src/api/livekit_agent.py`

**Status: COMPLETED**

### Problem 1: No Audio Device Selection

**Root cause:** `RespondentView` used `<LiveKitRoom>` which handles mic permissions automatically, but provided no UI for device selection. Respondents couldn't verify which microphone was active or switch to a different one.

**Fix:** Added `DeviceSelector` component using LiveKit's `useMediaDeviceSelect` hook:
- Microphone selector (`audioinput` kind) with `requestPermissions: true`
- Speaker selector (`audiooutput` kind)
- Renders as dropdowns fixed in the top-right corner of the screen
- Devices populated via `navigator.mediaDevices.enumerateDevices()` (triggers permission prompt on first use)

### Problem 2: Interview Not Starting

**Root cause:** The agent played the greeting immediately after connecting to the LiveKit room, potentially before the respondent had joined. There was also no "ready" signal — the frontend showed the LiveKit room regardless of whether the agent was running. If the agent wasn't started, the respondent saw a blank page with no explanation.

**Fixes:**

1. **Agent waits for respondent before greeting** (`livekit_agent.py`):
   - After connecting to LiveKit and publishing the TTS track, the agent polls for the respondent participant (`respondent-{interview_id}`) in `room.remote_participants`
   - Waits up to 30 seconds (1-second intervals)
   - If respondent doesn't join, logs a warning and proceeds anyway (graceful degradation)

2. **Agent broadcasts state after greeting** (`livekit_agent.py`):
   - After playing the greeting, the agent broadcasts a state snapshot via `broadcaster.broadcast_state()`
   - This snapshot includes the greeting text in `last_interviewer_utterance` and `conversation_history`
   - The frontend's `useResearcherWS` hook receives this snapshot and sets `agentReady = true`

3. **Frontend agent readiness polling** (`RespondentView.tsx`):
   - Polls `GET /api/interviews/{id}` every 2 seconds to check if the interview status is "running"
   - Also detects readiness via WebSocket state snapshot (faster path)
   - Stops polling once agent is confirmed ready (max 30 checks / 60 seconds)

4. **Waiting state UI** (`RespondentView.tsx`):
   - Shows "Connecting to interview..." while LiveKit is not yet connected
   - Shows "Waiting for interviewer..." once LiveKit is connected but agent hasn't confirmed readiness
   - Displays connection issue diagnostics (token fetch failure, WebSocket errors, LiveKit connection status)
   - "Retry Audio" button to force re-request of microphone permissions

5. **TTS duration-based wait** (`livekit_agent.py`):
   - Replaced fixed `asyncio.sleep(1.0)` with dynamic wait based on TTS audio length
   - `estimated_secs = max(1.0, len(tts_audio) / 16000 / 2)` — accounts for actual audio duration
   - Ensures the greeting finishes playing before the main loop begins listening

### Files Modified

| File | Changes |
|---|---|
| `frontend/src/pages/RespondentView.tsx` | Added `DeviceSelector`, agent readiness polling, waiting state, connection diagnostics, `Retry Audio` button, `useConnectionState`/`useMediaDeviceSelect` imports |
| `src/api/livekit_agent.py` | Added respondent join wait loop (30s), greeting state broadcast, dynamic TTS wait duration, `get_event_loop().time()` → `get_running_loop().time()` fix |

---

## Phase 22: LangGraph Pipeline Integration

**Goal:** Fix the mock interview test where `turn_count` stays at 1 and coverage is never updated. The issue is that manually calling nodes in a loop bypasses LangGraph's reducer system.

**Files:** `src/graph.py`, `tests/`

**Status: COMPLETED**

**What was done:**
1. Created `tests/test_interview_flow.py` with 6 integration tests using the compiled graph via `app.ainvoke()`
2. Verified all LangGraph reducers fire correctly:
   - `turn_count` accumulates across turns (additive reducer)
   - `topic_coverage` merges via `_merge_topic_coverage` (never downgrades)
   - `conversation_history` uses `add_messages` reducer (persists all messages)
   - `topic_confidence` accumulates across turns (dict merge)
   - `topic_turn_counts` accumulates per-topic (dict merge)
3. Added mock voice integration test simulating a 3-turn interview with:
   - Pre-programmed mock responses via `MockVoiceInterface._mock_response`
   - Mock LLM responses via `unittest.mock.patch("src.nodes._build_llm")`
   - Verification of turn_count, coverage, history, confidence, and per-topic turns
4. Verified checkpoint persistence — checkpoints retain final state after interview completion
5. All 84 tests pass (6 new integration + 78 existing)

### Files Modified

| File | Changes |
|---|---|
| `tests/test_interview_flow.py` | New — 6 integration tests exercising compiled graph with mock voice |
| `tests/test_graph.py` | Updated `_has_minimum_coverage` tests for 3/4 threshold; added `test_two_thirds_addressed_returns_false` and `test_routes_generate_report_on_minimum_coverage_below_threshold` |

---

## Phase 23: Closing Statement + Minimum Coverage Threshold

**Goal:** Fix the real interview output where:
1. The closing statement was generated but never spoken to the user
2. A missed second response caused premature interview end (2/3 coverage triggered `_has_minimum_coverage`)

**Status: COMPLETED**

**What was done:**
1. **Closing statement now spoken:** `generate_closing_node` is now `async def` and calls `await voice.speak_async(closing_text)` before returning. Crash recovery in `graph.py` updated to `await generate_closing_node()` (wrapped in try/except since voice is already closed).
2. **Increased minimum coverage threshold:** Changed `_has_minimum_coverage` from 2/3 to 3/4 using ceiling division. For 3 topics, this means all 3 must be addressed before ending via this path (ceil(3 * 3/4) = 3, not 2). For 4 topics, 3/4 = 75% required.
3. **Updated tests:** Added `test_two_thirds_addressed_returns_false`, `test_three_quarters_addressed_returns_true`, and `test_routes_generate_report_on_minimum_coverage_below_threshold`. Updated existing tests to reflect new threshold.

### Files Modified

| File | Changes |
|---|---|
| `src/reporter.py` | `generate_closing_node` now async; calls `await voice.speak_async(closing_text)` |
| `src/graph.py` | Crash recovery now `await generate_closing_node()` with try/except |
| `src/nodes.py` | `_has_minimum_coverage` threshold: 2/3 → 3/4 with ceiling division |
| `tests/test_graph.py` | Updated `_has_minimum_coverage` tests for 3/4 threshold |

---

## Phase 24: Context Window Management — Sliding Window + Summarization

**Goal:** Prevent context overflow and improve LLM attention quality during long interviews by replacing the flat `_history_to_text()` approach with a sliding window and optional summary digest.

**Opportunity Detected:**

Across **Phase 3** (LangGraph Nodes & Routing Logic) and **Phase 17** (Testing & Observability), the `_history_to_text()` function flattens the entire conversation history into a single `HumanMessage`. This works for short interviews (3-5 turns) but degrades rapidly as the interview grows:

- **Phase 3** introduced `_history_to_text()` as a Jinja template workaround for the LM Studio model. It was never designed for unbounded growth.
- **Phase 17** confirmed the graph works with 84 tests, but all tests use mock voice with short transcripts. No test exercises 10+ turns.
- At 15+ turns, the flattened history can exceed 4000 tokens. The LLM's attention is diluted across old turns, causing it to forget recently discussed topics and produce less relevant follow-ups.
- The model has no structural signal about conversation flow — it sees a wall of text with `[HUMAN]:` and `[AI]:` prefixes but no topic boundaries or turn grouping.

**Recommendation:**

1. **Sliding window injection** — Keep full history in `InterviewState.conversation_history` (for the report), but only inject the last N turns (default: 6) into the interviewer prompt. Older context is summarized into a "Previously Covered" digest (2-3 sentences per topic).
2. **Periodic summarization** — Every 8 turns, call a lightweight LLM summarize step that condenses the oldest 6 turns into a topic-level summary. Store as `conversation_summary: str` in state.
3. **Structured history injection** — Instead of flat `[HUMAN]: ... [AI]: ...`, inject grouped turns:
   ```
   Turn 12 (pricing):
     Interviewer: "How do you structure your software budget?"
     Interviewee: "We use a per-seat license model..."
   Turn 13 (pricing):
     Interviewer: "How satisfied are you with that model?"
     Interviewee: "Mostly, but the cost is rising..."
   ```
4. **Configurable window size** — `CONTEXT_WINDOW_TURNS` env var (default 6), tunable per deployment.

**Files:** `src/nodes.py` (`_build_history_context()`), `src/prompts.py` (new section template), `src/schema.py` (add `conversation_summary` field)

**Priority:** HIGH — directly impacts interview quality beyond 5 turns.

**Status: DONE**

**What was done:**

1. Added `conversation_summary: str` field to `InterviewState` in `schema.py` (no reducer — replaced outright by summarization).
2. Added `_build_history_context()` helper in `nodes.py` that:
   - Filters dialogue messages (Human/AI) from full history (skips SystemMessage).
   - Keeps only the last `window_size * 2` messages (sliding window of N turns).
   - Formats recent turns as `Turn N: Interviewer/Interviewee: text`.
   - Includes a "Previously Covered Topics" section with the running summary when available.
   - Uses `HISTORY_CONTEXT_TEMPLATE` from `prompts.py`.
3. Added `_periodic_summarization()` async helper in `nodes.py` that:
   - Triggers when `len(history) > 2 * window_size` (i.e., there are messages outside the window to condense).
   - Extracts the oldest window-sized chunk of dialogue.
   - Calls the LLM (report temperature: 0.3) with `SUMMARIZATION_PROMPT` to produce a 2-3 sentence per-topic digest.
   - Returns the summary string; stores it in `conversation_summary` state field.
   - Gracefully handles LLM failures (non-critical, interview continues).
4. Updated `interviewer_node` to use `_build_history_context()` instead of `_history_to_text()`.
5. Updated `listen_and_evaluate_node` to call `_periodic_summarization()` after each response evaluation.
6. Removed `_URGENCY_INSTRUCTIONS` dict from `prompts.py` (duplicate — logic lives in `nodes._urgency_instruction()`).
7. Added `HISTORY_CONTEXT_TEMPLATE` and `SUMMARIZATION_PROMPT` to `prompts.py`.
8. Added `conversation_summary: ""` to initial state in `graph.py`.
9. Added 6 unit tests for `_build_history_context()` covering: empty history, single turn, window size enforcement, summary inclusion, SystemMessage filtering, and combined summary+window behavior.

**Files Modified**

| File | Changes |
|---|---|
| `src/schema.py` | Added `conversation_summary: str` field to `InterviewState` |
| `src/nodes.py` | Added `_build_history_context()` sliding window helper, `_periodic_summarization()` async helper; updated `interviewer_node` to use new context builder; updated `listen_and_evaluate_node` to call periodic summarization |
| `src/prompts.py` | Added `HISTORY_CONTEXT_TEMPLATE`, `SUMMARIZATION_PROMPT`; removed duplicate `_URGENCY_INSTRUCTIONS` dict |
| `src/graph.py` | Added `conversation_summary: ""` to `_default_state()` initial state |
| `tests/test_graph.py` | Added `conversation_summary` to `_make_state()`; added `TestBuildHistoryContext` class with 6 tests |

---

## Phase 25: Voice-First Stop Command

**Goal:** Allow the interviewee to end the interview by speaking a voice command ("stop interview", "end session") instead of reaching for the keyboard.

**Status: COMPLETED**

**What was done:**
1. Added `_STOP_COMMANDS`, `_CONFIRMATION_RESPONSES`, `_CONTINUE_RESPONSES` frozensets to `VoiceInterface` ABC (base class) — shared by all implementations.
2. Added `_is_stop_command()`, `_is_confirmation_response()`, `_is_continue_response()` helper methods to `VoiceInterface` ABC.
3. `AIVoiceInterface.listen_and_transcribe_async()` — checks transcript against stop commands; if matched, calls `_handle_voice_stop_confirmation()`.
4. `AIVoiceInterface._handle_voice_stop_confirmation()` — plays `CONFIRMATION_PROMPT`, listens for response, calls `stop_interview()` on confirmation, continues on "continue"/"no".
5. `LiveKitVoiceInterface.listen_and_transcribe_async()` — same stop command detection and confirmation flow.
6. `LiveKitVoiceInterface._handle_voice_stop_confirmation()` — same confirmation logic as AIVoiceInterface.
7. `MockVoiceInterface` — inherits Phase 25 methods from `VoiceInterface` ABC (no-op for mock mode).
8. `src/prompts.py` — added `STOP_COMMANDS` frozenset and `CONFIRMATION_PROMPT` template.
9. Fixed `_is_stop_command()` substring matching — only multi-word commands use substring matching to avoid false positives (e.g., "stop" matching inside "depends").
10. Fixed test bug — `TestVoiceStopCommand` was instantiating abstract `VoiceInterface`; changed to `MockVoiceInterface`.

**Files Modified:**

| File | Changes |
|---|---|
| `src/voice_interface.py` | Added `_STOP_COMMANDS`, `_CONFIRMATION_RESPONSES`, `_CONTINUE_RESPONSES` to `VoiceInterface` ABC; added `_is_stop_command()`, `_is_confirmation_response()`, `_is_continue_response()` methods; added `_handle_voice_stop_confirmation()` to `AIVoiceInterface` and `LiveKitVoiceInterface`; wired stop command detection in `listen_and_transcribe_async()` of both interfaces; fixed substring matching to avoid false positives |
| `src/prompts.py` | Added `STOP_COMMANDS` frozenset and `CONFIRMATION_PROMPT` template |
| `tests/test_voice_interface.py` | Fixed `TestVoiceStopCommand.setUp` to use `MockVoiceInterface` instead of abstract `VoiceInterface` |

---

## Phase 26: JSON Report Export

**Goal:** Export interview findings in machine-readable JSON format alongside the human-readable `.md` report, enabling downstream analysis and aggregation pipeline integration.

**Opportunity Detected:**

Across **Phase 7** (Report Generation) and **Phase 18** (Multi-Interview Aggregation):
- **Phase 7** creates a well-structured `.md` report with executive summary, topic findings, key quotes, and transcript. However, the report is purely human-readable Markdown.
- **Phase 18**'s `_parse_report_to_summary()` uses regex/Markdown-based parsing to extract structured data from `.md` files. This is fragile: any change to the report format breaks the parser silently.
- The aggregation pipeline (`generate_aggregated_report()`) needs structured data (topic coverage rates, confidence scores, key quotes with sources) but must re-parse Markdown to get it.
- There is no programmatic way to compare reports, feed them into dashboards, or run statistical analysis across interviews.

**Recommendation:**

1. **Dual-format export** — `generate_report_node` writes both `.md` (human-readable) and `.json` (machine-readable) files. The JSON file contains the `ReportSummary` Pydantic model serialized directly.
2. **Structured JSON schema** — The JSON file includes: `executive_summary`, `topic_findings` (dict), `key_quotes` (list), `unanswered_questions` (list), `confidence_level`, `topic_coverage` (from state), `turn_count`, `time_elapsed_mins`, `conversation_summary` (from Phase 24).
3. **CLI flag** — `--report-format json` outputs JSON only (no `.md`). Default remains `.md`-only for backward compatibility. `--report-format both` writes both files.
4. **Aggregator update** — `_collect_interviews()` in `src/aggregator.py` prefers `.json` files for parsing, falls back to `.md` parsing for legacy reports.

**Files:** `src/reporter.py` (`_write_json_report()`, dual-format in `generate_report_node`), `src/aggregator.py` (JSON-first parsing), `src/main.py` (`--report-format` flag), `src/schema.py` (add `report_json()` helper method to `ReportSummary`)

**Priority:** HIGH — eliminates the fragile Markdown parser in Phase 18 and enables all downstream analysis.

**Status: COMPLETED**

**What was done:**
1. Added `to_dict()` method to `ReportSummary` Pydantic model in `src/schema.py` — serializes to a plain dict for JSON export.
2. Added `_write_json_report()` function in `src/reporter.py` — writes a structured JSON file containing `report_metadata` (date, topics, duration, turns, confidence), `topic_coverage`, `conversation_summary`, and all `ReportSummary` fields.
3. Converted `generate_report_node` to accept `report_format: Literal["md", "json", "both"]` parameter (default: `"md"` for backward compatibility). Writes the requested format(s) to disk.
4. Added `--report-format` CLI flag in `src/main.py` — choices: `md` (default), `json`, `both`. Passed through to `run_interview_async()` → `generate_report_node()`.
5. Updated `run_interview_async()` in `src/graph.py` to accept and pass `report_format` to `generate_report_node()`. Crash recovery path also respects the format flag.
6. Added `_parse_json_report_to_summary()` in `src/aggregator.py` — parses `.json` reports directly into `InterviewSummary` without regex.
7. Updated `_collect_interviews()` to prefer `.json` files (Phase 26 export), fall back to `.md` parsing for legacy reports. Deduplicates by base filename to avoid collecting both formats of the same interview.

**Files Modified:**

| File | Changes |
|---|---|
| `src/schema.py` | Added `to_dict()` method to `ReportSummary` |
| `src/reporter.py` | Added `_write_json_report()`, converted `generate_report_node` to dual-format with `report_format` param |
| `src/graph.py` | Added `report_format` param to `run_interview_async`, passed to `generate_report_node` in normal and crash paths |
| `src/main.py` | Added `--report-format` CLI flag (md/json/both) |
| `src/aggregator.py` | Added `_parse_json_report_to_summary()`, updated `_collect_interviews()` to prefer JSON, deduplicate by base name |

---

## Phase 27: Per-User VAD Calibration

**Goal:** Adapt the VAD speech detection threshold to each interviewee's voice level at the start of the interview, replacing the fixed `speech_threshold=0.015` with a personalized calibration.

**Opportunity Detected:**

Across **Phase 8** (Interview Flow Enhancements), **Phase 9** (LiveKit Agent), **Phase 11** (VAD Endpointing Fix), and **Phase 17e** (VAD Speech Detection Fix):
- **Phase 11** introduced a fixed `speech_threshold=0.015` after the noise-margin approach proved unreliable. This was the correct direction but a fixed threshold has limitations.
- **Phase 17e** confirmed the fixed threshold "reliably catches speech regardless of room conditions" — but normal speech RMS is ~0.05-0.3. A soft speaker at 0.01 RMS would be at 67% of threshold, causing missed words and premature cutoffs.
- **Phase 8** added `VOICE_SPEECH_THRESHOLD` as an env var, but this puts the burden on the user to diagnose and tune it. Most users won't know their speech RMS.
- The RMS-based VAD in `AIVoiceInterface` measures amplitude, not speech content. It cannot distinguish between a soft "yes" and background noise at similar amplitude levels.

**Recommendation:**

1. **Calibration phase** — At interview start, play a calibration tone (1 second of silence with a visual indicator: "Please speak at your normal volume..."). Record 5 seconds of the user's speech.
2. **RMS measurement** — Compute the RMS of the calibration recording. Set `speech_threshold = user_rms * 0.3` (30% below average speech level catches most words while filtering noise).
3. **Clamped range** — Clamp the calibrated threshold to `[0.005, 0.05]` to prevent extreme values. Log the calibrated value for diagnostics.
4. **Env var override** — `VOICE_SPEECH_THRESHOLD` still works as an override (takes precedence over calibration).
5. **LiveKit path** — The `LiveKitVoiceInterface` uses Silero VAD (neural) which does not need calibration. Document that calibration applies only to `AIVoiceInterface`.

**Files:** `src/voice_interface.py` (`_calibrate_speech_threshold()` in `AIVoiceInterface.__init__`), `src/main.py` (calibration status in startup diagnostic), `src/prompts.py` (calibration instruction text)

**Priority:** HIGH — directly reduces STT failure rate for soft speakers and improves overall interview completion rate.

**Status: COMPLETE**

**What was done:**

1. Added `calibrated: bool = False` field to `VADConfig` dataclass to track calibration status.
2. Added `_speech_threshold` instance attribute to `AIVoiceInterface` that overrides `vad_config.speech_threshold` when calibrated.
3. Added `_effective_threshold()` method that returns the calibrated threshold (if available) or falls back to the configured value.
4. Added `_calibrate_speech_threshold()` method to `AIVoiceInterface` that:
   - Skips if `VOICE_SKIP_CALIBRATION=1` or `VOICE_SPEECH_THRESHOLD` env var is set
   - Plays a calibration prompt via TTS asking the user to speak naturally
   - Records 5 seconds of audio using VAD-based recording
   - Computes RMS of the recording and sets threshold = RMS × 0.3
   - Clamps to [0.005, 0.05] range
   - Logs the calibrated value and user RMS for diagnostics
5. Updated `_do_record()` to use `_effective_threshold()` instead of `vad_config.speech_threshold` directly.
6. Added `calibrate()` method to `VoiceInterface` ABC (no-op default) with implementations in all three subclasses:
   - `AIVoiceInterface`: runs the full calibration routine
   - `MockVoiceInterface`: no-op, returns None
   - `LiveKitVoiceInterface`: no-op with explanation (uses Silero neural VAD)
7. Integrated calibration into `run_interview_async()` in `graph.py` — called after `get_voice_interface()` but before the interview loop starts.
8. Added `--no-calibration` CLI flag and `VOICE_SKIP_CALIBRATION` env var for skipping calibration.
9. Updated startup diagnostics in `main.py` to show VAD type per voice interface (Silero neural for LiveKit, RMS-based with calibration note for AI, not applicable for mock).
10. Added `CALIBRATION_PROMPT` to `prompts.py` with natural speech instruction text.
11. Added 5 unit tests for calibration: VADConfig field, mock no-op, skip env var, env override, and calibrated flag.

**Files Modified:**

| File | Changes |
|---|---|
| `src/voice_interface.py` | Added `calibrated` field to `VADConfig`; added `_speech_threshold`, `_effective_threshold()`, `_calibrate_speech_threshold()` to `AIVoiceInterface`; added `calibrate()` to `VoiceInterface` ABC, `MockVoiceInterface`, and `LiveKitVoiceInterface`; updated `_do_record()` to use calibrated threshold |
| `src/graph.py` | Added `voice.calibrate()` call in `run_interview_async()` before interview loop |
| `src/main.py` | Added `--no-calibration` CLI flag; added `VOICE_SKIP_CALIBRATION` env var wiring; updated startup diagnostics to show VAD type per interface |
| `src/prompts.py` | Added `CALIBRATION_PROMPT` string |
| `tests/test_voice_interface.py` | Added `TestVADCalibration` class with 5 tests |

---

## Phase 28: SQLite Checkpoint Persistence

**Goal:** Replace in-memory-only `MemorySaver` with disk-backed `SqliteSaver` for true crash recovery across process restarts and system reboots.

**Opportunity Detected:**

Across **Phase 14** (State Management & Persistence) and **Phase 17** (Testing & Observability):
- **Phase 14** introduced `MemorySaver` checkpointer and `--resume` CLI flag. The plan explicitly mentioned `SqliteSaver` as a future option but only implemented `MemorySaver`.
- `MemorySaver` stores checkpoints in RAM. If the process crashes, the laptop closes, or the power goes out, all checkpoint data is lost. The `--resume` flag only works within the same process lifetime.
- **Phase 17** added `--resume <thread_id>` to the CLI, but it's useless after a crash because the checkpoint no longer exists in memory.
- Long interviews (15+ turns, 15+ minutes) are at highest risk. A user completing a 20-minute interview loses all 20 turns if the process crashes in the last minute.

**Recommendation:**

1. **Conditional checkpointer** — `_build_checkpointer()` in `src/graph.py` accepts a `checkpoint_db` parameter. If set, uses `SqliteSaver(checkpoint_db)`; otherwise uses `MemorySaver()`.
2. **CLI flag** — `--checkpoint-db <path>` in `src/main.py`. Default: `None` (uses `MemorySaver`). When set, enables disk-backed persistence.
3. **Auto-cleanup** — On clean interview exit, optionally archive the checkpoint to a thread-specific file and clear the DB to prevent unbounded growth.
4. **Migration path** — Existing `--resume` usage continues to work with `MemorySaver`. New users with `--checkpoint-db` get crash recovery across restarts.
5. **Package dependency** — Add `langgraph-checkpoint-sqlite` to `requirements.txt` (optional dependency, only installed when `--checkpoint-db` is used).

**Files:** `src/graph.py` (`_build_checkpointer()` extended), `src/main.py` (`--checkpoint-db` flag), `requirements.txt` (add `langgraph-checkpoint-sqlite`)

**Priority:** MEDIUM — critical for production reliability, less urgent for development/testing.

---

## Phase 29: Interview Transition Phrases

**Goal:** Improve interview fluency by injecting natural transition phrases between topics, replacing the current abrupt topic switching.

**Status: DONE**

**What was done:**
- Added `TRANSITION_TEMPLATES` list (7 natural transition phrases) and `TRANSITION_HINT_TEMPLATE` to `src/prompts.py`
- Added `previous_topic: str | None` field to `InterviewState` in `src/schema.py`
- Added `_build_transition_hint()` helper in `src/nodes.py` that returns a transition hint when the current topic differs from the previous topic and urgency is not "urgent"/"wrap-up"
- Wired transition hint into `interviewer_node` — injected into the user message for non-opening turns
- Updated `interviewer_node` return value to track `previous_topic`
- Added `conversation_summary` and `previous_topic` to test base state in `tests/test_interview_flow.py`

**Files Modified:**

| File | Changes |
|---|---|
| `src/prompts.py` | Added `TRANSITION_TEMPLATES` list and `TRANSITION_HINT_TEMPLATE` |
| `src/schema.py` | Added `previous_topic` field to `InterviewState` |
| `src/nodes.py` | Added `_build_transition_hint()`, wired hint into `interviewer_node`, added `previous_topic` to return value |
| `tests/test_interview_flow.py` | Added `conversation_summary` and `previous_topic` to `_make_base_state()` |

**Priority:** MEDIUM — significantly improves perceived interview quality and naturalness.

---

## Phase 30: Warm-Up Opening Question

**Goal:** Replace the single opening question with a two-phase opening: a warm-up question (role/context) followed by the first research topic question.

**Opportunity Detected:**

Across **Phase 3** (LangGraph Nodes & Routing Logic) and **Phase 20** (Configurable Topic Templates):
- **Phase 3**'s `OPENING_PROMPT` instructs the interviewer to "introduce yourself briefly, explain the purpose of the interview, and ask the respondent their first open-ended question about one of the topics." This combines introduction, purpose, and the first research question in one utterance.
- The interviewee is expected to immediately dive into substantive research topics without any warm-up. This creates a jarring experience — the first thing they hear from the interviewer is a potentially complex research question.
- **Phase 20**'s template system has no concept of opening strategy. The first topic is picked by `_strategic_topic_selection()` based on priority, but priority topics may be complex (e.g., "pricing sensitivity") and inappropriate as an opening question.

**Recommendation:**

1. **Two-phase opening** — Modify `interviewer_node` to detect the opening turn and generate two utterances:
   - **Phase 1 (warm-up):** "Before we begin, could you briefly tell me about your role and how long you've been involved in [domain]?"
   - **Phase 2 (first topic):** The first research question from the selected topic.
2. **Warm-up template** — Add `WARMUP_QUESTION` template in `src/prompts.py` with a `{domain}` placeholder. Derive domain from the first topic (e.g., "pricing sensitivity" → "pricing and purchasing decisions").
3. **Configurable warm-up** — `--no-warmup` CLI flag skips the warm-up phase for experienced respondents or time-constrained interviews.
4. **State tracking** — Add `opening_phase: Literal["warmup", "topic", "ongoing"]` to `InterviewState` to control opening behavior.

**Files:** `src/nodes.py` (`interviewer_node` opening phase logic), `src/prompts.py` (`WARMUP_QUESTION` template), `src/schema.py` (add `opening_phase` field), `src/main.py` (`--no-warmup` flag)

**Priority:** LOW-MEDIUM — improves user experience but doesn't affect data quality.

---

## Phase 31: Nuanced Completeness Scoring

**Goal:** Replace the binary `response_complete`/`response_incomplete` flag with a continuous completeness score (0-100) that provides graded guidance to the interviewer.

**Opportunity Detected:**

Across **Phase 12** (Improve Coverage Evaluator for Truncated Responses) and **Phase 17d** (Critical Bug Fix — Interview Stops After 2 Turns):
- **Phase 12** introduced `response_complete: bool` and `incompleteness_reason` in the `EvaluatorOutput` model. The evaluator flags responses as truncated based on duration (< 3s), word count (< 5), terminal punctuation, and filler words.
- **Phase 17d** made the evaluator more lenient: "Only flag as truncated when clearly cut off (mid-sentence with ellipsis, < 1s duration, empty)." This fixed the death spiral but swung too far the other way — a response of "Yes, I agree." is marked "complete" even though it provides zero research value.
- The binary flag creates a cliff edge: a 2.9-second response is "incomplete" but a 3.1-second response is "complete", even if both are equally uninformative.
- The interviewer has no guidance on *how* complete a response was. It should probe gently on a 40% complete response but move on from a 90% complete response.

**Recommendation:**

1. **Completeness score** — Add `completeness_score: float` (0-100) to `EvaluatorOutput`. Scoring dimensions:
   - Duration (0-25): < 1s = 0, 1-3s = 10, 3-5s = 20, 5-10s = 25, > 10s = 25
   - Word count (0-25): < 3 = 0, 3-5 = 10, 6-10 = 20, 10+ = 25
   - Semantic richness (0-25): noun/verb ratio, presence of specific entities vs. vague terms
   - Topical relevance (0-25): keyword/semantic overlap with the asked topic
2. **Graded probing instruction** — Map scores to probing guidance:
   - 0-30: "Response was very thin. Probe directly: 'Could you elaborate on that?'"
   - 31-60: "Response was partial. Gentle probe: 'Interesting — can you tell me more about...'"
   - 61-80: "Response was adequate. Optional probe if time permits."
   - 81-100: "Response was substantive. Move to next topic."
3. **Coverage decision** — Keep `response_complete` for backward compatibility but derive it from `completeness_score >= 30`. Use the score for probing intensity.
4. **Report integration** — Include average completeness score in the report summary as a data quality indicator.

**Files:** `src/schema.py` (add `completeness_score` to `EvaluatorOutput`), `src/prompts.py` (completeness scoring instructions in `EVALUATOR_SYSTEM_PROMPT`), `src/nodes.py` (score-based probing instruction injection)

**Priority:** MEDIUM — improves probing quality and prevents both over-probing and under-probing.

**Status: COMPLETED**

**What was done:**
1. Added `completeness_score: float` (0-100, default 100.0) to `EvaluatorOutput` in `src/schema.py` with Pydantic `ge=0.0, le=100.0` validation.
2. Added `completeness_score: float` field to `InterviewState` for observability across turns.
3. Rewrote `EVALUATOR_SYSTEM_PROMPT` in `src/prompts.py` with detailed completeness scoring instructions:
   - Four scoring dimensions: duration (0-25), word count (0-25), semantic richness (0-25), topical relevance (0-25)
   - Score-to-probing mapping: 0-30 (very thin), 31-60 (partial), 61-80 (adequate), 81-100 (substantive)
   - Derive `response_complete` from `completeness_score >= 30`
   - Examples for brief-but-complete vs. probe-needed responses
4. Updated `listen_and_evaluate_node` in `src/nodes.py`:
   - Extracts `completeness_score` from both structured output and JSON fallback paths
   - Derives `response_complete` from score when not explicitly set (score >= 30 → complete)
   - Creates graded probing instructions based on score ranges
   - Returns `completeness_score` in state for observability
5. Added `completeness_score: 0.0` to `_default_state()` in `src/graph.py`.
6. Added 7 new unit tests for `completeness_score` in `tests/test_evaluator.py`.
7. Added `completeness_score` to `_make_state()` and `_make_base_state()` in test files.
8. Fixed pre-existing test isolation bug: `TestVoiceStopCommandInNode.tearDown` was setting the stop event instead of clearing it, causing subsequent tests to see `is_stop_requested() == True`.

### Files Modified

| File | Changes |
|---|---|
| `src/schema.py` | Added `completeness_score: float` to `EvaluatorOutput` (ge/le 0-100) and `InterviewState` |
| `src/prompts.py` | Added completeness scoring dimensions and probing guidance to `EVALUATOR_SYSTEM_PROMPT` |
| `src/nodes.py` | Extract completeness_score from evaluator output, derive response_complete from score, create graded probing instructions |
| `src/graph.py` | Added `completeness_score: 0.0` to `_default_state()` |
| `tests/test_evaluator.py` | Added 7 tests for completeness_score field |
| `tests/test_graph.py` | Added `completeness_score` to `_make_state()`, fixed `tearDown` test isolation bug |
| `tests/test_interview_flow.py` | Added `completeness_score` to `_make_base_state()` |

---

## Phase 32: Async Retry Logic

**Goal:** Convert `_retry_invoke()` from blocking `time.sleep()` to async `asyncio.sleep()` to keep the event loop responsive during LLM retries.

**Opportunity Detected:**

Across **Phase 13** (Error Handling & Reliability) and **Phase 6b** (Async LangGraph Nodes):
- **Phase 13** added `_retry_invoke()` with `time.sleep(delay)` for exponential backoff. This is correct for synchronous code but blocks the entire event loop in async contexts.
- **Phase 6b** converted `interviewer_node` and `listen_and_evaluate_node` to `async def`. When `_retry_invoke` is called from these async nodes, `time.sleep()` blocks the asyncio event loop.
- During a retry (which can last up to 30 + 45 + 67.5 = ~143 seconds with 3 retries at 1.5x backoff), the entire interview is frozen. The user's speech is not recorded (the node is blocked), and any TTS playback that was in progress is paused.
- The `LiveKitVoiceInterface` uses `asyncio.wait_for()` with timeouts, which works correctly. But the LLM layer underneath (`_retry_invoke`) blocks the loop, making the timeout effectively useless.

**Recommendation:**

1. **Async retry helper** — Create `_retry_invoke_async()` in `src/nodes.py` that uses `await asyncio.sleep(delay)` instead of `time.sleep(delay)`. Same retry logic, same exceptions, async-compatible.
2. **Node updates** — `interviewer_node` and `listen_and_evaluate_node` call `await _retry_invoke_async()` instead of `_retry_invoke()`.
3. **Sync wrapper** — Keep `_retry_invoke()` as a sync wrapper for `generate_report_node` (which is still synchronous) and any non-async callers.
4. **Rate limit handling** — Add `RateLimitError` to the retryable exceptions (LangChain's `ChatOpenAI` raises this on 429 responses).

**Files:** `src/nodes.py` (`_retry_invoke_async()`, update `interviewer_node` and `listen_and_evaluate_node`), `src/reporter.py` (keep sync `_retry_invoke` in `generate_report_node`)

**Priority:** MEDIUM — improves responsiveness during transient LLM failures, especially important for long interviews.

**Status: COMPLETED**

**What was done:**
1. Added `asyncio` import to `src/nodes.py`.
2. Created `_retry_invoke_async()` in `src/nodes.py` — identical retry logic to `_retry_invoke()` but uses `await asyncio.sleep(delay)` for non-blocking backoff.
3. Added `RateLimitError` detection to both `_retry_invoke()` and `_retry_invoke_async()`: exceptions with "rate_limit" in their type name or "rate" in their message are now retryable (catches 429 responses from `ChatOpenAI`).
4. Updated `interviewer_node` to use `await _retry_invoke_async()` instead of `_retry_invoke()`.
5. Updated `listen_and_evaluate_node` to use `await _retry_invoke_async()` instead of `_retry_invoke()`.
6. Updated `_periodic_summarization` (async function) to use `await _retry_invoke_async()` to avoid blocking the event loop during summarization retries.
7. Kept `_retry_invoke()` as the sync helper for `generate_report_node` in `src/reporter.py` (non-async caller).

### Files Modified

| File | Changes |
|---|---|
| `src/nodes.py` | Added `asyncio` import; added `_retry_invoke_async()` with `asyncio.sleep()`; added RateLimitError detection to both sync and async retry helpers; updated `interviewer_node`, `listen_and_evaluate_node`, and `_periodic_summarization` to use async retry |

---

## Phase 33: Semantic Topic Matching

**Goal:** Replace the naive keyword-matching fallback (`_keyword_match_coverage`) with semantic similarity using a lightweight embedding model.

**Opportunity Detected:**

Across **Phase 21** (Topic Coverage Accuracy) and **Phase 12** (Improve Coverage Evaluator for Truncated Responses):
- **Phase 21** introduced `_keyword_match_coverage()` as a fallback when the LLM evaluator returns no coverage updates. It checks for word overlap between the response and topic names.
- The keyword approach has high false-positive rate: a response about "pricing strategy" would partially cover "pricing sensitivity" because both contain "pricing". But the user was talking about something different.
- Conversely, it has high false-negative rate: a response like "We budget for software annually" would NOT match "pricing sensitivity" even though it's directly relevant, because "pricing" doesn't appear in the response.
- The LLM evaluator is the primary coverage mechanism. Keyword matching is only a fallback for when the LLM fails (structured output parsing error, JSON parse failure, etc.). In these cases, the fallback should be as accurate as possible.

**Recommendation:**

1. **Embedding model** — Use `sentence-transformers/all-MiniLM-L6-v2` (22M parameters, ~80MB disk, fast CPU inference). Compute embeddings for all topic names at startup and cache them.
2. **Similarity computation** — For each topic, compute cosine similarity between the topic embedding and the response embedding. If similarity > 0.6 (configurable via `SEMANTIC_MATCH_THRESHOLD`), mark as `partially_covered`.
3. **Lazy loading** — Load the embedding model only when keyword matching is needed (i.e., LLM fallback path). This avoids importing `sentence-transformers` at module load time, keeping the cold start fast for mock mode.
4. **Fallback chain** — LLM evaluator → semantic matching → keyword matching → no update. Each step is progressively less accurate but always available.
5. **Optional dependency** — Add `sentence-transformers` to `requirements.txt` as an optional dependency. Gracefully degrade to keyword matching if the package is not installed.

**Files:** `src/nodes.py` (`_semantic_match_coverage()`, update coverage update chain), `src/schema.py` (add `semantic_embeddings: dict` to `InterviewState`), `requirements.txt` (add `sentence-transformers`), `src/main.py` (embedding model download check at startup)

**Priority:** LOW-MEDIUM — only activates on LLM failure path, but when it does, semantic matching is significantly more accurate than keyword matching.

**Status: COMPLETED**

**What was done:**
1. Added `_semantic_match_coverage()` function in `src/nodes.py` using `sentence-transformers/all-MiniLM-L6-v2`. Computes cosine similarity between the response embedding and each topic name embedding. Topics with similarity above `SEMANTIC_MATCH_THRESHOLD` (default: 0.6) are marked as `partially_covered`.
2. Used lazy loading: the embedding model is loaded on first call (not at module import time) via a module-level `_semantic_model` singleton. This keeps cold start fast for mock mode.
3. Graceful degradation: if `sentence-transformers` is not installed or the model fails to load, `_semantic_match_coverage()` returns an empty dict, causing the fallback chain to continue to keyword matching.
4. Updated the coverage update chain in `listen_and_evaluate_node`: LLM evaluator → semantic matching → keyword matching → no update. Semantic matching is tried first when LLM returns no updates; keyword matching only runs if semantic matching returns no matches (degradation path).
5. Added `sentence-transformers` to `requirements.txt` as an optional dependency with a comment explaining graceful degradation.
6. Added embedding model pre-warm check at startup in `src/main.py`: attempts to load `all-MiniLM-L6-v2` so the model is ready before the interview starts, avoiding a long wait during a live interview.
7. Skipped adding `semantic_embeddings: dict` to `InterviewState` — embeddings are computed per-call with a module-level model singleton, which is simpler and avoids unnecessary state bloat.

### Files Modified

| File | Changes |
|---|---|
| `src/nodes.py` | Added `_semantic_match_coverage()` with lazy-loaded `SentenceTransformer`; updated coverage update chain to semantic → keyword fallback |
| `requirements.txt` | Added `sentence-transformers` as optional dependency |
| `src/main.py` | Added embedding model pre-warm check at startup |

---

## Phase 34: Closing Statement Hardcoded Template

**Goal:** Replace the LLM-generated closing statement with a configurable template to eliminate an unnecessary LLM call (~2-5 seconds) and guarantee consistent closing experience.

**Opportunity Detected:**

Across **Phase 18b** (Interview Closing Statement) and **Phase 23** (Closing Statement + Minimum Coverage Threshold):
- **Phase 18b** added `generate_closing_node()` which calls the LLM to generate a closing statement. The prompt asks the LLM to "generate a brief, professional closing statement (2-3 sentences)."
- The LLM call for closing costs ~2-5 seconds (depending on model), uses tokens, and introduces variability — different models or temperatures produce different closings.
- The closing statement is always the same structure: thank you + mention covered topics + mention uncovered topics + goodbye. There's no creative element needed.
- **Phase 23** confirmed the closing is now spoken via `voice.speak_async()`, but it still goes through the full LLM pipeline (temperature 0.5, structured output parsing via `InterviewerOutput`).
- The closing statement is generated twice in crash recovery (once in `generate_closing_node`, once implicitly in the report transcript). This is wasteful.

**Recommendation:**

1. **Template-based closing** — Replace LLM call with a template:
   ```
   "Thank you for your time and valuable insights today. We covered {covered_topics} and had limited time to explore {uncovered_topics}. Your perspective was incredibly helpful. Have a great day."
   ```
2. **Topic list formatting** — `covered_topics` and `uncovered_topics` are formatted as comma-separated lists. If a list is empty, the phrase is omitted gracefully: "We covered all planned topics" or "We covered the planned topics today."
3. **Optional LLM polish** — `--closing-style llm` flag re-enables LLM-generated closings for a more personalized touch. Default is `template`.
4. **Single generation** — The closing text is generated once in `generate_closing_node`, spoken via `voice.speak_async()`, and stored in `conversation_history`. The report reads it from history — no duplicate generation.

**Files:** `src/reporter.py` (`generate_closing_node` uses template by default), `src/prompts.py` (`_CLOSING_TEMPLATE`), `src/main.py` (`--closing-style` flag: `template` or `llm`)

**Priority:** LOW — saves 2-5 seconds per interview and eliminates one LLM call, but the current LLM approach works correctly.

---

## Phase 35: Mock Voice Interface Capture Buffer

**Goal:** Add a `captured_utterances` buffer to `MockVoiceInterface` for programmatic assertion of AI speech in tests, replacing stdout parsing.

**Opportunity Detected:**

Across **Phase 17** (Testing & Observability) and **Phase 22** (LangGraph Pipeline Integration):
- **Phase 17** created 84 tests, all passing. However, tests that verify AI utterances (e.g., closing statements, urgency shifts, probing behavior) parse stdout with regex or string matching.
- **Phase 22** added integration tests using the compiled graph with mock voice. The `MockVoiceInterface.speak()` method prints to stdout (`[AI] {text}`), which is visible during test runs but not programmatically accessible.
- Tests that need to verify the exact AI speech content must either:
  - Capture stdout via `io.StringIO` and regex-parse (fragile, breaks on format changes)
  - Assert on side effects (e.g., topic coverage changed) rather than the actual utterance
  - Skip verification entirely (most tests verify state, not speech)
- **Phase 23** added `generate_closing_node` tests, but they verify the report file, not the closing utterance text.

**Recommendation:**

1. **Capture buffer** — Add `captured_utterances: list[str]` to `MockVoiceInterface`. Each call to `speak()` and `speak_async()` appends the text to the buffer.
2. **Assertion helpers** — Add methods: `get_last_utterance()`, `get_utterances_matching(pattern)`, `clear_captures()`.
3. **Test updates** — Existing tests that parse stdout are updated to use `voice.captured_utterances`. New tests for closing statements and urgency shifts assert on captured utterances directly.
4. **FastMockVoiceInterface** — Add a subclass that suppresses all stdout and only populates `captured_utterances`. Enables silent, fast test execution.

**Files:** `src/voice_interface.py` (`MockVoiceInterface.captured_utterances`, `FastMockVoiceInterface`), `tests/` (update existing tests, add new closing/urgency tests)

**Priority:** LOW — improves test quality and maintainability but doesn't affect production behavior.

---

## Enhancement Priority Matrix (Cross-Cutting)

| Phase | Category | Priority | Impact | Effort |
|---|---|---|---|---|
| **24** | Context management | HIGH | Prevents context overflow, improves LLM quality on long interviews | Medium |
| ~~25~~ | ~~Voice UX~~ | ~~HIGH~~ | ~~Enables hands-free interview termination~~ | ~~Low~~ |
| ~~26~~ | ~~Data export~~ | ~~HIGH~~ | ~~Enables machine-readable analysis, fixes Phase 18 parser~~ | ~~Medium~~ |
| **27** | VAD quality | HIGH | Reduces STT failures for soft speakers, improves completion rate | Medium |
| **28** | Persistence | MEDIUM | True crash recovery across restarts | Low |
| **29** | Interview fluency | MEDIUM | Significantly improves perceived naturalness | Low |
| **30** | Interview UX | LOW-MEDIUM | Better onboarding, less jarring opening | Low |
| **31** | Coverage quality | MEDIUM | Graded probing prevents over/under-probing | Medium |
| **32** | Async reliability | MEDIUM | Event loop stays responsive during retries | Low |
| **33** | Coverage accuracy | LOW-MEDIUM | Better fallback when LLM fails | Medium |
| **34** | Closing optimization | LOW | Saves 2-5s, eliminates unnecessary LLM call | Low |
| **35** | Test quality | LOW | Better test assertions, faster test execution | Low |
| **35a** | Web backend | HIGH | Foundation for all dashboard phases | High |
| **36** | Respondent UI | HIGH | Focus mode for interviewees | High |
| **37** | Researcher UI | HIGH | Real-time monitoring dashboard | High |
| **38** | Analytics | MEDIUM-HIGH | Post-interview review workspace | High |

---

## Phase 35a: Web Backend & Transport Layer

**Goal:** Establish the HTTP + WebSocket server that the web dashboard will connect to. The project is currently a CLI-only application with no web server, no API layer, and no transport for real-time state updates.

**Files:** `src/api/server.py`, `src/api/routes.py`, `src/api/websocket.py`, `src/api/auth.py`, `requirements.txt`, `src/main.py` (modified)

**Status: COMPLETED**

### Why this is a prerequisite

The existing codebase has:
- No HTTP server (no FastAPI/Flask/starlette in dependencies)
- No API endpoints
- No WebSocket support
- No authentication
- No way to push `InterviewState` changes to a frontend
- No way to launch/manage interviews from the web

All three dashboard phases (36, 37, 38) depend on this foundation.

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│                        Frontend                          │
│  ┌─────────────────────┐  ┌──────────────────────────┐  │
│  │ Respondent Focus    │  │ Researcher Control Room  │  │
│  │ Mode (React)        │  │ (React)                  │  │
│  │                     │  │                          │  │
│  │ LiveKit Client      │  │ WebSocket → State Stream │  │
│  │ → LiveKit Server    │  │ → topic_coverage         │  │
│  │                     │  │ → urgency_level          │  │
│  └─────────┬───────────┘  └──────────┬───────────────┘  │
│            │                         │                   │
│            │ HTTP + LiveKit WS       │ HTTP + WS         │
│            └──────────┬──────────────┘                   │
│                       ▼                                  │
│            ┌───────────────────────┐                     │
│            │  FastAPI Server       │                     │
│            │  (src/api/)           │                     │
│            │                       │                     │
│            │  REST: /interviews    │                     │
│            │  WS:  /ws/researcher  │                     │
│            │  Auth: JWT            │                     │
│            └──────────┬────────────┘                     │
│                       │                                  │
│                       ▼                                  │
│            ┌───────────────────────┐                     │
│            │  LangGraph App        │                     │
│            │  (existing src/)      │                     │
│            └───────────────────────┘                     │
```

### What was done:

1. **Add web dependencies** to `requirements.txt`:
   - `fastapi>=0.115.0` — HTTP API framework
   - `uvicorn[standard]>=0.32.0` — ASGI server
   - `websockets>=14.0` — WebSocket support (FastAPI dep, but pinned explicitly)
   - `python-jose[cryptography]>=3.3.0` — JWT token handling
   - `passlib[bcrypt]>=1.7.4` — password hashing for researcher auth
   - `livekit-client>=2.0.0` — React frontend SDK (listed in `frontend/package.json` instead)

2. **Create `src/api/__init__.py`** — Package init with `create_api_app()` factory function.

3. **Create `src/api/server.py`** — ASGI application setup:
   - `create_api_app()` creates FastAPI app with CORS middleware (allows `localhost:5173` for dev Vite)
   - Mounts static files for the built React frontend (`app.mount("/static", StaticFiles(directory="frontend/dist/static"), name="static")`)
   - Includes health check endpoint: `GET /health` → `{"status": "ok", "interviews_running": count}`
   - Runs via `uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000`

4. **Create `src/api/routes.py`** — REST API endpoints:
   - `GET /api/interviews` — List all interviews (from LangGraph checkpoints + report files)
   - `GET /api/interviews/{id}` — Get interview state + report
   - `POST /api/interviews` — Start a new interview (accepts `topics`, `time_allocated_mins`, `template_path`)
   - `POST /api/interviews/{id}/stop` — Stop a running interview
   - `GET /api/reports` — List generated reports
   - `GET /api/reports/{id}` — Get report (md + json)
   - `POST /api/aggregate` — Trigger aggregation on a directory
   - `GET /api/aggregate/{id}` — Get aggregated report

5. **Create `src/api/websocket.py`** — WebSocket state broadcaster:
   - `WebSocketDisconnect` handler for `/ws/researcher/{interview_id}`
   - Maintains a `dict[interview_id, set[WebSocket]]` of connected researcher clients
   - On each LangGraph state update (via a callback hook in `listen_and_evaluate_node`), broadcasts a snapshot to all connected clients for that interview
   - Snapshot format: `{topic_coverage, urgency_level, time_elapsed_mins, turn_count, current_topic, conversation_summary, completeness_score, last_user_response, last_interviewer_utterance}`
   - Respondent WebSocket: `/ws/respondent/{session_id}` — pushes VAD status, topic transitions, and prompts; does NOT expose full state (privacy)

6. **Create `src/api/auth.py`** — Researcher authentication:
   - Simple API key auth (configurable via `RESEARCHER_API_KEY` env var) for production
   - Basic username/password with JWT tokens for development
   - Middleware: `APIKeyQueryParameter` + `Authorization: Bearer` header support
   - JWT secret configurable via `JWT_SECRET` env var

7. **Integrate with existing `src/graph.py`**:
   - Add `state_callback` parameter to `run_interview_async()` — a callable invoked after each node execution
   - The callback serializes the state snapshot and puts it on an `asyncio.Queue`
   - A background task in `src/api/server.py` drains the queue and broadcasts to WebSocket clients
   - Interview lifecycle: start via `POST /api/interviews` → launches `run_interview_async()` in a background `asyncio.Task` → tracks by interview ID

8. **Modify `src/main.py`**:
   - Add `--serve` flag — runs the FastAPI server instead of CLI interview
   - Existing CLI behavior preserved when `--serve` is not used
   - `--serve` starts: API server + optional embedded interview launcher

9. **Add `completeness_score` population** in `listen_and_evaluate_node`:
   - The `completeness_score` field exists in `InterviewState` (schema.py:95) but is not currently populated
   - Compute from evaluator output: `response_complete ? min(100, 40 + topic_confidence.get(current_topic, 50)) : max(0, 30 - turn_count * 5)`
   - Store in returned state dict

### Files Created

| File | Purpose |
|---|---|
| `src/api/__init__.py` | Package init, `create_api_app()` factory |
| `src/api/server.py` | FastAPI app, CORS, static files, health check |
| `src/api/routes.py` | REST endpoints for interviews, reports, aggregation |
| `src/api/websocket.py` | WebSocket broadcaster for real-time state |
| `src/api/auth.py` | JWT/token auth for researcher access |

### Files Modified

| File | Changes |
|---|---|
| `requirements.txt` | Add FastAPI, uvicorn, websockets, python-jose, passlib |
| `src/graph.py` | Add `state_callback` parameter, invoke after each node |
| `src/nodes.py` | Populate `completeness_score` in `listen_and_evaluate_node` |
| `src/main.py` | Add `--serve` flag, API server entry point |
| `src/schema.py` | (No changes needed — `completeness_score` already defined) |

### Testing

- **API health check** — `GET /health` returns `{"status": "ok"}`
- **Interview start** — `POST /api/interviews` with valid topics returns interview ID
- **WebSocket connect** — researcher connects to `/ws/researcher/{id}`, receives initial state snapshot
- **State broadcast** — each graph step triggers a broadcast to connected clients
- **Auth** — unauthenticated requests to `/api/interviews` return 401; valid token returns 200

### Interview Lifecycle

```
POST /api/interviews {topics: [...], time: 15}
  → Launches run_interview_async() as asyncio.Task
  → Returns {interview_id: "abc123", status: "running"}

WebSocket /ws/researcher/abc123
  → Receives state snapshots after each graph step

POST /api/interviews/abc123/stop
  → Calls stop_interview() → triggers generate_closing → generate_report

GET /api/reports/abc123
  → Returns generated .md and .json reports
```

**What was done:**
1. Added web dependencies to `requirements.txt`: fastapi, uvicorn[standard], websockets, python-jose[cryptography], passlib[bcrypt]
2. Created `src/api/__init__.py` — Package init with `create_api_app()` factory function
3. Created `src/api/server.py` — FastAPI app with CORS middleware, static file mounting, health check, and frontend serving
4. Created `src/api/routes.py` — REST endpoints: health check, interview CRUD, report listing, aggregation trigger
5. Created `src/api/websocket.py` — WebSocket broadcaster with `/ws/researcher/{id}` (full state) and `/ws/respondent/{id}` (lightweight status)
6. Created `src/api/auth.py` — JWT token auth + API key mode; ASGI middleware for `/api/*` routes
7. Modified `src/graph.py` — Added `state_callback` parameter and `thread_id` parameter; uses `astream()` when callback is set to invoke after each node
8. Modified `src/main.py` — Added `--serve` and `--serve-port` CLI flags; starts FastAPI server via uvicorn when `--serve` is used
9. `completeness_score` already populated in `listen_and_evaluate_node` (nodes.py:1026)

**Files Modified**

| File | Changes |
|---|---|
| `requirements.txt` | Added fastapi, uvicorn[standard], websockets, python-jose[cryptography], passlib[bcrypt] |
| `src/api/__init__.py` | New — `create_api_app()` factory, CORS, router mounting |
| `src/api/server.py` | New — FastAPI app, CORS, static files, health check, frontend serving |
| `src/api/routes.py` | New — REST endpoints for interviews, reports, aggregation |
| `src/api/websocket.py` | New — WebSocket broadcaster, researcher/respondent endpoints, `StateBroadcaster` class |
| `src/api/auth.py` | New — JWT auth, API key mode, dev credentials, ASGI middleware |
| `src/graph.py` | Added `state_callback` and `thread_id` params; `astream()` invocation when callback set |
| `src/main.py` | Added `--serve` and `--serve-port` CLI flags; FastAPI server entry point |

---

## Phase 36: Respondent "Focus Mode" — Full Implementation & All Fixes

**Goal:** Create a minimalist, distraction-free interface for the interviewee to ensure high-quality spoken data collection while maintaining the "Full Privacy" value proposition.

**Files:** `frontend/` (new directory), `src/api/interview_ws.py`, `src/nodes.py`, `frontend/src/hooks/`, `frontend/src/pages/`, `frontend/src/components/`

**Status: IMPLEMENTED + BUG FIXES (36fix4 + 36fix5 + 36fix7 + 36fix8)**

### Original Implementation

Added a `topic_transition_text` field to `InterviewState` that is populated in `listen_and_evaluate_node` when the topic changes. The field is pushed to respondent WebSocket clients. Created a complete React frontend (`frontend/`) with: a pulsing mic indicator (`MicPulse`), a conversation summary side panel (`CoverageDigest`), a topic transition overlay (`TopicTransition`), and a connection quality indicator (`ConnectionStatus`). The respondent flow uses a landing page for session ID entry, then connects to WebSocket for real-time voice interaction.

### Design Rationale

The respondent interface must eliminate every possible source of cognitive load. The user is speaking into a browser — they need to know only three things: (1) the AI is listening, (2) the AI is speaking, (3) what topic is next. Everything else is researcher concern.

### Core Components

1. **Pulsing Mic Indicator** (`frontend/src/components/MicPulse.tsx`):
   - SVG-based concentric circle animation
   - Three states: **Idle** (gray, static), **Listening** (green, pulsing), **Speaking** (blue, solid)
   - Animation: 2s ease-in-out cycle, 3 rings, opacity fade

2. **Coverage Digest** (`frontend/src/components/CoverageDigest.tsx`):
   - Side panel rendering `conversation_summary` from WebSocket state
   - Shows 2-3 sentence per-topic digest
   - Auto-collapses after 10 seconds

3. **Topic Transition Overlay** (`frontend/src/components/TopicTransition.tsx`):
   - Full-screen text overlay when topic changes
   - Uses `TRANSITION_TEMPLATES` from `src/prompts.py`
   - Fades in/out with CSS transitions

4. **Connection Status** (`frontend/src/components/ConnectionStatus.tsx`):
   - Top-of-screen indicator: connecting → connected → degraded → reconnected
   - Auto-reconnects on disconnect

5. **Audio Setup Dialog** (`frontend/src/pages/RespondentView.tsx`):
   - Speaker selector (dropdown of audio output devices)
   - Microphone selector (dropdown of audio input devices)
   - Start Interview button

### Issues Found & Resolved

#### Issue 1: TTS audio not playable in browser (WAV encoding)
The `_get_tts_function()` returned raw PCM bytes. `AudioContext.decodeAudioData()` requires a container format (WAV/MP3). **Fix:** Added `_pcm_to_wav()` helper that wraps int16 PCM in a valid WAV container (RIFF header, fmt chunk, data chunk). Later discovered `tts_helper` returns float32 PCM — added float32→int16 conversion with clipping.

#### Issue 2: No speaker selection
Audio Setup dialog only showed a microphone selector. **Fix:** Created `useAudioOutput` hook that enumerates `audiooutput` devices and manages selection state. Added `sinkId` option to `useAudioPlayback` for output device routing.

#### Issue 3: WebSocket keepalive ping timeout (1011)
TTS wait loop used `asyncio.wait_for(queue.get(), timeout=1.0)` which blocked the event loop for up to 1 second, preventing the websockets protocol from processing ping/pong frames. **Fix:** Event-driven TTS wait with `_monitor_tts_queue()` background task that signals an `asyncio.Event` when audio arrives. Replaced polling with `asyncio.wait([tts_available.wait(), ws.receive()])`.

#### Issue 4: STT crash
`_get_stt_function()` imported `WhisperCppSTT` and called `stt.transcribe(audio_bytes)`, but the class only exposes `_recognize_impl()` (expects `AudioBuffer`). **Fix:** Uses whisper-cli subprocess directly, which accepts raw PCM bytes.

#### Issue 5: Audio frame flooding
Browser sends audio frames continuously, even while AI is speaking. Backend drained all messages into `audio_input_queue` without bounds. **Fix:** Bounded queue (`maxsize=10`). Added `listening` mode control — frontend only sends mic audio when `listening=true`. `setListening(false)` when TTS starts, `setListening(true)` when TTS finishes.

#### Issue 6: React duplicate key warnings
`<option key={d.deviceId || fallback}>` — multiple devices share `deviceId === 'default'`. **Fix:** Index-based keys (`speaker-${i}`, `mic-${i}`).

#### Issue 7: `_monitor_tts_queue` crashes on `QueueEmpty`
After `get()` removes an item, `get_nowait()` raised `asyncio.QueueEmpty`, killing the monitor. The main loop then spins forever waiting for TTS that never arrives. **Fix:** Wrapped `get_nowait()` in try/except `asyncio.QueueEmpty`.

#### Issue 8: TTS/STT subprocess hangs block the interview
`proc.communicate()` had no timeout. KokoroMLX model loading can take 5-15 seconds; if it hangs, the entire interview task blocks. **Fix:** TTS: 30s timeout. STT: 60s timeout. Both terminate subprocess on timeout.

#### Issue 9: `llm.invoke()` blocks the event loop
`llm.invoke()` is a **synchronous** call that blocks the entire event loop. Since the interview task and WebSocket handler share the same event loop, a slow LLM call freezes the WS handler — TTS audio never reaches the browser, mic audio can't be received. **Fix:** Wrapped `llm.invoke()` in `asyncio.to_thread(llm.invoke, messages)` so it runs in a thread pool.

#### Issue 10: `enumerateDevices()` returns empty `deviceId` before permission
Browsers return devices with **empty `deviceId` values** until `getUserMedia()` is called. The device dropdowns were empty or had empty values. **Fix:** Both `useMicCapture` and `useAudioOutput` now call `getUserMedia({audio: true})` first to request permission and get real device IDs, then enumerate. The `getAudioDevices` callback no longer has `deviceId` in its dependency array (which caused infinite recreation loops).

### Files Modified

| File | Changes |
|---|---|
| `src/schema.py` | Added `topic_transition_text: str | None` field |
| `src/nodes.py` | Set `topic_transition_text` in `listen_and_evaluate_node`; wrapped `llm.invoke()` in `asyncio.to_thread()` |
| `src/prompts.py` | Added `TRANSITION_TEMPLATES` dict |
| `src/api/interview_ws.py` | WAV wrapper (`_pcm_to_wav`), float32→int16 conversion, event-driven TTS wait, bounded audio queue, STT subprocess fallback, WS message draining, `QueueEmpty` handling, TTS/STT timeouts |
| `src/api/websocket.py` | Push `topic_transition_text` in respondent WebSocket snapshots |
| `frontend/src/hooks/useMicCapture.ts` | Request mic permission before device enumeration; removed `deviceId` from `getAudioDevices` deps |
| `frontend/src/hooks/useAudioOutput.ts` | **New** — audio output device enumeration with permission-first approach |
| `frontend/src/hooks/useAudioPlayback.ts` | Added `sinkId` option for speaker routing |
| `frontend/src/hooks/useInterviewState.ts` | Added `listeningRef`, `setListening()`, audio frame gating |
| `frontend/src/pages/RespondentView.tsx` | Audio setup dialog with speaker/mic selectors, listening mode control, index-based keys |
| `frontend/src/pages/RespondentLanding.tsx` | Session ID entry page |

### Files Removed

| File | Reason |
|---|---|
| `frontend/src/components/LiveKitVoice.tsx` | Unused — zero imports in the codebase |

### 36fix4: TTS Audio Never Reaches Browser — Event Loop Stuck

**Problem:** After audio device selection and start signal, the interview hangs indefinitely. No TTS audio plays, no recording starts. Backend log shows repeated `[WS] loop expect_tts=1 queue_empty=1 task_done=0 | <id>`.

**Root Causes:**

1. **`_monitor_tts_queue` calls `get_nowait()` twice** (line 250): After `get()` removes an item, `get_nowait()` raises `QueueEmpty`. The `except` catches it but the code serves no purpose — the "peek and restore" pattern is fundamentally broken because `get()` already consumed the item.

2. **Event-based TTS wait has a race condition** (lines 352-379): `tts_available.clear()` → `wait_for(tts_available.wait(), 0.5s)` has a TOCTOU race. If the monitor sets the event between `clear()` and `wait()`, the main loop misses it and times out. The 0.5s timeout causes the loop to spin many times.

3. **WS messages drained before TTS audio is sent** (lines 358-378): During TTS wait, the main loop drains `audio_frame` and `tts_playback_done` from the browser. But the browser is waiting for TTS audio to play first — these messages are lost.

**Fix:**

1. **Simplified `_monitor_tts_queue`**: Removed the broken `get_nowait()` + `put()` pattern. The monitor now just calls `get()` and `tts_available.set()` — no peek/restore.

2. **Replaced event-based TTS wait with direct queue await**: `await asyncio.wait_for(audio_output_queue.get(), timeout=10.0)` directly waits for audio. No event signaling needed. Eliminates the race condition.

3. **Removed WS message draining during TTS wait**: The direct queue await doesn't need periodic wakeups. WS receive happens only after TTS audio is sent and playback confirmation is received.

4. **Added diagnostic 10s timeout**: If TTS doesn't arrive within 10s, logs a warning and checks if the interview task is done. This surfaces LLM hangs or other interview task failures.

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/interview_ws.py` | Simplified `_monitor_tts_queue`, replaced event-based TTS wait with direct `audio_output_queue.get()`, removed WS draining during TTS wait, added 10s diagnostic timeout |

### 36fix5: TTS Function Returns None — No Audio Backend Available

**Problem:** `_get_tts_function()` returns `None` because `aivoice_engine.config` cannot be imported from the system Python (the server runs with `/opt/homebrew/bin/python3` instead of `.venv/bin/python3`). When `tts_func` is `None`, `WebVoiceInterface.speak_async()` returns immediately without putting audio in the queue. The WS handler then waits forever for TTS audio that never arrives.

**Root Cause:** The server is started with system Python (`python -m src.api.server`), not `.venv/bin/python`. The `aivoice_engine` package is only installed in `.venv`. So `from aivoice_engine.config import TTS_HELPER` raises `ImportError`, and the function returns `None`.

**Fix:** Added a fallback TTS backend using macOS `say` command → AIFF → `ffmpeg` → WAV:

1. When `aivoice_engine.config` import fails, the function now falls back to:
   - `say -o file.aiff -v Samantha "text"` to generate AIFF audio
   - `ffmpeg -i file.aiff -ac 1 -ar 24000 -f wav file.wav -y` to convert to 16-bit mono WAV at 24kHz
   - Returns raw WAV bytes to the browser

2. The `tempfile` module is imported for safe temp file handling.

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/interview_ws.py` | Added macOS `say` + `ffmpeg` TTS fallback when `aivoice_engine` unavailable, imported `tempfile` |

### 36fix6: TTS Subprocess Event Loop Blocking (DOCUMENTED BUT NOT APPLIED)

**Problem:** After audio device selection and start signal, the interview hangs indefinitely. No TTS audio plays, no recording starts. Backend log shows repeated `[WS] TTS timeout after 10s — interview may be stuck` and `[WS] loop expect_tts=1 queue_empty=1 task_done=0`.

**Root Cause Analysis:** The plan claimed that `proc.communicate()` blocks the event loop and that `asyncio.to_thread()` wrapping was needed. **This was incorrect.** `asyncio.create_subprocess_exec()` and `proc.communicate()` are already async — they use the event loop's subprocess transport and do NOT block the event loop. The `asyncio.to_thread()` wrapping was never actually applied to the code.

**Actual root cause:** The TTS subprocess returns empty output because `tts_helper.py` doesn't parse the `--text` CLI flag (see 36fix7). The subprocess completes successfully but writes nothing to stdout. The WS handler then times out waiting for audio.

**Files Modified:**

| File | Changes |
|---|---|
| (none) | The `asyncio.to_thread()` claim was documentation-only; no code changes were made |

### 36fix7: TTS Helper CLI Argument Parsing Bug — `--text` Flag Ignored

**Problem:** TTS helper returns empty output for every utterance. Backend log: `WARNING: TTS helper returned empty output for: Hi there, I'm a market research specialist...` followed by repeated 10s TTS timeouts.

**Root Cause:** `interview_ws.py` calls `tts_helper.py --text "some text"` (with `--text` flag). But `tts_helper.py` does `text = sys.argv[1]`, which assigns the literal string `"--text"` to the `text` variable instead of the actual utterance. The TTS engine then tries to synthesize `"--text"` as the utterance, producing empty/garbage output.

**Fix:** Updated `tts_helper.py` CLI argument parsing to handle both `--text TEXT` and positional argument formats:
```python
args = sys.argv[1:]
text = None
idx = 0
if args and args[0] == "--text":
    text = args[1]
    idx = 2
else:
    text = args[0] if args else ""
    idx = 1
```

**Files Modified:**

| File | Changes |
|---|---|
| `tts_helper.py` | Added `--text` flag parsing; supports both `--text TEXT` and positional `TEXT` |

### 36fix8: STT Returns "(no response captured)" — Single-Frame Transcription Bug

**Problem:** After audio device selection and start, TTS audio plays correctly but STT always returns "(no response captured)". The interviewee's speech is never transcribed. Backend logs show repeated `audio_frame` messages (21848 bytes each, decoded to 16384 bytes) followed immediately by empty STT results.

**Root Cause:** The WS handler's listen phase set `expect_tts = True` after **each individual audio frame** (line 449, before fix). This caused `WebVoiceInterface.listen_and_transcribe_async()` to wake up after receiving just ONE 16KB frame (~0.45 seconds of 48kHz/16-bit mono audio) and immediately call Whisper. Whisper needs a complete utterance (typically 2-5 seconds minimum) to produce any text. A 0.45-second fragment is far too short.

**The broken flow:**
1. TTS finishes → browser starts mic capture
2. Browser sends audio frames continuously (every ~80ms)
3. Backend: receive frame → put 16KB in queue → `expect_tts = True`
4. `listen_and_transcribe_async()` wakes → STT on 16KB → empty result
5. Prints "(no response captured)" → goes back to TTS phase
6. Loop repeats — user's speech is never accumulated

**Fix:** Buffer audio frames in the WS handler with practical endpointing. Natural speech has short pauses (0.3-1.0s) between phrases — waiting for 2s of silence causes the buffer to grow indefinitely.

**Implementation:**
1. **`src/api/interview_ws.py`** — Listen phase uses a `bytearray` buffer with three-tier endpointing:
   - **Short silence flush:** 1.5s of silence → flush (handles natural speech pauses between phrases)
   - **Hard timeout:** 15s max → flush (prevents infinite waits)
   - **Hard buffer cap:** 600KB (~3.3s at 48kHz mono) → flush (safety net against non-stop audio)
   - Inner timeout: 0.15s — fires frequently for responsive silence detection
   - **Critical:** `expect_tts = True` set on flush exit so outer loop correctly cycles to TTS phase
   - Added debug logging: buffered frame count, total buffer size, flush reasons

2. **`src/voice_interface.py`** — Enhanced `WebVoiceInterface.listen_and_transcribe_async()`:
   - Added debug logging: utterance size, STT result
   - Updated docstring to clarify it receives complete utterances, not individual frames

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/interview_ws.py` | Listen phase: frame buffering + silence-gap flush instead of per-frame queueing |
| `src/voice_interface.py` | Added `logger` import; enhanced `listen_and_transcribe_async()` with debug logging |

### 36fix9: STT Sample Rate Mismatch — 48kHz Float32 → 16kHz Int16

**Problem:** Whisper-cli receives raw 48kHz float32 PCM from the browser but expects 16kHz mono int16 PCM. Whisper hears the audio at 3x normal speed (very slow, unintelligible gibberish) and returns empty text.

**Root Cause:** The frontend `useMicCapture.ts` captures audio at 48kHz using the Web Audio API's `ScriptProcessorNode` with 1 channel. Each frame is 4096 samples × 4 bytes (float32) = 16384 bytes of **48kHz mono float32** PCM. The STT function piped these raw bytes directly to `whisper-cli -f -`, which interprets them as 16kHz mono int16. Since 48kHz is 3× the expected sample rate, Whisper processes each second of audio in 1/3 second — the pitch is dropped three octaves and the phonemes are unrecognizable.

**Fix:** Convert to proper WAV file via ffmpeg, feed the WAV to whisper-cli, capture transcript from stdout:
1. **Input format:** 48kHz mono float32 (`-f f32le -ar 48000 -ac 1`)
2. **Output format:** 16kHz mono WAV (`-ar 16000 -ac 1 -sample_fmt s16 output.wav`)
3. ffmpeg writes a proper WAV file with RIFF header containing sample rate, bit depth, channels
4. whisper-cli reads the WAV file directly with `-otxt` (writes transcript to stdout)
5. Strip HH:MM:SS.mmm timestamps from output using regex

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/interview_ws.py` | `_get_stt_function()`: ffmpeg converts to proper 16kHz WAV file, whisper-cli uses `-otxt` (stdout transcript) instead of invalid `-ofmt text`; timestamp stripping via regex; temp file cleanup in finally block |

### Tests Needed

1. **E2E Voice Latency** — Measure time from speech stop to "Pulsing Mic" deactivation using a synthetic audio test file. Target: < 500ms.
2. **State Sync Test** — Mock WebSocket, verify `conversation_summary` updates in UI within 500ms of a state event. Use `@testing-library/react` `waitFor`.
3. **Visual Cue Trigger** — Unit test for `TopicTransition` showing/hiding based on `previous_topic` vs `current_topic` state change.
4. **MicPulse State Machine** — Test all three states (idle/listening/speaking) and transitions.
5. **Device Enumeration** — Verify `useMicCapture` and `useAudioOutput` return non-empty device lists after permission grant. Assert `deviceId` values are non-empty strings.

### Documentation Updates

- **README.md**: Add "Respondent Interface" section under Capabilities
- **LangGraph Architecture Guide**: Document the WebSocket flow used to push `conversation_summary` and VAD status to the client.

---

## Phase 36-livekit: WebRTC Migration — Replace WebSocket Audio with LiveKit E2E

**Goal:** Migrate the respondent interview flow from manual Web Audio API + plain WebSocket transport to a unified LiveKit WebRTC architecture. Eliminate event loop blocking, ping timeouts, float32/int16 conversion bugs, and fragile manual endpointing/silence detection.

**Files:** `src/api/livekit_endpoint.py`, `src/api/livekit_agent.py`, `src/api/server.py`, `src/api/routes.py`, `frontend/src/pages/RespondentView.tsx`, `frontend/src/hooks/useResearcherWS.ts`, `package.json`, `requirements.txt`

**Status: IMPLEMENTED**

### What was done

Completely replaced the custom Web Audio API + plain WebSocket audio transport with an end-to-end LiveKit architecture. The React frontend now uses `<LiveKitRoom>` for WebRTC audio I/O, and the Python backend uses a LiveKit agent worker that joins the same room to receive respondent audio and publish TTS audio.

**Key architectural changes:**

1. **Frontend:** Replaced manual microphone capture (`ScriptProcessorNode`), manual TTS playback (`AudioContext`), and raw WebSocket audio streaming with LiveKit's `<LiveKitRoom>` wrapper. The respondent's microphone is published as a WebRTC audio track to the room. TTS audio from the agent is automatically played via `<RoomAudioRenderer />`.

2. **Backend:** Created a LiveKit agent worker (`InterviewAudioSubscriber`) that joins the room, subscribes to the respondent's microphone track, uses Silero VAD for speech endpointing, and yields complete utterance audio buffers. These buffers are fed to the existing Whisper STT pipeline and the LangGraph interview loop.

3. **Token Management:** Created a JWT token system using the new `livekit-api` `AccessToken.with_grants()` chain. The backend generates respondent tokens (publish mic + subscribe agent) and agent tokens (join room + subscribe mic + publish TTS + hidden).

4. **Deprecation:** Removed the old `interview_ws.py` WebSocket audio pipeline (manual WAV headers, `_monitor_tts_queue`, float32/int16 conversion, raw WebSocket chunk-gating). The researcher WebSocket (`/ws/researcher/{id}`) remains fully intact for state metadata.

5. **State Broadcasting:** The LiveKit agent pushes state snapshots to the researcher WebSocket via `StateBroadcaster` after each turn, maintaining the same real-time monitoring capability as the WebSocket implementation.

### 36-livekit-fix: Silero VAD API Correction

**Problem:** Initial implementation used `sinero.VAD(iterate(rms))` which doesn't exist in the livekit-agents API. The correct import is `from livekit.plugins import silero` and uses the streaming VAD API.

**Root Cause:** The VAD API in `livekit-agents` uses a streaming approach: `vad.stream()` returns a `VADStream` that accepts frames via `push_frame()` and emits events (`START_OF_SPEECH`, `END_OF_SPEECH`) via async iteration.

**Fix:** Rewrote `InterviewAudioSubscriber` to use the correct streaming VAD API:
1. Load VAD: `vad = silero.VAD.load(sample_rate=16000)`
2. Create stream: `stream = vad.stream()`
3. Push frames: `stream.push_frame(resampled_frame)`
4. Listen for events: `async for event in stream`
5. On `END_OF_SPEECH`, extract complete utterance from `event.frames`

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | Changed import from `livekit.agents.sinero` to `livekit.plugins.silero`, rewrote `InterviewAudioSubscriber` to use streaming VAD API with `vad.stream()`, `push_frame()`, and `END_OF_SPEECH` event handling |

### Architecture

```
[ React Frontend (Respondent View) ]
    │
    │  Audio Track Streaming (WebRTC)
    ▼
[ LiveKit Server / Cloud ]
    │
    │  livekit-api / livekit-plugins-silero
    ▼
[ Python Web Backend (src/api/livekit_agent.py) ] ──► Pushes State ──► [ Researcher WS ]
```

### Files Modified

| File | Changes |
|---|---|
| `src/api/livekit_endpoint.py` | **New** — LiveKit room creation and JWT token generation (respondent + agent tokens) using `AccessToken.with_grants()` chain |
| `src/api/livekit_agent.py` | **New** — LiveKit agent worker: `InterviewAudioSubscriber` (Silero VAD streaming API), `InterviewAudioPublisher` (TTS track publishing), `LiveKitInterviewAgent` (main interview loop), STT/TTS helpers |
| `src/api/server.py` | Added `livekit_router` import and `app.include_router(livekit_router)` |
| `src/api/routes.py` | Added `POST /api/interviews/livekit` endpoint, `POST /api/interviews/livekit/{id}/stop` endpoint, `StartLiveKitInterviewRequest` model, `_create_agent_token` helper |
| `frontend/src/pages/RespondentView.tsx` | Complete rewrite: replaced manual Web Audio hooks with `<LiveKitRoom>`, `<RoomAudioRenderer />`, LiveKit hooks (`useLocalParticipant`, `useTracks`) for mic pulse state |
| `frontend/src/hooks/useResearcherWS.ts` | No changes — remains the state metadata channel for researcher WebSocket |
| `frontend/src/hooks/useLiveKitInterview.ts` | **Removed** — LiveKit connection handled directly via `<LiveKitRoom>` component props |
| `frontend/package.json` | Added `@livekit/components-react`, `livekit-client`, `@livekit/components-styles` |
| `requirements.txt` | Added `livekit`, `livekit-api`, `livekit-agents`, `livekit-plugins-silero` |

### Design Rationale

The LiveKit architecture eliminates the entire fragile audio transport layer:
- **WebRTC replaces WebSocket** — NAT traversal, congestion control, packet loss recovery are all handled by the LiveKit infrastructure
- **Silero VAD replaces manual endpointing** — Production-grade speech detection without event loop blocking
- **`<RoomAudioRenderer>` replaces `AudioContext`** — Automatic autoplay/unmute policy handling, multi-track mixing, device selection
- **`<LiveKitRoom>` replaces raw WebSocket + ScriptProcessorNode** — Token auth, reconnection, track subscription management

The existing LangGraph interview logic (`graph.py`, `nodes.py`, `schema.py`) is preserved unchanged. The LiveKit agent bridges WebRTC audio tracks to the existing STT → LLM → TTS pipeline.

### Deprecation Notes

The following components from Phase 36 are no longer used for the respondent audio stream:
- `src/api/interview_ws.py` — WebSocket audio handler (deprecated, kept for reference)
- `frontend/src/hooks/useMicCapture.ts` — Manual Web Audio microphone capture (deprecated)
- `frontend/src/hooks/useAudioPlayback.ts` — Manual AudioContext TTS playback (deprecated)
- `frontend/src/hooks/useInterviewState.ts` — Manual interview state machine (deprecated)
- `_pcm_to_wav()` helper — WAV header generation (deprecated, replaced by LiveKit AudioFrame)
- `_monitor_tts_queue()` — Manual TTS queue monitor (deprecated, replaced by LiveKit track publishing)
- Float32→int16 conversion — No longer needed (LiveKit handles frame format)

### Tests Needed

1. **WebRTC Audio Quality** — Record a LiveKit interview session, verify audio clarity and latency from respondent mic to STT transcription. Target: < 800ms end-to-end latency.
2. **VAD Endpointing** — Test with synthetic speech audio containing natural pauses (0.5s, 1.5s, 3s). Verify utterances are correctly split at pauses > 1.0s.
3. **TTS Playback** — Verify TTS audio from the agent track plays correctly in the respondent browser, including device routing.
4. **Reconnection** — Simulate network interruption during a LiveKit session. Verify the frontend reconnects and the interview continues without data loss.
5. **Token Expiry** — Test token expiry (2 hours) and refresh behavior.

### Documentation Updates

- **README.md**: Update "Respondent Interface" section to note LiveKit/WebRTC transport
- **LangGraph Architecture Guide**: Add "LiveKit WebRTC Transport" section describing the room architecture, token flow, and agent-worker pipeline

### 36-livekit-fix5: Respondent Mic Never Published — Interview Stalls (1 bug fixed)

**Status: FIXED**

**Root cause:** `<LiveKitRoom>` in `RespondentView.tsx` connected the respondent to the LiveKit room but never published their microphone track. The LiveKit React SDK only auto-publishes audio when `audio={true}` is passed as a prop. Without it, `participant.track_publications` on the agent side had no microphone entry. The agent's 30s track-discovery loop in `listen()` found nothing and returned early → 0 interview turns.

**Fix:** Added `audio={true}` to `<LiveKitRoom serverUrl={livekitUrl} token={token} audio={true}>`.

**Additional improvement:** Replaced the two separate wait loops (30s for participant join + 30s for mic track in `listen()`) with a single unified 60s loop in `_run_interview` that checks for both the participant AND their mic track publication at once. This eliminates the worst-case 60s wait and ensures the greeting is not played until the respondent's mic is actually live.

### Files Modified (36-livekit-fix5)

| File | Changes |
|---|---|
| `frontend/src/pages/RespondentView.tsx` | Added `audio={true}` to `<LiveKitRoom>` — mic auto-published on join |
| `src/api/livekit_agent.py` | Replaced dual 30s waits with single 60s unified loop checking participant + mic track; uses `track_publications` (correct SDK attribute) in both loops |

---

### 36-livekit-fix4: TTS Silent / Interview Never Starts (3 bugs fixed)

**Status: FIXED**

**Root causes and fixes:**

1. **`AudioSource.capture_frame` is async but called without `await`** (`src/api/livekit_agent.py`) — `InterviewAudioPublisher.capture_pcm16` was a `def` (sync), so `self._source.capture_frame(frame)` created a coroutine that was never awaited. The greeting TTS was synthesized but never published to the LiveKit room — respondent heard silence, agent waited forever for speech. **Fix:** Changed `capture_pcm16` to `async def`, added `await self._source.capture_frame(frame)`, and updated all 3 callers to `await publisher.capture_pcm16(...)`.

2. **`participant.track_sources` is the wrong attribute** (`src/api/livekit_agent.py`) — The correct attribute in livekit-rtc Python SDK is `participant.track_publications`. The wrong attribute caused the mic track lookup to fail silently → `listen()` returned immediately with no utterances → interview ended after 0 turns. **Fix:** Changed to `participant.track_publications.values()` with `.source` and `.track` attribute access.

3. **`room.subscribe(track)` / `subscription.set_enabled(True)` don't exist** (`src/api/livekit_agent.py`) — Tracks are auto-subscribed when the agent joins with subscribe permissions. Calling a non-existent `subscribe()` method would raise `AttributeError`. **Fix:** Removed the subscribe call; pass `RemoteAudioTrack` directly to `rtc.AudioStream(track)`.

**Additional improvements:**
- Added 30-second retry loop (60 × 0.5s) in `listen()` for mic track discovery — respondent may join before their mic track is published
- Added WAV header auto-detection in `capture_pcm16` — TTS returns WAV bytes with RIFF header; previously the first 22 samples were corrupted (header bytes misinterpreted as audio). Now uses Python `wave` module to extract clean PCM data and read actual sample rate.
- Changed TTS duration estimate from `len(tts_audio) / 16000 / 2` to `len(tts_audio) / 32000` (16kHz int16 PCM = 32000 bytes/sec — correct formula)
- Audio now sent in 10ms chunks (240 samples at 24kHz) for proper LiveKit frame sizing

### Files Modified (36-livekit-fix4)

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | `capture_pcm16` → `async def`; `await self._source.capture_frame(frame)`; WAV header stripping via `wave`; chunked 10ms frames; fixed `track_publications` attribute; removed non-existent `room.subscribe` API; added 30s retry loop in `listen()`; fixed duration estimate; added `import io, wave` |

---

### 36-livekit-fix2: Researcher/Interviewer Integration Bugs (8 bugs fixed)

**Status: FIXED**

**Root causes and fixes:**

1. **Researcher never received state updates** (`researcher_ws.py`) — `broadcast_state()` sent raw snapshot JSON. Frontend hook checks `msg.type === 'state'` but the snapshot had no `type` field. **Fix:** Wrapped snapshot in `{"type": "state", "data": snapshot}`.

2. **`get_interviewer_prompt` missing** (`src/prompts.py`) — `livekit_agent._generate_utterance()` imported a function that didn't exist → crash on every LLM call. **Fix:** Added `get_interviewer_prompt()` helper.

3. **Unsigned LiveKit agent token** (`src/api/routes.py`) — `_create_agent_token()` called `AccessToken()` with no credentials. **Fix:** Added `api_key`/`api_secret` from env.

4. **Interview immediately disappears from registry** (`src/api/routes.py`) — Done callback on the inner task removed the interview within seconds; `GET /api/interviews/{id}` returned 404. **Fix:** Removed auto-removal callback; `get_interview` now checks `_running_livekit_agents` (authoritative) before the asyncio task dict.

5. **`tts_available` NameError** (`src/api/interview_ws.py`) — Broken `_monitor_tts_queue` task referenced undefined `tts_available`. **Fix:** Removed the dead monitor task entirely.

6. **Sequential VAD loop** (`src/api/livekit_agent.py`) — `listen()` ran audio_stream and VAD stream sequentially; VAD never consumed frames. **Fix:** Split into concurrent `asyncio.create_task(_push_frames())` + `asyncio.create_task(_consume_vad())`.

7. **Duplicate messages in TranscriptionFeed** (`frontend/src/hooks/useResearcherWS.ts`) — Each snapshot appended all 50 history messages to existing list. **Fix:** Replace (`setMessages(allMsgs)`) instead of append.

8. **`livekit-api` missing from requirements** (`requirements.txt`) — `livekit_endpoint.py` and `routes.py` import from `livekit.api`. **Fix:** Added `livekit-api>=0.10.0`.

### 36-livekit-fix3: URL Override + Persistent 404 (2 bugs fixed)

**Status: FIXED**

**Root causes and fixes:**

1. **URL overridden on Start** (`frontend/src/pages/ControlRoom.tsx`) — `handleStartInterview` sent no `interview_id` in the POST body, so the backend created `interview_{timestamp}` and the frontend navigated away from the researcher's current URL. **Fix:** Pass `interview_id: activeInterviewId` in the request body; only navigate if the backend returned a different ID.

2. **`GET /api/interviews/{id}` returns 404 after start** (`src/api/routes.py`) — When LiveKit server is unavailable the inner `_run_interview` task fails immediately. `get_interview` checked the task dict first, saw `task.done() = True`, and returned "completed" before the `_running_livekit_agents` check. **Fix:** Reversed lookup order — check `_running_livekit_agents` first (authoritative; agent `_running` flag stays `True` until explicit stop or normal completion).

### Files Modified (36-livekit-fix2 + 36-livekit-fix3)

| File | Changes |
|---|---|
| `src/api/researcher_ws.py` | Wrap snapshot in `{type:"state", data:...}` before sending |
| `src/prompts.py` | Added `get_interviewer_prompt()` helper function |
| `src/api/routes.py` | `_create_agent_token` uses `LIVEKIT_API_KEY`/`LIVEKIT_API_SECRET`; `get_interview` checks `_running_livekit_agents` first; no auto-removal done callback; `list_interviews` includes LiveKit agents; `stop_livekit_interview` checks both registries; `handleStartInterview` passes `interview_id` |
| `src/api/interview_ws.py` | Removed broken `_monitor_tts_queue` / `tts_available` references |
| `src/api/livekit_agent.py` | `listen()` uses concurrent `_push_frames` + `_consume_vad` tasks; added `contextlib` import |
| `frontend/src/hooks/useResearcherWS.ts` | Replace messages on snapshot instead of append |
| `frontend/src/pages/ControlRoom.tsx` | Pass `interview_id: activeInterviewId` in start request; only navigate if ID changed |
| `requirements.txt` | Added `livekit-api>=0.10.0` |

---

### 36-livekit-fix6: WebSocket Stability + Render Loop + Audio Output (7 bugs fixed)

**Status: FIXED**

**Root causes and fixes:**

1. **`asyncio.wait_for(ws.receive(), timeout)` corrupts Starlette 1.0 WebSocket state on Python 3.12+** (`src/api/websocket.py`) — `asyncio.wait_for` was reimplemented using `asyncio.timeout()` in Python 3.12. On timeout, it injects `CancelledError` into the wrapped coroutine. Starlette's `ws.receive()` doesn't handle `CancelledError`, leaving the WebSocket state machine in `DISCONNECTED`. Subsequent `receive()` / `send_text()` raises `RuntimeError`, the handler exits, connection cycles. **Fix:** Replaced `asyncio.wait_for(ws.receive(), ...)` in both `researcher_ws` and `respondent_ws` with plain `await ws.receive()`. Application-level keepalive pings sent via separate `asyncio.create_task(_ping())` every 20 seconds.

2. **`cancelledRef` never reset in `useResearcherWS.ts` (React StrictMode)** (`frontend/src/hooks/useResearcherWS.ts`) — React StrictMode (dev) double-invokes effects: mount → cleanup → remount. Cleanup sets `cancelledRef.current = true`. Second `connect()` call never reset it, so any close silently dropped reconnects. **Fix:** Added `cancelledRef.current = false` at the start of `connect()`.

3. **Vite 6.x WebSocket upgrade interception** (`frontend/.env.development`) — Vite 6 rearchitected its HMR WebSocket server. The HMR upgrade handler runs before the configured proxy rule and accepts/immediately-closes all `/ws` connections (speaks Vite HMR protocol, not the app protocol). Backend sees `[accepted]` then immediate disconnect, cycling every ~3 seconds. **Fix:** Added `VITE_WS_BASE=ws://127.0.0.1:8000` in `frontend/.env.development`. Frontend WebSocket connects directly to port 8000, bypassing Vite proxy entirely.

4. **CORS allow_origins missing 127.0.0.1 variants** (`src/api/server.py`) — Direct browser→backend WebSocket from `http://localhost:3000` origin. Added `http://127.0.0.1:3000` and `http://127.0.0.1:5173` to `allow_origins` (though Starlette 1.0 CORSMiddleware only applies to `http` scope, not `websocket` — belt-and-suspenders).

5. **`onStateUpdate` callback causes infinite React render loop** (`frontend/src/hooks/useResearcherWS.ts`) — `connect` was in `useCallback([interviewId, onStateUpdate])`. `RespondentView.tsx` passes an inline arrow function as `onStateUpdate` (recreated every render). New `onStateUpdate` → new `connect` → `useEffect([connect])` runs cleanup (closes WebSocket, calls `setConnected(false)`) + re-runs (opens new WebSocket). State update → re-render → new `onStateUpdate` → loop. Hundreds of connections per second. **Fix:** Store `onStateUpdate` in a ref (`onStateUpdateRef`) updated every render; remove it from `connect` deps. `connect` now only depends on `interviewId`.

6. **Browser autoplay blocks TTS audio output** (`frontend/src/pages/RespondentView.tsx`) — Modern browsers block audio without a user gesture. `<RoomAudioRenderer>` renders audio elements but doesn't show a visible unmute control if autoplay is blocked. Respondent hears nothing when the agent speaks. **Fix:** Added `<StartAudio label="Click to allow audio" />` from `@livekit/components-react` — renders a visible fixed-position button only when the browser has blocked autoplay; hidden once audio is allowed.

7. **LiveKit agent task exceptions swallowed silently** (`src/api/livekit_agent.py`) — `asyncio.create_task(_run_interview())` exceptions are lost if the task is never awaited. Connection failures, token errors, and TTS crashes become invisible. **Fix:** Added `task.add_done_callback(_on_task_done)` which logs `ERROR` on unhandled exception and `INFO` on cancellation.

8. **`hidden=True` on agent token blocks audio track rendering** (`src/api/livekit_endpoint.py`, `src/api/routes.py`) — Hidden LiveKit participants do not trigger `ParticipantJoined` events on other clients. When the agent publishes the TTS audio track, `livekit-client` receives the track event but has no participant record to attach it to. `<RoomAudioRenderer>` never creates the `<audio>` element — respondent hears nothing. Console shows: *"Tried to add a track for a participant, that's not present."* **Fix:** Removed `hidden=True` from agent `VideoGrants` in both `livekit_endpoint.py` and `routes.py`. The agent participant is now visible, its track is registered correctly, and `<RoomAudioRenderer>` renders the audio element.

9. **LiveKit server ICE/DTLS failure on macOS — node_ip not set** (`livekit-dev.yaml`) — LiveKit running with `--bind 0.0.0.0` and no `--node-ip` auto-detects `192.168.1.128` (LAN) as the node IP and advertises it in WebRTC ICE candidates. ICE STUN connectivity checks (small UDP) may pass but DTLS handshake (larger UDP frames) times out — macOS Application Firewall blocks non-loopback UDP for apps not explicitly allowed. Both the browser (`could not establish pc connection`) and the Python agent (`dtls timeout: context deadline exceeded`) fail. **Fix:** Created `livekit-dev.yaml` with `rtc.node_ip: 127.0.0.1` and `use_external_ip: false`. All WebRTC media routes through loopback (127.0.0.1), which bypasses macOS firewall entirely. Start with: `livekit-server --config livekit-dev.yaml --dev --keys "KEY: SECRET"`

10. **Agent errors invisible — application logger not configured** (`src/api/server.py`) — `logger = logging.getLogger("market-research")` in `src/__init__.py` has no handlers unless `setup_logging()` is called. All `logger.info/error` calls in `livekit_agent.py`, `websocket.py` etc. were silently discarded. **Fix:** Added `setup_logging()` call in `server.py` immediately after `load_dotenv()`.

**Additional improvement:** `InterviewAudioSubscriber.listen()` now passes `sample_rate=16000` directly to `rtc.AudioStream()` — the LiveKit SDK resamples the mic audio once (48kHz→16kHz) instead of the SDK doing it (48kHz) and then our code doing it again (resampling to 16kHz), removing a redundant interpolation step.

### Files Modified (36-livekit-fix6)

| File | Changes |
|---|---|
| `src/api/websocket.py` | Removed `asyncio.wait_for` from `researcher_ws` and `respondent_ws`; separated keepalive into `_ping()` background task; added disconnect code logging |
| `src/api/livekit_agent.py` | `_on_task_done` callback surfaces silent task exceptions; `AudioStream(sample_rate=16000)` removes double-resample |
| `src/api/server.py` | Added `http://127.0.0.1:3000` and `http://127.0.0.1:5173` to `allow_origins` |
| `frontend/.env.development` | `VITE_WS_BASE=ws://127.0.0.1:8000` — bypasses Vite 6.x upgrade handler |
| `frontend/src/vite-env.d.ts` | TypeScript declaration for `VITE_WS_BASE` env var |
| `frontend/src/hooks/useResearcherWS.ts` | `onStateUpdateRef` pattern removes `onStateUpdate` from `connect` deps; `cancelledRef.current = false` at start of `connect()` |
| `frontend/src/pages/RespondentView.tsx` | Added `StartAudio` component for browser autoplay policy handling; imported `StartAudio` from `@livekit/components-react` |
| `src/api/livekit_endpoint.py` | Removed `hidden=True` from agent `VideoGrants` — hidden participants don't trigger `ParticipantJoined`, breaking track rendering |
| `src/api/routes.py` | Removed `hidden=True` from agent `VideoGrants` in `_create_agent_token` helper |
| `livekit-dev.yaml` | **New** — LiveKit server config: `node_ip: 127.0.0.1`, `use_external_ip: false`; routes WebRTC through loopback to bypass macOS firewall UDP blocking |
| `src/api/server.py` | Added `setup_logging()` call after `load_dotenv()` — agent/WS logs now appear in uvicorn terminal |

### E2E Test Suite (`tests/test_livekit_e2e.py`)

45 automated tests covering the full Phase 36-livekit stack. See `LiveKitE2E.md` for full documentation.

Run: `pytest tests/test_livekit_e2e.py -v`
Fast (no LiveKit server): `pytest tests/test_livekit_e2e.py -v -m "not livekit_server"`

---

**Goal:** Build a data-rich monitoring dashboard for researchers to observe interviews in real-time, leveraging the agent's objective data-tracking capabilities.

**Files:** `frontend/src/pages/ControlRoom.tsx`, `frontend/src/components/` (new)

**Status: COMPLETE**

### What was done

- Created `frontend/src/types/interview.ts` — TypeScript types for `InterviewStateSnapshot`, `TopicStatus`, `UrgencyLevel`, `ConversationMessage`, `InterviewListItem`, and `ControlRoomState`
- Created `frontend/src/hooks/useResearcherWS.ts` — WebSocket hook for researcher state subscription with auto-reconnect
- Created `frontend/src/pages/ControlRoom.tsx` — Main control room layout with sidebar, coverage map, time gauge, signal strength, transcription feed, and interview list
- Created 6 frontend components: `TopicCoverageMap`, `UrgencyHUD`, `CompletenessScore`, `TranscriptionFeed`, `InterviewControls`, `InterviewList`
- Updated `frontend/src/App.tsx` — Added `/researcher/:interviewId` route
- Updated `frontend/package.json` — Added `react-window` dependency
- Updated `src/api/websocket.py` — `_state_to_snapshot()` now includes `conversation_history` (last 50 messages), `topic_confidence`, `topic_turn_counts`, and `time_allocated_mins`
- Updated `src/api/routes.py` — Added `POST /api/interviews/{id}/override-topic` endpoint for manual topic override
- Updated `src/nodes.py` — Added `_topic_override` global dict and interviewer node check for control room overrides

### Files Modified

| File | Changes |
|---|---|
| `src/api/websocket.py` | Added `conversation_history`, `topic_confidence`, `topic_turn_counts`, `time_allocated_mins` to snapshot |
| `src/api/routes.py` | Added `TopicOverrideRequest` model and `POST /override-topic` endpoint |
| `src/nodes.py` | Added `_topic_override` dict and override check in `interviewer_node` |
| `frontend/src/App.tsx` | Added `/researcher/:interviewId` route with `ControlRoomRoute` wrapper |
| `frontend/package.json` | Added `react-window` dependency |
| `frontend/src/components/MicPulse.tsx` | Removed unused `isSpeaking` variable (TS fix) |

### Files Created

| File | Purpose |
|---|---|
| `frontend/src/types/interview.ts` | TypeScript types for InterviewState snapshot and control room UI |
| `frontend/src/hooks/useResearcherWS.ts` | WebSocket hook for researcher state subscription |
| `frontend/src/pages/ControlRoom.tsx` | Main control room layout and route wrapper |
| `frontend/src/components/TopicCoverageMap.tsx` | Topic coverage grid with status badges |
| `frontend/src/components/UrgencyHUD.tsx` | Circular time gauge + urgency indicator |
| `frontend/src/components/CompletenessScore.tsx` | Signal strength bar (0-100) |
| `frontend/src/components/TranscriptionFeed.tsx` | Rolling conversation transcript |
| `frontend/src/components/InterviewControls.tsx` | Stop/override/report buttons |
| `frontend/src/components/InterviewList.tsx` | Multi-interview sidebar |

### Design Rationale

The control room is the researcher's single pane of glass. It must answer three questions at a glance: (1) How is coverage progressing? (2) How much time is left? (3) Is the interview producing useful data? Every component serves one of these questions.

### Core Components

1. **Live Topic Coverage Map** (`frontend/src/components/TopicCoverageMap.tsx`):
   - Dynamic grid of tiles, one per `target_topic`
   - Each tile shows: topic name, status badge, confidence score, turn count
   - Color coding: gray (`unaddressed`) → yellow (`partially_covered`) → green (`fully_covered`)
   - Animated transitions on status change (CSS `transition: all 0.3s ease`)
   - Click to expand: shows topic-level `conversation_summary` excerpt + key quotes
   - Data source: `topic_coverage` from WebSocket state snapshot

2. **Urgency & Time HUD** (`frontend/src/components/UrgencyHUD.tsx`):
   - Circular SVG gauge: outer ring = `time_elapsed_mins / time_allocated_mins`
   - Inner text: elapsed / allocated (e.g., "8 / 15 min")
   - Dynamic theme:
     - `normal` (< 60%): blue ring, calm
     - `caution` (60-80%): amber ring, subtle pulse animation
     - `urgent` (80-95%): orange ring, faster pulse
     - `wrap-up` (> 95%): red ring, continuous pulse
   - `urgency_level` from WebSocket state drives color + animation
   - Progress bar below gauge: linear representation for quick reading

3. **Completeness Score HUD** (`frontend/src/components/CompletenessScore.tsx`):
   - "Signal Strength" bar (0-100) reflecting `completeness_score`
   - Color gradient: red (0-30) → yellow (30-60) → green (60-100)
   - Label: "Response Quality" with numeric percentage
   - Updates on each turn (after evaluator runs)
   - Tooltip: explains scoring logic ("Based on response completeness and topic confidence")

4. **Streaming Transcription Feed** (`frontend/src/components/TranscriptionFeed.tsx`):
   - Rolling vertical feed of `conversation_history`
   - `HumanMessage` (respondent): right-aligned, gray background
   - `AIMessage` (interviewer): left-aligned, blue accent border
   - Auto-scroll to bottom on new message
   - Virtualized rendering (`react-window`) for high-turn sessions (20+ turns)
   - Timestamps on each message (computed from turn order)
   - Data source: full `conversation_history` from WebSocket snapshots

5. **Interview Controls** (`frontend/src/components/InterviewControls.tsx`):
   - Stop button (calls `POST /api/interviews/{id}/stop`)
   - Manual topic override: dropdown to force a specific topic
   - View report button (opens report in new tab)
   - Only visible when researcher has "operator" role

6. **Multi-Interview Sidebar** (`frontend/src/components/InterviewList.tsx`):
   - Lists all active + completed interviews from `GET /api/interviews`
   - Shows: interview ID, status, turn count, time elapsed, coverage rate
   - Click to switch control room context
   - Real-time updates via WebSocket reconnection on list refresh

### State Projection Architecture

```
InterviewState (LangGraph)
  │
  ▼
state_callback (graph.py) → asyncio.Queue (server.py)
  │
  ▼
StateBroadcaster (websocket.py)
  │
  ├─→ /ws/researcher/{id} → full state snapshot
  │     {topic_coverage, urgency_level, time_elapsed_mins,
  │      turn_count, current_topic, conversation_summary,
  │      completeness_score, conversation_history, last_user_response}
  │
  └─→ /ws/respondent/{id} → minimal state
        {current_topic, topic_transition_text, vad_status}
```

### Tests Needed

1. **Multi-Client Sync** — Connect 3 WebSocket clients to the same interview, verify all receive identical `topic_coverage` snapshots within 100ms of each other. Use `websockets` library client.
2. **Urgency State Rendering** — Render `UrgencyHUD` with each of the four `urgency_level` values. Assert correct CSS class (`urgency-normal`, `urgency-caution`, `urgency-urgent`, `urgency-wrap-up`) and ring color.
3. **Stress Test** — Simulate 25 turns of WebSocket events, verify `TranscriptionFeed` renders all messages without dropped frames. Measure render time with `react-window` virtualization enabled vs. disabled.
4. **Coverage Map Color Transitions** — Mock state with `unaddressed` → `partially_covered` → `fully_covered` progression. Assert tile color changes in correct order with CSS transition.

### Documentation Updates

- **README.md**: Add "Real-Time Stakeholder Monitoring" to Business Value Drivers
- **LangGraph Architecture Guide**: Add "State Projection" section describing how `InterviewState` is mirrored to the monitoring UI via WebSocket. Include the state snapshot schema and broadcast frequency.

### Files Created

| File | Purpose |
|---|---|
| `frontend/src/pages/ControlRoom.tsx` | Main control room layout, route |
| `frontend/src/components/TopicCoverageMap.tsx` | Topic coverage grid |
| `frontend/src/components/UrgencyHUD.tsx` | Circular time gauge + urgency indicator |
| `frontend/src/components/CompletenessScore.tsx` | Signal strength bar |
| `frontend/src/components/TranscriptionFeed.tsx` | Rolling conversation transcript |
| `frontend/src/components/InterviewControls.tsx` | Stop/override/report buttons |
| `frontend/src/components/InterviewList.tsx` | Multi-interview sidebar |
| `frontend/src/hooks/useResearcherWS.ts` | WebSocket hook for researcher state |
| `frontend/src/types/interview.ts` | TypeScript types for InterviewState snapshot |

### Files Modified

| File | Changes |
|---|---|
| `src/api/websocket.py` | Push full state snapshot to researcher WS (includes `conversation_history`, `completeness_score`) |
| `src/api/routes.py` | Add manual topic override endpoint |
| `frontend/package.json` | Add `react-window` for virtualized list rendering |

---

## Phase 38: Post-Interview Analytics Hub

**Goal:** Create a centralized workspace for reviewing individual reports and cross-interview findings using the structured outputs of the agent.

**Files:** `frontend/src/pages/AnalyticsHub.tsx`, `frontend/src/components/` (new)

**Status: NOT STARTED**

### Design Rationale

The analytics hub is where researchers derive insight. It serves three workflows: (1) review a single interview's report, (2) compare multiple interviews side by side, (3) aggregate findings across a directory. The UI must make patterns visible without requiring manual reading of every report.

### Core Components

1. **Structured Report Viewer** (`frontend/src/components/ReportViewer.tsx`):
   - Dual-pane layout: left = rendered Markdown report, right = raw JSON metadata
   - Markdown rendering via `react-markdown` + `remark-gfm`
   - Sections: Executive Summary, Topic Findings, Key Quotes, Unanswered Items, Full Transcript
   - JSON pane: syntax-highlighted via `react-json-view` or `@uiw/react-json-view`
   - Shows `report_metadata` (date, topics, duration, turns, confidence_level)
   - Shows `topic_coverage` dict with status badges
   - Toggle button to switch between side-by-side and single-pane modes

2. **Aggregation Dashboard** (`frontend/src/components/AggregationDashboard.tsx`):
   - Visual representation of `AggregatedReportSummary`:
     - **Consensus Findings**: card list with topic name + summary text
     - **Divergent Views**: expandable cards showing conflicting perspectives
     - **Common Themes**: tag cloud or horizontal bar chart (topics appearing in > 50% of interviews)
     - **Overall Sentiment**: single metric with color coding (positive/neutral/negative)
     - **Sample Size Note**: confidence disclaimer based on N
   - Directory selector: input path or use file picker
   - "Run Aggregation" button: calls `POST /api/aggregate` with directory path
   - Results appear inline; loading state during LLM call

3. **Quote Repository** (`frontend/src/components/QuoteRepository.tsx`):
   - Searchable library of all `key_quotes` from all reports
   - Search bar: full-text search across quote text and topic findings
   - Filter by topic, interview source, sentiment (if detectable)
   - Each quote card shows: quote text, source interview ID, topic, date
   - Click quote → opens source interview report with quote highlighted
   - Export: copy to clipboard, download as `.md` or `.csv`

4. **Interview Directory Browser** (`frontend/src/components/DirectoryBrowser.tsx`):
   - File picker for selecting interview report directories
   - Shows: directory path, interview count, date range, average duration
   - Per-interview row: ID, date, turns, duration, coverage rate, confidence
   - Click row → opens Report Viewer for that interview

5. **Cross-Interview Comparison** (`frontend/src/components/ComparisonView.tsx`):
   - Side-by-side topic coverage comparison across selected interviews
   - Heatmap-style grid: rows = topics, columns = interviews, cells = coverage status color
   - Quick identification of consensus vs. divergent topics
   - "Select up to 5 interviews" for comparison

### Data Flow

```
Directory Browser → GET /api/reports (list all reports)
  → For each report: GET /api/reports/{id} (fetch md + json)
  → Quote Repository: extract key_quotes from all reports
  → Aggregation Dashboard: POST /api/aggregate → AggregatedReportSummary
  → Comparison View: merge topic_coverage from selected reports
```

### Tests Needed

1. **Report Parsing** — Render all Markdown sections from a sample `ReportSummary` (executive summary, topic findings, key quotes, unanswered questions, full transcript). Assert no formatting loss: headers, lists, bold/italic, blockquotes. Use `react-markdown` render test.
2. **Aggregation Integrity** — Test the "Consensus Findings" visualization with data from 5 distinct interview JSON files (pre-seed mock data). Assert that topics with ≥ 60% coverage rate appear in consensus, and topics with conflicting statuses appear in divergent views.
3. **JSON-to-UI Mapping** — Confirm all metadata fields from `_write_json_report()` are correctly displayed: `report_metadata.date`, `report_metadata.topics`, `report_metadata.duration_mins`, `report_metadata.turn_count`, `report_metadata.confidence_level`, `topic_coverage`, `conversation_summary`, `executive_summary`, `topic_findings`, `key_quotes`, `unanswered_questions`, `confidence_level`.
4. **Quote Search** — Search for a known quote text in a repository of 10 quotes. Assert the matching quote appears and non-matching quotes are hidden. Test case-insensitive and partial match.

### Documentation Updates

- **README.md**: Update Output section to include "Web-Based Analytics Hub"
- **LangGraph Architecture Guide**: Update the **Multi-interview aggregation** section to include details on the JSON-first parsing logic used by the frontend. Document the aggregation API endpoint and response schema.

### Files Created

| File | Purpose |
|---|---|
| `frontend/src/pages/AnalyticsHub.tsx` | Main analytics hub route |
| `frontend/src/components/ReportViewer.tsx` | Dual-pane markdown + JSON report viewer |
| `frontend/src/components/AggregationDashboard.tsx` | Cross-interview consensus/divergence visualization |
| `frontend/src/components/QuoteRepository.tsx` | Searchable key quotes library |
| `frontend/src/components/DirectoryBrowser.tsx` | Interview directory file picker |
| `frontend/src/components/ComparisonView.tsx` | Side-by-side topic coverage heatmap |
| `frontend/src/hooks/useReports.ts` | Report fetching and caching hook |
| `frontend/src/hooks/useAggregation.ts` | Aggregation API hook |

### Files Modified

| File | Changes |
|---|---|
| `src/api/routes.py` | Add `GET /api/reports` list endpoint, `GET /api/aggregate/{id}` |
| `frontend/package.json` | Add `react-markdown`, `remark-gfm`, `@uiw/react-json-view` |
| `src/aggregator.py` | (Optional) Add JSON-first report listing endpoint support |

---

## Frontend Tech Stack

| Layer | Technology | Reason |
|---|---|---|
| **Framework** | React 19 + TypeScript | Type safety for complex state shapes, large ecosystem |
| **Build** | Vite 6 | Fast HMR, built-in TypeScript, easy proxy to FastAPI |
| **Routing** | React Router v7 | Standard SPA routing, nested routes for dashboard |
| **Voice** | `@livekit/components-react` | Official LiveKit React components, handles audio pipeline |
| **WebSocket** | Native `WebSocket` API (via custom hooks) | No extra dependency; FastAPI `WebSocket` is compatible |
| **State** | React `useReducer` + Context | Lightweight; WebSocket drives updates, no Redux needed |
| **Markdown** | `react-markdown` + `remark-gfm` | Render LLM-generated Markdown reports |
| **JSON Viewer** | `@uiw/react-json-view` | Syntax-highlighted JSON display |
| **Charts** | `recharts` (optional) | For aggregation dashboard bar charts / tag clouds |
| **Styling** | CSS modules + custom properties | No heavy UI library; full control over dashboard aesthetics |
| **Testing** | `@testing-library/react` + `vitest` | Standard React testing, fast |

---

## File Structure (Frontend)

```
frontend/
├── package.json
├── tsconfig.json
├── vite.config.ts
├── index.html
├── src/
│   ├── main.tsx                    # App entry
│   ├── App.tsx                     # Routes: /respondent, /researcher, /analytics
│   ├── types/
│   │   ├── interview.ts            # TypeScript types for InterviewState snapshot
│   │   └── report.ts               # ReportSummary, AggregatedReportSummary types
│   ├── hooks/
│   │   ├── useInterviewState.ts    # Respondent WebSocket hook
│   │   ├── useResearcherWS.ts      # Researcher WebSocket hook
│   │   ├── useReports.ts           # Report fetching
│   │   └── useAggregation.ts       # Aggregation API
│   ├── pages/
│   │   ├── RespondentLanding.tsx   # Pre-interview screen
│   │   ├── RespondentView.tsx      # Focus mode interface
│   │   ├── ControlRoom.tsx         # Researcher monitoring dashboard
│   │   ├── AnalyticsHub.tsx        # Post-interview analytics
│   │   └── ReportDetail.tsx        # Single report viewer
│   └── components/
│       ├── MicPulse.tsx            # Pulsing mic indicator
│       ├── LiveKitVoice.tsx        # LiveKit audio pipeline
│       ├── CoverageDigest.tsx      # Conversation summary panel
│       ├── TopicTransition.tsx     # Topic switch overlay
│       ├── ConnectionStatus.tsx    # Connection quality bar
│       ├── TopicCoverageMap.tsx    # Coverage grid
│       ├── UrgencyHUD.tsx          # Time gauge
│       ├── CompletenessScore.tsx   # Signal strength bar
│       ├── TranscriptionFeed.tsx   # Rolling transcript
│       ├── InterviewControls.tsx   # Stop/override buttons
│       ├── InterviewList.tsx       # Multi-interview sidebar
│       ├── ReportViewer.tsx        # Dual-pane report reader
│       ├── AggregationDashboard.tsx # Cross-interview analysis
│       ├── QuoteRepository.tsx     # Searchable quotes
│       ├── DirectoryBrowser.tsx    # File picker
│       └── ComparisonView.tsx      # Coverage heatmap
```

---

## Phase 39: The Multi-Modal Gateway (FastAPI)

**Goal:** Create a unified server that hosts both the LiveKit Agent for web streaming and a Webhook for asynchronous WhatsApp sessions. The existing `src/api/server.py` (Phase 35a) becomes the single entry point that routes traffic to the correct `VoiceInterface` implementation at runtime.

**Files:** `src/api/server.py`, `src/api/routes.py`, `src/api/whatsapp.py`, `src/voice_interface.py` (new `WhatsAppVoiceInterface`), `src/api/factory.py` (new interface factory)

**Status: NOT STARTED**

### Core Architectural Principles

1. **Polymorphic Voice Interfaces** — Maintain the `VoiceInterface` ABC. The backend selects between `LiveKitVoiceInterface` (real-time web sessions) and `WhatsAppVoiceInterface` (async sessions) at runtime based on the entry point. Both implement the same `speak_async()`, `listen_and_transcribe_async()`, `aclose()`, and `stop()` methods.

2. **Unified State Persistence** — Use `SqliteSaver` (Phase 28) checkpointer to ensure an interview started on the web can be resumed on WhatsApp (or vice-versa) by sharing a consistent `thread_id` (the respondent's unique ID or phone number).

3. **Shared Intelligence** — Both interfaces feed into the same `InterviewState` schema, updating `topic_coverage`, `conversation_history`, and `urgency_level` identically. The LangGraph nodes (`interviewer_node`, `listen_and_evaluate_node`) remain the single source of truth for interview logic regardless of delivery channel.

### Architecture

```
                         ┌─────────────────────────────────┐
                         │     Multi-Modal Gateway          │
                         │     FastAPI (src/api/)           │
                         │                                  │
                         │  ┌──────────────┐  ┌───────────┐ │
                         │  │ LiveKit Route│  │WhatsApp   │ │
                         │  │ POST /lk/join│  │ Webhook   │ │
                         │  │ WebSocket    │  │ POST /wa  │ │
                         │  │ /ws/respondent│ │ /response │ │
                         │  └──────┬───────┘  └─────┬─────┘ │
                         │         │                 │       │
                         │         ▼                 ▼       │
                         │  ┌──────────────────────────┐    │
                         │  │  Interface Factory        │    │
                         │  │  get_voice_interface()    │    │
                         │  │  → LiveKitVoiceInterface  │    │
                         │  │  → WhatsAppVoiceInterface │    │
                         │  └──────────┬───────────────┘    │
                         │             │                     │
                         │             ▼                     │
                         │  ┌──────────────────────────┐    │
                         │  │  LangGraph App (existing) │    │
                         │  │  interviewer_node         │    │
                         │  │  listen_and_evaluate_node │    │
                         │  │  SqliteSaver (thread_id)  │    │
                         │  └──────────────────────────┘    │
                         └─────────────────────────────────┘
```

### What was done:

1. **Interface Factory** (`src/api/factory.py`):
   - `get_voice_interface(entry_point: str, thread_id: str, **kwargs) -> VoiceInterface`:
     - `entry_point="livekit"` → `LiveKitVoiceInterface` with LiveKit room config
     - `entry_point="whatsapp"` → `WhatsAppVoiceInterface` with WhatsApp-specific config
     - Both share the same `thread_id` for checkpoint consistency
   - Factory accepts `voice_interface` override for testing (injected `MockVoiceInterface`)

2. **WhatsApp Webhook Route** (`src/api/whatsapp.py`):
   - `POST /whatsapp/webhook` — receives Twilio WhatsApp media (audio file URL)
   - Validates Twilio signature for security
   - Extracts `From` (phone number) as `thread_id`
   - Downloads audio from Twilio media URL
   - Calls `WhatsAppVoiceInterface` for a single turn: transcribe → evaluate → generate response → synthesize TTS
   - Returns TwiML response with the TTS audio URL
   - `POST /whatsapp/status` — handles delivery receipts and failed sends

3. **WhatsAppVoiceInterface** (`src/voice_interface.py`):
   - New class implementing `VoiceInterface` ABC
   - `speak_async(utterance)` — synthesizes TTS via Kokoro, uploads to local file server, returns URL
   - `listen_and_transcribe_async()` — receives audio from WhatsApp, converts OGG→WAV via `pydub`, transcribes via Whisper
   - `aclose()` — no-op (async sessions are stateless per turn)
   - `stop()` — no-op (async, no active session to cancel)
   - Audio conversion: uses `pydub` with `ffmpeg` backend for OGG/SILK→WAV

4. **Audio Transcription Pipeline** (`src/api/whatsapp.py`):
   - WhatsApp voice notes arrive as OGG Opus or SILK encoded audio
   - `pydub` converts to 16kHz mono WAV (Whisper requirement)
   - `WhisperCppSTT._recognize_impl()` transcribes the WAV bytes
   - Language detection from STT output feeds back to TTS voice selection

5. **Contextual Resumption** (`src/api/whatsapp.py`):
   - On each WhatsApp message, loads the checkpoint for `thread_id` (phone number)
   - If interview was idle > 24 hours, injects a "catch-up" prompt using `conversation_summary`
   - `conversation_summary` (Phase 24) provides the topic digest so the respondent can resume naturally

6. **Async TTS Delivery** (`src/api/whatsapp.py`):
   - Kokoro TTS synthesizes response to PCM
   - Converts PCM to WAV, writes to local static directory
   - Returns TwiML `<Say>` with file URL or `<Media>` for direct audio
   - Background task handles file cleanup after delivery confirmation

7. **Unified Thread ID Strategy**:
   - Web sessions: `thread_id = "lk-{session_id}"` (LiveKit session ID)
   - WhatsApp sessions: `thread_id = "wa-{phone_number}"` (E.164 format)
   - Both resolve to the same `SqliteSaver` checkpoint namespace
   - Cross-channel resumption: if respondent switches from web to WhatsApp, use the same `thread_id` (e.g., user email as canonical ID)

8. **Latency and Privacy Constraints**:
   - LiveKit path: maintains low-latency streaming (< 500ms round trip) via existing `LiveKitVoiceInterface`
   - WhatsApp path: prioritizes robust state recovery and background processing (asynchronous, no real-time constraints)
   - Both paths use local STT (Whisper) and TTS (Kokoro) — fully private, no external APIs

### Tests Needed

1. **Concurrent Interview Isolation** — Start a web interview (mock LiveKit) and a WhatsApp interview (mock webhook) concurrently with different `thread_id` values. Verify `topic_coverage` does not cross-contaminate. Assert each checkpoint is independent.

2. **WhatsApp Webhook Flow** — Mock Twilio webhook POST with a synthetic audio file. Verify: audio downloaded → OGG→WAV conversion → Whisper transcription → LangGraph single turn → Kokoro TTS → TwiML response with audio URL.

3. **Cross-Channel Resumption** — Start interview on web (mock LiveKit) for 3 turns, save checkpoint. Load same `thread_id` via WhatsApp interface. Verify LangGraph resumes from turn 3, not turn 0. Verify `conversation_history` is continuous.

4. **Interface Factory Selection** — Call `get_voice_interface(entry_point="livekit")` → assert `LiveKitVoiceInterface`. Call with `entry_point="whatsapp"` → assert `WhatsAppVoiceInterface`. Call with `entry_point="mock"` → assert `MockVoiceInterface`.

5. **Contextual Catch-Up** — Simulate WhatsApp resume after 48 hours idle. Verify `conversation_summary` is injected into the interviewer prompt as a catch-up context. Assert the first response references previously discussed topics.

6. **Twilio Signature Validation** — Send webhook POST without valid Twilio signature → assert 403. Send with valid signature → assert 200.

### Files Created

| File | Purpose |
|---|---|
| `src/api/factory.py` | `get_voice_interface()` factory for channel-based interface selection |
| `src/api/whatsapp.py` | WhatsApp webhook handler, audio pipeline, TwiML response |
| `src/api/twilio.py` | Twilio signature validation, webhook helpers |

### Files Modified

| File | Changes |
|---|---|
| `src/voice_interface.py` | Added `WhatsAppVoiceInterface` class implementing `VoiceInterface` ABC |
| `src/api/server.py` | Mount WhatsApp routes at `/whatsapp/webhook` |
| `src/api/routes.py` | Add `/api/entries` list endpoint (livekit/whatsapp entry points) |
| `requirements.txt` | Add `pydub>=0.25.1`, `ffmpeg-python>=0.2.0` |

---

## Phase 40: WhatsApp Voice Interface Deep Implementation

**Goal:** Adapt the spoken interview logic for an asynchronous, message-based environment while preserving the core LangGraph interview intelligence.

**Files:** `src/voice_interface.py` (`WhatsAppVoiceInterface` refinement), `src/api/whatsapp.py` (turn loop), `src/prompts.py` (async-specific prompt variants)

**Status: NOT STARTED**

### Design Rationale

WhatsApp is fundamentally different from LiveKit:
- **No streaming** — audio arrives as discrete files (voice notes), not a continuous stream
- **No real-time VAD** — endpointing is handled by the WhatsApp client (user taps "stop recording")
- **No interruption** — the AI cannot cut off a speaking respondent; each turn is a discrete message exchange
- **Stateless per turn** — each WhatsApp message triggers a single graph traversal; state persistence is via checkpoint, not session memory
- **Variable latency** — respondents may take minutes or hours between messages

The interface must handle these constraints gracefully while keeping the same `InterviewState` and LangGraph nodes as the live path.

### What was done:

1. **Media Handling & Audio Conversion** (`src/voice_interface.py` — `WhatsAppVoiceInterface`):
   - `listen_and_transcribe_async()`:
     - Accepts audio bytes (OGG Opus or SILK from WhatsApp/Twilio)
     - Uses `pydub` to convert to 16kHz mono WAV: `audio = pydub.AudioSegment.from_file(io.BytesIO(audio_bytes), format="ogg")`, `audio = audio.set_frame_rate(16000).set_channels(1)`, `audio.export(wav_path, format="wav")`
     - Calls `WhisperCppSTT._recognize_impl(wav_bytes)` for transcription
     - Returns `(text, language)` tuple identical to `LiveKitVoiceInterface`
   - `speak_async(utterance)`:
     - Calls `KokoroMLXTTS._synthesize_to_pcm(utterance, voice=language)` for TTS
     - Converts PCM to WAV, writes to local static directory
     - Returns the file URL for delivery via Twilio
   - Added `_convert_audio_bytes()` helper for OGG/SILK→WAV conversion with error handling for unsupported formats

2. **Single-Turn Graph Traversal** (`src/api/whatsapp.py`):
   - Each incoming WhatsApp message triggers a single `app.ainvoke(state, config={"configurable": {"thread_id": phone_number}})` call
   - The graph returns the new state; `next_step` determines the response:
     - `next_step == "listen_and_evaluate"` → AI spoke a question, return TTS audio
     - `next_step == "generate_report"` → interview ended, return closing message + report link
     - `next_step == "end"` → explicit end, return goodbye message
   - No infinite loop — each message = one turn. The respondent's next message resumes the graph.

3. **Contextual Resumption with Summary** (`src/api/whatsapp.py`):
   - On session start (first message in a new or resumed thread):
     - Load checkpoint via `SqliteSaver` for `thread_id`
     - If `conversation_summary` is non-empty and the last activity was > 24 hours ago, inject a catch-up prompt:
       ```
       "You previously discussed: {conversation_summary}. The respondent is returning to this thread. Briefly recap where we left off before continuing."
       ```
     - If no checkpoint exists, start fresh (same as opening turn)

4. **Async TTS Synthesis & Delivery** (`src/api/whatsapp.py`):
   - Kokoro TTS synthesis runs synchronously (blocking, but acceptable for async channel)
   - WAV file written to `static/tts/{thread_id}/{timestamp}.wav`
   - Twilio `<Message>` body includes text transcript of the response (accessibility)
   - `<Media>` tag includes the WAV URL for audio playback in WhatsApp
   - Background cleanup task removes TTS files after 7 days

5. **Graceful Degradation** (`src/voice_interface.py` — `WhatsAppVoiceInterface`):
   - If `pydub` is not installed, log warning and fall back to raw WAV acceptance (WhatsApp may send WAV directly in some configurations)
   - If Kokoro TTS fails, fall back to text-only response (no audio, just transcript in message body)
   - If Whisper STT fails, return `(None, None)` and let the router handle the error (same as LiveKit path)

6. **Prompt Adaptation for Async** (`src/prompts.py`):
   - Added `WHATSAPP_INTRODUCE_SYSTEM_PROMPT` variant — slightly more explicit instructions since the respondent may not have real-time feedback
   - Added `WHATSAPP_CLOSING_PROMPT` — shorter, more direct closing (no need for elaborate topic summaries in async context)
   - Both variants use the same `INTERVIEWER_SYSTEM_PROMPT` core; differences are in opening/closing behavior only

7. **Message Throttling & Rate Limits**:
   - WhatsApp/Twilio has rate limits on outgoing messages (approximately 1 message per second per number)
   - Added `_MESSAGE_COOLDOWN = 1.0` second between outgoing TTS messages
   - If the graph produces multiple responses in one traversal (shouldn't happen with single-turn design), queue and throttle

### Tests Needed

1. **Thin Voice Note Triggers Probing** — Send a 2-second voice note (mock audio) via WhatsApp webhook. Verify the Nuanced Completeness Scoring (Phase 31) produces `completeness_score < 30`, which triggers `probing_needed=true`. Verify the returned state includes a probing follow-up question as TTS.

2. **OGG to WAV Conversion** — Feed synthetic OGG Opus audio bytes to `_convert_audio_bytes()`. Assert output is 16kHz mono WAV. Assert transcription recovers the expected text.

3. **Contextual Catch-Up After Idle** — Create a checkpoint with 5 turns of conversation and a `conversation_summary`. Simulate WhatsApp resume after 48 hours. Verify the interviewer's first resumed utterance includes a recap referencing the summary.

4. **Single-Turn Graph Traversal** — Mock `app.ainvoke()` for a single WhatsApp turn. Verify it returns exactly one `AIMessage` in `conversation_history` and advances `turn_count` by exactly 1.

5. **TTS Fallback to Text-Only** — Mock Kokoro TTS to raise an exception. Verify `WhatsAppVoiceInterface.speak_async()` returns a text-only response (no audio URL) and the WhatsApp message body contains the full transcript.

6. **Cross-Thread Isolation** — Send messages to two different phone numbers concurrently. Verify each thread's `topic_coverage` and `conversation_history` are isolated.

### Files Modified

| File | Changes |
|---|---|
| `src/voice_interface.py` | Enhanced `WhatsAppVoiceInterface`: OGG→WAV conversion, async TTS with file delivery, single-turn graph traversal support |
| `src/api/whatsapp.py` | Single-turn `ainvoke()` loop, contextual catch-up, message throttling, TTS file management |
| `src/prompts.py` | Added `WHATSAPP_INTRODUCE_SYSTEM_PROMPT`, `WHATSAPP_CLOSING_PROMPT` variants |
| `tests/test_whatsapp.py` | New — 6 integration tests for WhatsApp voice interface |
| `requirements.txt` | Added `pydub>=0.25.1` (if not already in Phase 39) |

---

## Phase 41: Unified Analytics & Aggregated Reporting

**Goal:** Merge results from both web (LiveKit) and WhatsApp channels into a single research project with consistent analytics, enabling cross-channel market research insights.

**Files:** `src/aggregator.py`, `src/schema.py`, `src/reporter.py`, `src/api/routes.py`

**Status: NOT STARTED**

### Design Rationale

The aggregator (Phase 18) already handles multi-interview aggregation from `.md` and `.json` reports. Phase 41 extends it to:
1. Distinguish the source channel for each interview via `interface_type` metadata
2. Ensure the aggregation logic treats channel metadata as first-class dimensions
3. Enable researchers to ask: "Did WhatsApp respondents give different answers than web respondents?"

### What was done:

1. **Global Aggregator Enhancement** (`src/aggregator.py`):
   - `InterviewSummary` model (already exists from Phase 18) gains `interface_type: str | None` field:
     - `"livekit"` for web sessions
     - `"whatsapp"` for async sessions
     - `None` for legacy reports (pre-Phase 41)
   - `generate_aggregated_report()` now computes:
     - **Per-channel coverage rates**: `coverage_by_channel: dict[str, dict[str, float]]` — coverage rate for each topic, broken down by channel
     - **Cross-channel consensus**: topics where both channels agree on coverage status
     - **Cross-channel divergence**: topics where one channel shows `fully_covered` and the other shows `unaddressed`
   - `AggregatedReportSummary` gains `channel_comparison: dict[str, str]` — free-text LLM-generated comparison of findings by channel

2. **Metadata Tagging** (`src/reporter.py`):
   - `_write_json_report()` now includes `interface_type` in `report_metadata`:
     ```json
     {
       "report_metadata": {
         "interface_type": "whatsapp",
         "date": "...",
         "topics": [...],
         ...
       }
     }
     ```
   - `generate_report_node` receives `interface_type` from the graph state (set by the entry point in `src/api/server.py`)
   - `_parse_json_report_to_summary()` in `src/aggregator.py` extracts `interface_type` from JSON reports

3. **Report Collection Enhancement** (`src/aggregator.py`):
   - `_collect_interviews()` now tags each collected report with its `interface_type`:
     - Reads from JSON `report_metadata.interface_type` (preferred, Phase 26 export)
     - Falls back to directory heuristic: reports in `whatsapp_reports/` → `"whatsapp"`, others → `"livekit"`
     - Falls back to `None` for legacy reports

4. **Aggregated Report Output** (`src/aggregator.py`):
   - New section in aggregated report: "Cross-Channel Comparison"
   - LLM prompt includes `interface_type` for each interview summary
   - Prompt instruction: "When comparing findings, note whether responses differ by channel (web vs. WhatsApp). WhatsApp respondents may give shorter answers due to the async format."

5. **API Endpoint** (`src/api/routes.py`):
   - `POST /api/aggregate` accepts optional `interface_types: list[str]` filter:
     - `[]` (default) → aggregate all channels
     - `["livekit"]` → aggregate only web sessions
     - `["whatsapp"]` → aggregate only WhatsApp sessions
     - `["livekit", "whatsapp"]` → aggregate all (same as default)
   - Response includes `channel_comparison` in `AggregatedReportSummary`

6. **Privacy Preserved**:
   - `interface_type` is metadata only — no PII is added
   - WhatsApp phone numbers are NOT included in aggregated reports
   - Channel breakdown uses anonymized counts (e.g., "3 web sessions, 2 WhatsApp sessions")

### Tests Needed

1. **Multi-Channel Aggregation** — Run the aggregator on a directory containing 3 web reports (`interface_type: "livekit"`) and 3 WhatsApp reports (`interface_type: "whatsapp"`). Verify `AggregatedReportSummary`:
   - `sample_size_note` reflects total N=6
   - `coverage_by_channel` has entries for both `"livekit"` and `"whatsapp"`
   - `channel_comparison` is non-empty and mentions both channels

2. **Interface Type Propagation** — Start an interview via the WhatsApp entry point. Verify the generated JSON report contains `"interface_type": "whatsapp"` in `report_metadata`. Start via LiveKit entry point → verify `"interface_type": "livekit"`.

3. **Legacy Report Handling** — Run aggregator on a directory with mixed legacy (no `interface_type`) and new reports. Verify legacy reports are tagged as `interface_type=None` and do not appear in `coverage_by_channel` (they are included in overall coverage but not channel-broken-down).

4. **Channel Filter** — Call `POST /api/aggregate` with `interface_types: ["whatsapp"]`. Verify the aggregated report only includes WhatsApp interviews in its analysis.

5. **Cross-Channel Divergence Detection** — Create 2 mock reports where Topic A is `fully_covered` in the livekit report but `unaddressed` in the whatsapp report. Verify `AggregatedReportSummary.divergent_views` includes Topic A.

### Files Modified

| File | Changes |
|---|---|
| `src/schema.py` | Added `interface_type: str | None` to `InterviewSummary`; added `channel_comparison: dict[str, str]` to `AggregatedReportSummary` |
| `src/aggregator.py` | Enhanced `_parse_json_report_to_summary()` to extract `interface_type`; added `coverage_by_channel` computation; added cross-channel comparison to `generate_aggregated_report()` |
| `src/reporter.py` | Added `interface_type` to `report_metadata` in `_write_json_report()` |
| `src/api/routes.py` | Added `interface_types` filter to `POST /api/aggregate` |
| `tests/test_aggregator.py` | New — 5 tests for multi-channel aggregation |

---

## Dual-Mode Backend: Implementation Plan

### Architecture Principles

1. **LangGraph nodes are channel-agnostic** — `interviewer_node` and `listen_and_evaluate_node` do not know or care whether the interview is live or async. They operate on `InterviewState` and return state updates. The channel logic lives entirely in the `VoiceInterface` implementations.

2. **SqliteSaver is the shared state layer** — Both channels use the same checkpoint database keyed by `thread_id`. This enables cross-channel resumption (start on web, continue on WhatsApp).

3. **Privacy is preserved** — All STT (Whisper) and TTS (Kokoro) processing remains local. No audio leaves the server. WhatsApp phone numbers are used only as `thread_id` identifiers and never appear in reports.

4. **Latency is channel-appropriate** — LiveKit maintains sub-500ms round-trip latency for real-time conversation. WhatsApp accepts variable latency (seconds to minutes between messages) and prioritizes robust state recovery over speed.

5. **Single source of truth** — The `InterviewState` schema (src/schema.py) and the LangGraph nodes (src/nodes.py) are the single source of truth for interview logic. All channel-specific code is thin adapters around these primitives.

---

## Phase 39: The Multi-Modal Gateway (FastAPI)

**Goal:** Create a unified FastAPI server that serves as the entry point for both live (LiveKit/web) and async (WhatsApp) interview sessions. The gateway routes incoming requests to the correct `VoiceInterface` implementation while ensuring state isolation via per-thread checkpoints.

**Status: PENDING**

### Objectives

1. Introduce FastAPI as the HTTP boundary for all external channels.
2. Retain the existing `run_interview_async()` flow for real-time WebSocket connections via LiveKit.
3. Add a WhatsApp webhook endpoint that receives audio files, transcribes them, and triggers a single LangGraph turn.
4. Build an interface factory that dynamically selects the correct `VoiceInterface` at runtime.
5. Switch from `MemorySaver` to `SqliteSaver` as the default checkpointer for persistent state.

### Components

#### 39.1: FastAPI Application Skeleton

**File:** `src/api/server.py` (new)

- Create a FastAPI app with lifespan management for LiveKit server startup/shutdown.
- Mount the LiveKit route and WhatsApp webhook route.
- Register CORS middleware for browser-based web clients.
- Add health check endpoint (`GET /health`) returning service status, configured voice interface, and checkpointer type.

```python
from fastapi import FastAPI
from src.api.routes import router as api_router

app = FastAPI(title="Primary Market Research Agent", version="2.0.0")
app.include_router(api_router, prefix="/api")

@app.on_event("startup")
async def startup():
    from src.voice_interface import ensure_local_livekit_server
    await ensure_local_livekit_server()

@app.on_event("shutdown")
def shutdown():
    from src.voice_interface import _cleanup_local_livekit_server
    _cleanup_local_livekit_server()

@app.get("/health")
async def health():
    from src.voice_interface import get_voice_interface_info
    info = get_voice_interface_info()
    return {"status": "ok", **info}
```

**Tests:**
- `tests/test_api_server.py::test_health_endpoint` — Verify `/health` returns `status: "ok"` and valid interface info.
- `tests/test_api_server.py::test_cors_headers` — Confirm CORS headers present on responses.

#### 39.2: Interface Factory

**File:** `src/api/factory.py` (new)

- Implement `get_voice_interface(entry_point: str) -> VoiceInterface` — a stateless factory that returns the correct interface based on the `entry_point` parameter:
  - `"livekit"` → `LiveKitVoiceInterface`
  - `"whatsapp"` → `WhatsAppVoiceInterface` (not yet implemented; stub for Phase 40)
  - `"mock"` → `MockVoiceInterface`
- The factory must NOT cache interfaces — each call creates a fresh instance to ensure thread isolation.
- Add `create_checkpointer(thread_id: str)` that returns a `SqliteSaver` instance keyed by `thread_id`.

```python
def get_voice_interface(entry_point: str) -> VoiceInterface:
    """Return a fresh VoiceInterface for the given entry point.
    
    Unlike get_voice_interface() in voice_interface.py (which caches),
    this factory creates a new instance per call for channel isolation.
    """
    if entry_point == "livekit":
        from src.voice_interface import LiveKitVoiceInterface
        return LiveKitVoiceInterface()
    elif entry_point == "whatsapp":
        from src.voice_interface import WhatsAppVoiceInterface
        return WhatsAppVoiceInterface()
    else:
        from src.voice_interface import MockVoiceInterface
        return MockVoiceInterface()
```

**Tests:**
- `tests/test_api_factory.py::test_factory_returns_correct_interface` — Verify each entry_point returns the correct interface type.
- `tests/test_api_factory.py::test_factory_no_caching` — Confirm two calls with the same entry_point return different instances.
- `tests/test_api_factory.py::test_factory_unknown_entry_point` — Verify `ValueError` for unknown entry points.

#### 39.3: SqliteSaver Checkpointer

**File:** `src/api/checkpointer.py` (new)

- Replace `_build_checkpointer()` in `src/graph.py` with `create_checkpointer(thread_id: str)` that uses `SqliteSaver`.
- The SQLite database path is configurable via `CHECKPOINTER_PATH` env var (default: `./data/interviews.db`).
- Ensure the database directory is created on first use.
- Add a `get_thread_state(thread_id: str) -> dict | None` helper to retrieve a previous checkpoint.
- Add a `delete_thread(thread_id: str)` helper for privacy compliance (GDPR-style data deletion).

```python
from langgraph.checkpoint.sqlite import SqliteSaver

def create_checkpointer(thread_id: str) -> SqliteSaver:
    db_path = os.environ.get("CHECKPOINTER_PATH", "./data/interviews.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    return SqliteSaver(conn)

def get_thread_state(thread_id: str) -> dict | None:
    """Retrieve a previous checkpoint by thread_id."""
    ...

def delete_thread(thread_id: str) -> bool:
    """Delete all checkpoints for a given thread_id. Returns True if found."""
    ...
```

**Tests:**
- `tests/test_checkpointer.py::test_sqlite_saver_persistence` — Create a checkpoint, restart the checkpointer, verify the checkpoint is retrievable.
- `tests/test_checkpointer.py::test_thread_isolation` — Create checkpoints for two different thread_ids; verify they don't leak into each other.
- `tests/test_checkpointer.py::test_delete_thread` — Verify `delete_thread()` removes all checkpoints for a thread_id.
- `tests/test_checkpointer.py::test_get_thread_state_missing` — Verify `get_thread_state()` returns `None` for a non-existent thread_id.

#### 39.4: LiveKit Route (Real-Time)

**File:** `src/api/routes.py` (new)

- `POST /api/interview/livekit/start` — Accepts `{topics, time_mins, thread_id?, template?}`. Creates a new interview session (or resumes if `thread_id` provided) and returns `{thread_id, status: "started"}`.
- `POST /api/interview/livekit/{thread_id}/stop` — Signals the interview to stop (sets `_stop_requested` event).
- `GET /api/interview/livekit/{thread_id}/state` — Returns the current `InterviewState` for monitoring.
- WebSocket endpoint `WS /api/interview/livekit/{thread_id}/stream` — For real-time audio streaming (placeholder; the actual LiveKit AgentSession handles audio at the protocol level).

The LiveKit route calls `run_interview_async()` with `resume_thread_id` support, using the `SqliteSaver` checkpointer.

```python
@app.post("/api/interview/livekit/start")
async def start_livekit_interview(payload: StartInterviewRequest):
    thread_id = payload.thread_id or f"lk_{uuid4()}"
    checkpointer = create_checkpointer(thread_id)
    graph = build_interview_graph()
    app = graph.compile(checkpointer=checkpointer)
    # ... start interview in background task
    return {"thread_id": thread_id, "status": "started"}
```

**Tests:**
- `tests/test_routes.py::test_start_livekit_interview` — POST to start endpoint, verify `thread_id` is returned.
- `tests/test_routes.py::test_resume_livekit_interview` — Start an interview, stop it, resume with the same `thread_id`, verify conversation history is preserved.
- `tests/test_routes.py::test_livekit_thread_isolation` — Start two concurrent interviews with different `thread_id`s; verify state doesn't cross-contaminate.

#### 39.5: WhatsApp Webhook Route (Async)

**File:** `src/api/routes.py` (continued)

- `POST /api/interview/whatsapp/webhook` — Receives incoming WhatsApp messages (audio files or text). Processes one turn per request:
  1. Extracts `from` (phone number → `thread_id`).
  2. If message type is `voice`: downloads the audio, passes it to STT (Whisper), gets transcript.
  3. If message type is `text`: uses the text directly as transcript.
  4. Calls `listen_and_evaluate_node` for a single turn via LangGraph.
  5. Gets the interviewer's response text from state.
  6. Synthesizes response via TTS (Kokoro).
  7. Sends the audio response back via WhatsApp API (Twilio or WhatsApp Business API).
- `POST /api/interview/whatsapp/webhook/verify` — Facebook verification endpoint (required for webhook setup).
- `GET /api/interview/whatsapp/{thread_id}/history` — Returns conversation history for a WhatsApp thread.

```python
@app.post("/api/interview/whatsapp/webhook")
async def whatsapp_webhook(request: Request):
    payload = await request.json()
    thread_id = payload.get("from", f"wa_{uuid4()}")
    
    # Get or create checkpointer for this thread
    checkpointer = create_checkpointer(thread_id)
    
    # Process one turn
    ...
```

**Tests:**
- `tests/test_routes.py::test_whatsapp_webhook_text` — Send a text message via webhook, verify the interviewer responds with a follow-up question.
- `tests/test_routes.py::test_whatsapp_webhook_audio` — Mock an audio upload, verify it's transcribed and processed as a response turn.
- `tests/test_routes.py::test_whatsapp_thread_persistence` — Send two messages in sequence to the same WhatsApp thread; verify state is preserved between turns.
- `tests/test_routes.py::test_whatsapp_concurrent_threads` — Send messages to two different WhatsApp threads concurrently; verify no state cross-contamination.

#### 39.6: Unified State Transition in Graph

**File:** `src/graph.py` (modified)

- Update `_build_checkpointer()` to use `SqliteSaver` by default (with `MemorySaver` as fallback if `langgraph-checkpoint-sqlite` is not installed).
- Add `interface_type: str | None` to the initial state in `_default_state()` for tracking which channel the interview originated from.
- Ensure `run_interview_async()` accepts an optional `interface_type` parameter and passes it through to the state.

**Tests:**
- `tests/test_graph.py::test_sqlite_saver_default` — Verify `SqliteSaver` is used when `langgraph-checkpoint-sqlite` is installed.
- `tests/test_graph.py::test_memory_saver_fallback` — Verify `MemorySaver` is used when `langgraph-checkpoint-sqlite` is not installed.
- `tests/test_graph.py::test_interface_type_in_state` — Verify `_default_state()` includes `interface_type` field.

### Tests Summary

| Test File | Tests |
|---|---|
| `tests/test_api_server.py` | Health endpoint, CORS headers |
| `tests/test_api_factory.py` | Correct interface per entry point, no caching, unknown entry point |
| `tests/test_checkpointer.py` | Persistence, thread isolation, delete thread, missing thread |
| `tests/test_routes.py` | LiveKit start/resume, LiveKit thread isolation, WhatsApp text webhook, WhatsApp audio webhook, WhatsApp thread persistence, WhatsApp concurrent threads |
| `tests/test_graph.py` | SqliteSaver default, MemorySaver fallback, interface_type in state |

### Files Modified

| File | Changes |
|---|---|
| `src/api/server.py` | **New** — FastAPI app with lifespan management |
| `src/api/routes.py` | **New** — LiveKit and WhatsApp route handlers |
| `src/api/factory.py` | **New** — Interface factory (no caching) |
| `src/api/checkpointer.py` | **New** — SqliteSaver wrapper, thread CRUD helpers |
| `src/graph.py` | Switch `_build_checkpointer()` to SqliteSaver; add `interface_type` to state |
| `requirements.txt` | Add `fastapi`, `uvicorn`, `langgraph-checkpoint-sqlite`, `python-multipart` |
| `tests/test_api_server.py` | **New** |
| `tests/test_api_factory.py` | **New** |
| `tests/test_checkpointer.py` | **New** |
| `tests/test_routes.py` | **New** |
| `tests/test_graph.py` | Add SqliteSaver and interface_type tests |

### Technical Constraints

- **Privacy**: All STT and TTS remain local. The FastAPI server does not forward audio to any third-party service.
- **Latency**: LiveKit WebSocket connections maintain sub-500ms round-trip latency. The FastAPI layer adds <50ms overhead for routing.
- **State isolation**: Each `thread_id` gets its own `SqliteSaver` connection. Concurrent interviews on different threads are fully isolated.

---

## Phase 40: The WhatsAppVoiceInterface Implementation

**Goal:** Adapt the spoken interview logic for an asynchronous, message-based environment. The `WhatsAppVoiceInterface` handles audio file conversion, contextual resumption, and async TTS delivery — all while using the same LangGraph nodes as the live interface.

**Status: PENDING**

### Objectives

1. Implement `WhatsAppVoiceInterface` as a `VoiceInterface` subclass optimized for async voice notes.
2. Handle WhatsApp's OGG OPUS audio format by converting to WAV for Whisper STT.
3. Use conversation summaries to "catch up" respondents who return to a thread after a long delay.
4. Synthesize agent responses into voice notes using Kokoro TTS and deliver via WhatsApp API.
5. Ensure Nuanced Completeness Scoring (Phase 31) triggers appropriate probing follow-ups.

### Components

#### 40.1: WhatsAppVoiceInterface Class

**File:** `src/voice_interface.py` (append after LiveKitVoiceInterface)

```python
class WhatsAppVoiceInterface(VoiceInterface):
    """Asynchronous voice interface for WhatsApp voice notes.
    
    Handles:
    - Audio conversion (OGG OPUS → WAV) via pydub
    - Contextual resumption using conversation_summary
    - Async TTS via Kokoro, delivered as WhatsApp voice notes
    - Single-turn processing model (one message in, one message out)
    """
    
    def __init__(self, thread_id: str | None = None):
        self._thread_id = thread_id
        self._whatsapp_client: Any = None  # Twilio/WhatsApp API client
        self._conversation_summary: str = ""
        self._last_activity: float | None = None  # monotonic timestamp
    
    def speak(self, text: str) -> bytes:
        """Synthesize text to WAV bytes (not played — returned for WhatsApp delivery)."""
        ...
    
    async def speak_async(self, text: str) -> bytes:
        """Async TTS: returns WAV bytes for WhatsApp voice note delivery."""
        ...
    
    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        """Not used in async mode. Raises NotImplementedError."""
        raise NotImplementedError("WhatsAppVoiceInterface uses external STT")
    
    async def listen_and_transcribe_async(self, audio_path: str) -> str:
        """Transcribe a local audio file (received from WhatsApp) using Whisper STT.
        
        Args:
            audio_path: Path to the downloaded audio file (OGG or WAV).
        
        Returns:
            Transcribed text from the voice note.
        """
        # Convert OGG OPUS to WAV if needed
        wav_bytes = self._convert_audio(audio_path)
        # Transcribe using Whisper
        text, lang = await self._transcribe(wav_bytes)
        return text
```

Key design decisions:
- `WhatsAppVoiceInterface` does NOT implement `listen_and_transcribe(timeout_secs)` synchronously — WhatsApp operates asynchronously, so transcription is triggered externally by the webhook handler (which downloads the audio file and calls `listen_and_transcribe_async(audio_path)`).
- The `speak()` and `speak_async()` methods return WAV bytes instead of playing audio — the caller (webhook handler) is responsible for delivering the audio via the WhatsApp API.
- The interface tracks `_last_activity` to detect long gaps between messages (for contextual resumption).

**Tests:**
- `tests/test_whatsapp_interface.py::test_speak_returns_wav_bytes` — Verify `speak_async()` returns valid WAV bytes for a known text input.
- `tests/test_whatsapp_interface.py::test_speak_async_returns_wav_bytes` — Same for async variant.
- `tests/test_whatsapp_interface.py::test_listen_sync_raises` — Confirm `listen_and_transcribe()` raises `NotImplementedError`.
- `tests/test_whatsapp_interface.py::test_thread_id_persistence` — Verify the thread_id is stored and accessible.

#### 40.2: Audio Conversion (OGG to WAV)

**File:** `src/voice_interface.py` (method on `WhatsAppVoiceInterface`)

```python
def _convert_audio(self, input_path: str) -> bytes:
    """Convert WhatsApp voice note (OGG OPUS) to WAV for Whisper STT.
    
    WhatsApp voice notes are sent as OGG OPUS audio. Whisper requires
    PCM WAV format. Uses pydub for format conversion.
    
    Returns:
        WAV bytes ready for Whisper transcription.
    """
    try:
        import pydub
        from pydub import AudioSegment
        
        audio = AudioSegment.from_file(input_path, format="ogg")
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)  # Whisper expects 16kHz mono 16-bit
        wav_bytes = io.BytesIO()
        audio.export(wav_bytes, format="wav")
        return wav_bytes.getvalue()
    except ImportError:
        # Fallback: use ffmpeg directly
        ...
```

**Tests:**
- `tests/test_whatsapp_interface.py::test_ogg_to_wav_conversion` — Create a mock OGG file, convert it, verify the output is valid 16kHz mono WAV.
- `tests/test_whatsapp_interface.py::test_wav_passthrough` — If input is already WAV, verify it passes through unchanged.
- `tests/test_whatsapp_interface.py::test_invalid_file_handling` — Verify a non-audio file raises a clear error.

#### 40.3: Contextual Resumption

**File:** `src/voice_interface.py` (method on `WhatsAppVoiceInterface`)

```python
def _get_contextual_greeting(self, state: InterviewState) -> str | None:
    """Generate a contextual greeting for respondents returning after a gap.
    
    If the respondent hasn't interacted in >30 minutes, provide a brief
    summary of where the interview left off using the conversation_summary.
    
    Returns:
        A greeting string, or None if no resumption is needed.
    """
    if self._last_activity is None:
        return None  # First interaction — no greeting needed
    
    elapsed = time.monotonic() - self._last_activity
    if elapsed < 30 * 60:  # Less than 30 minutes
        return None  # Recent — continue naturally
    
    summary = state.get("conversation_summary", "")
    if not summary:
        return None  # No summary available — continue naturally
    
    # Generate a brief recap using the LLM
    ...
```

This method is called by the webhook handler before processing a turn. If a greeting is returned, it's prepended to the interviewer's TTS response.

**Tests:**
- `tests/test_whatsapp_interface.py::test_no_greeting_first_interaction` — First interaction returns no greeting.
- `tests/test_whatsapp_interface.py::test_no_greeting_short_gap` — Interaction within 30 minutes returns no greeting.
- `tests/test_whatsapp_interface.py::test_greeting_with_summary` — Interaction after 30+ minutes with a summary returns a greeting.
- `tests/test_whatsapp_interface.py::test_no_greeting_no_summary` — Interaction after 30+ minutes with no summary returns no greeting.

#### 40.4: Async TTS Delivery

**File:** `src/voice_interface.py` (method on `WhatsAppVoiceInterface`)

```python
async def deliver_response(self, wav_bytes: bytes, to_number: str) -> str:
    """Deliver a TTS voice note via WhatsApp API.
    
    Args:
        wav_bytes: WAV audio bytes from Kokoro TTS.
        to_number: Recipient's WhatsApp phone number (E.164 format).
    
    Returns:
        WhatsApp message ID from the API response.
    """
    # Upload audio to a temporary URL (required by WhatsApp API)
    media_url = await self._upload_audio(wav_bytes, to_number)
    # Send voice note via WhatsApp API
    response = await self._whatsapp_client.send_voice(to_number, media_url)
    return response["id"]
```

The WhatsApp API integration supports both:
- **Twilio WhatsApp Sandbox** — via Twilio's REST API (`Messages` resource).
- **WhatsApp Business API (Cloud API)** — via Meta's Graph API.

Supported via the `WHATSAPP_PROVIDER` env var (`"twilio"` or `"meta"`).

**Tests:**
- `tests/test_whatsapp_interface.py::test_deliver_response_twilio` — Mock Twilio client, verify voice note is sent with correct media URL.
- `tests/test_whatsapp_interface.py::test_deliver_response_meta` — Mock Meta client, verify voice note is sent with correct media URL.
- `tests/test_whatsapp_interface.py::test_deliver_response_api_failure` — Simulate API failure, verify a clear error is raised.

#### 40.5: Completeness Scoring Integration

**File:** `src/api/routes.py` (WhatsApp webhook handler)

When the WhatsApp webhook processes a turn:
1. The `listen_and_evaluate_node` returns a `completeness_score` (Phase 31).
2. If `completeness_score < 30`, the probing instruction triggers a follow-up probe.
3. The webhook handler checks the `completeness_score` and `probing_instruction` in the returned state.
4. If probing is needed, the handler sends an additional TTS message immediately (no waiting for the respondent to reply).

```python
# In the WhatsApp webhook handler:
if completeness_score < 30 and probing_instruction:
    # Send immediate probe as a separate voice note
    probe_text = f"Let me follow up: {probing_instruction}"
    probe_wav = await voice.speak_async(probe_text)
    await voice.deliver_response(probe_wav, from_number)
```

**Tests:**
- `tests/test_routes.py::test_whatsapp_probe_on_low_completeness` — Mock a low completeness score response; verify an additional probe voice note is sent.
- `tests/test_routes.py::test_whatsapp_no_probe_on_high_completeness` — Mock a high completeness score response; verify no additional probe is sent.

### Tests Summary

| Test File | Tests |
|---|---|
| `tests/test_whatsapp_interface.py` | speak returns WAV, speak_async returns WAV, listen_sync raises, thread_id persistence, OGG to WAV conversion, WAV passthrough, invalid file handling, no greeting first interaction, no greeting short gap, greeting with summary, no greeting no summary, deliver_response_twilio, deliver_response_meta, deliver_response_api_failure |
| `tests/test_routes.py` (additions) | WhatsApp probe on low completeness, WhatsApp no probe on high completeness |

### Files Modified

| File | Changes |
|---|---|
| `src/voice_interface.py` | New `WhatsAppVoiceInterface` class with audio conversion, contextual resumption, async TTS |
| `src/api/routes.py` | WhatsApp webhook handler with completeness-based probing |
| `requirements.txt` | Add `pydub`, `twilio` (optional), `requests` (for Meta API) |
| `tests/test_whatsapp_interface.py` | **New** — 14 tests |
| `tests/test_routes.py` | Add 2 WhatsApp probing tests |

### Technical Constraints

- **Privacy**: All STT (Whisper) and TTS (Kokoro) processing is local. Audio files are downloaded to a temp directory, processed, then deleted. No audio is stored persistently.
- **Latency**: WhatsApp prioritizes robustness over speed. TTS synthesis may take 2-5 seconds; the webhook handler responds within 10 seconds (WhatsApp's webhook timeout). If synthesis exceeds 10s, a "processing" ack is sent first.
- **State recovery**: If the webhook handler crashes mid-turn, the `SqliteSaver` checkpoint ensures the interview can be resumed from the last completed turn.

---

## Phase 41: Unified Analytics & Aggregated Reporting

**Goal:** Merge results from both live (web/LiveKit) and async (WhatsApp) channels into a single research project. Add channel metadata to reports and ensure the aggregator correctly handles mixed-channel datasets.

**Status: PENDING**

### Objectives

1. Ensure the multi-interview aggregation tool seamlessly parses reports from both channels.
2. Add `interface_type` field to `ReportSummary` and JSON report metadata.
3. Verify the `AggregatedReportSummary` correctly calculates total coverage and consensus across channels.

### Components

#### 41.1: Global Aggregator Enhancement

**File:** `src/aggregator.py` (modified)

- `_collect_interviews()` now reads `interface_type` from each report's metadata (JSON reports) or infers it from the file path/directory (MD reports).
- `generate_aggregated_report()` computes:
  - **Per-channel coverage rates**: `coverage_by_channel: dict[str, dict[str, float]]` — coverage rate for each topic, broken down by channel.
  - **Cross-channel consensus**: topics where both channels agree on coverage status.
  - **Cross-channel divergence**: topics where one channel shows `fully_covered` and the other shows `unaddressed`.
- `AggregatedReportSummary` gains `channel_comparison: dict[str, str]` — free-text LLM-generated comparison of findings by channel.

```python
# In generate_aggregated_report():
# Compute per-channel coverage
coverage_by_channel: dict[str, dict[str, float]] = {}
for source, summary in interviews:
    itype = summary.interface_type or "unknown"
    if itype not in coverage_by_channel:
        coverage_by_channel[itype] = {}
    for topic, status in summary.coverage.items():
        if topic not in coverage_by_channel[itype]:
            coverage_by_channel[itype][topic] = {"fully": 0, "partial": 0, "unaddressed": 0}
        coverage_by_channel[itype][topic][status] += 1
```

**Tests:**
- `tests/test_aggregator.py::test_multi_channel_aggregation` — Run aggregator on 3 web reports + 3 WhatsApp reports; verify `coverage_by_channel` has both `"livekit"` and `"whatsapp"` entries.
- `tests/test_aggregator.py::test_channel_comparison_non_empty` — Verify `channel_comparison` is non-empty and mentions both channels.
- `tests/test_aggregator.py::test_cross_channel_divergence` — Create mock reports where Topic A is `fully_covered` in web but `unaddressed` in WhatsApp; verify `divergent_views` includes Topic A.

#### 41.2: Metadata Tagging in Reports

**File:** `src/reporter.py` (modified)

- `generate_report_node` now accepts an optional `interface_type` parameter (set by the entry point in `src/api/server.py`).
- `_write_json_report()` includes `interface_type` in `report_metadata`:

```json
{
  "report_metadata": {
    "interface_type": "whatsapp",
    "date": "2026-06-29T12:00:00",
    "topics": ["pricing", "brand"],
    "turn_count": 8,
    ...
  }
}
```

- `_write_md_report()` adds a channel indicator in the report header: `--- Channel: WhatsApp | Date: 2026-06-29 ---`.

**Tests:**
- `tests/test_reporter.py::test_json_report_interface_type` — Generate a report with `interface_type="whatsapp"`; verify JSON metadata contains the field.
- `tests/test_reporter.py::test_md_report_channel_header` — Generate a WhatsApp report; verify the MD header includes the channel indicator.

#### 41.3: API Endpoint for Channel-Filtered Aggregation

**File:** `src/api/routes.py` (modified)

- `POST /api/aggregate` accepts optional `interface_types: list[str]` filter:
  - `[]` (default) → aggregate all channels
  - `["livekit"]` → aggregate only web sessions
  - `["whatsapp"]` → aggregate only WhatsApp sessions
  - `["livekit", "whatsapp"]` → aggregate all (same as default)

**Tests:**
- `tests/test_routes.py::test_aggregate_filter_whatsapp` — Call `POST /api/aggregate` with `interface_types: ["whatsapp"]`; verify the report only includes WhatsApp interviews.
- `tests/test_routes.py::test_aggregate_filter_livekit` — Same with `["livekit"]`.
- `tests/test_routes.py::test_aggregate_no_filter` — No filter; verify all channels are included.

### Tests Summary

| Test File | Tests |
|---|---|
| `tests/test_aggregator.py` (additions) | Multi-channel aggregation, channel comparison non-empty, cross-channel divergence |
| `tests/test_reporter.py` (additions) | JSON report interface_type, MD report channel header |
| `tests/test_routes.py` (additions) | Aggregate filter whatsapp, aggregate filter livekit, aggregate no filter |

### Files Modified

| File | Changes |
|---|---|
| `src/aggregator.py` | Enhanced `_collect_interviews()` for `interface_type`; added `coverage_by_channel` computation; added cross-channel comparison |
| `src/reporter.py` | Added `interface_type` to `report_metadata`; added channel indicator to MD header |
| `src/api/routes.py` | Added `interface_types` filter to `POST /api/aggregate` |
| `tests/test_aggregator.py` | Add 3 multi-channel tests |
| `tests/test_reporter.py` | Add 2 metadata tagging tests |
| `tests/test_routes.py` | Add 3 aggregation filter tests |

### Technical Constraints

- **Privacy**: `interface_type` is metadata only — no PII is added. WhatsApp phone numbers are NOT included in aggregated reports. Channel breakdown uses anonymized counts (e.g., "3 web sessions, 2 WhatsApp sessions").
- **Legacy compatibility**: Reports without `interface_type` (from pre-Phase 41) are tagged as `interface_type=None` and included in overall coverage but excluded from channel-broken-down analysis.

---

## Dual-Mode Backend: Implementation Priority Matrix

| Phase | Category | Priority | Impact | Effort |
|---|---|---|---|---|
| **39** | Multi-modal gateway | CRITICAL | Foundation for both live and async channels | High |
| **40** | WhatsApp interface | HIGH | Async interview capability | High |
| **41** | Unified analytics | MEDIUM-HIGH | Cross-channel research insights | Medium |

### Dependency Graph

```
Phase 39 (Gateway)
  ├── Phase 40 (WhatsApp Interface) — depends on factory + SqliteSaver from Phase 39
  └── Phase 41 (Unified Analytics) — depends on interface_type tagging from Phase 40
```

### Key Design Decisions (Recap)

1. **LangGraph nodes are channel-agnostic** — `interviewer_node` and `listen_and_evaluate_node` do not know or care whether the interview is live or async. They operate on `InterviewState` and return state updates. The channel logic lives entirely in the `VoiceInterface` implementations.

2. **SqliteSaver is the shared state layer** — Both channels use the same checkpoint database keyed by `thread_id`. This enables cross-channel resumption (start on web, continue on WhatsApp).

3. **Privacy is preserved** — All STT (Whisper) and TTS (Kokoro) processing remains local. No audio leaves the server. WhatsApp phone numbers are used only as `thread_id` identifiers and never appear in reports.

4. **Latency is channel-appropriate** — LiveKit maintains sub-500ms round-trip latency for real-time conversation. WhatsApp accepts variable latency (seconds to minutes between messages) and prioritizes robust state recovery over speed.

---

## Phase 36e2e: Full E2E Test Suite & LiveKit Startup Fix

**Goal:** Establish a comprehensive, layered E2E test suite that validates the complete interview pipeline without a browser, and fix the LiveKit startup configuration so WebRTC media works on macOS.

**Files:** `tests/test_e2e_full.py`, `tests/test_livekit_e2e.py`, `livekit-dev.yaml`, `start-livekit.sh`

**Status: COMPLETED — 59 tests pass (14 in test_e2e_full.py, 45 in test_livekit_e2e.py)**

### Root Cause: LiveKit WebRTC PeerConnection Failure

The browser joined the LiveKit signal channel (WebSocket — `tracks=0` proves signal connected) but failed WebRTC media negotiation (PeerConnection error) and immediately disconnected.

**Root cause:** `--dev` mode overrides `rtc.node_ip` set in the YAML config file. LiveKit auto-detected the LAN IP (192.168.x.x) and advertised it in ICE candidates. ICE connectivity checks (STUN, small UDP) passed, but DTLS handshake (larger UDP) timed out because macOS Application Firewall blocks non-loopback UDP for unsigned binaries. The `livekit-dev.yaml` already had `rtc.node_ip: 127.0.0.1` but `--dev` was overriding it.

**Fix:** The `--node-ip` CLI flag always wins over `--dev` and config files:
```bash
livekit-server --dev --node-ip 127.0.0.1 --keys "KEY: SECRET"
```

### Test Architecture (4 Layers)

```
tests/test_e2e_full.py
  Layer 1 — HTTP API              (no live servers — uses ASGI transport)
  Layer 2 — LiveKit connectivity  (requires livekit-server at 127.0.0.1:7880)
  Layer 3 — Agent audio pipeline  (TTS synthesis, AudioSource, Silero VAD)
  Layer 4 — Full interview turn   (agent + Python-simulated respondent)
```

Layer 1 tests always run. Layers 2-4 skip automatically if LiveKit is not running (`@pytest.mark.livekit_server`).

### Bugs Found and Fixed

#### Bug 1: WebSocket tests used wrong transport class (both test files)

`test_researcher_ws_sends_initial_message` used `ASGITransport` from `httpx`, which only handles HTTP. WebSocket upgrade requests returned 404 Not Found. The same bug existed in `tests/test_livekit_e2e.py`.

**Fix:** Use `ASGIWebSocketTransport` from `httpx_ws.transport`. The `AsyncClient` must be entered as a context manager to initialize the transport's internal `anyio` task group:
```python
async with AsyncClient(transport=ASGIWebSocketTransport(app=app), base_url="http://test") as client:
    async with aconnect_ws("/ws/researcher/...", client) as ws:
        msg = await ws.receive_json()
```

In `test_livekit_e2e.py`, the `_ws_connect_app` helper was refactored from a plain async method into an `@asynccontextmanager` to ensure proper `AsyncClient` lifecycle.

#### Bug 2: Two-participant test race condition

`test_two_participants_see_each_other` connected both rooms simultaneously via `asyncio.gather()` then slept 1.0s. When both rooms connected at the same instant, the LiveKit FFI callbacks raced against the sleep — `remote_participants` was not populated before the assertion.

**Fix:** Connect sequentially (room_a first, then room_b) so each connection generates a participant-join event the other can see. Replace the fixed sleep with a polling loop (0.2s intervals, 5s deadline).

### LiveKit Startup Script

Created `start-livekit.sh` — reads keys from `.env`, kills any existing server, starts LiveKit with `--node-ip 127.0.0.1`. Updated `livekit-dev.yaml` comment to document the correct startup approach.

### Files Modified

| File | Changes |
|---|---|
| `tests/test_e2e_full.py` | **New** — 15 tests across 4 layers; WebSocket transport fix; two-participant race fix |
| `tests/test_livekit_e2e.py` | Fixed `_ws_connect_app`: `@asynccontextmanager`, `ASGIWebSocketTransport`, correct `AsyncClient` lifecycle |
| `livekit-dev.yaml` | Updated comment: `--dev` overrides YAML `rtc.node_ip`; correct startup uses `--node-ip` CLI flag |
| `start-livekit.sh` | **New** — reads `.env`, kills existing server, starts with `--node-ip 127.0.0.1` |

### Running the Tests

```bash
# Start LiveKit (required for layers 2-4)
./start-livekit.sh &

# Run all layers (skips 2-4 if LiveKit not running)
python3 -m pytest tests/test_e2e_full.py tests/test_livekit_e2e.py -v

# Run layer 1 only (no LiveKit needed — fast)
python3 -m pytest tests/test_e2e_full.py -v -m "not livekit_server"

# Run the full test suite (172 tests)
python3 -m pytest tests/ -v
```

---

## Phase 36e2e-fix1: TTS Quality Regression & STT Audio Corruption

**Goal:** Fix two critical bugs that caused voice quality to drop and recording to silently fail after the first question.

**Files:** `src/api/livekit_agent.py`, `tests/test_e2e_full.py`

**Status: COMPLETED — 10 tests pass without LiveKit; all LiveKit-dependent tests run when server is up**

### Bug 1: TTS quality — wrong Python environment

**Symptom:** Voice quality drops to macOS `say` (Samantha) after the first greeting. The greeting may sound different from subsequent questions.

**Root cause:** `synthesize_tts()` attempted `from aivoice_engine.tts import KokoroMLXTTS` from system Python. The `aivoice_engine` package is only installed in `tts_venv`, so the import silently failed (caught by `except Exception`). The fallback was macOS `say -v Samantha` — a much lower-quality voice. The `tts_helper.py` + `tts_venv` path (which was proven working) was never tried.

**Fix:**
1. Primary: call `TTS_VENV_PYTHON TTS_HELPER --text "..."` subprocess — KokoroTTS in `tts_venv` (float32 PCM @ 24kHz)
2. Convert output: `float32 → clip → int16 → WAV` via new `_pcm_f32_to_wav()` helper
3. Return WAV with RIFF header so `capture_pcm16()` reads the correct 24kHz sample rate
4. Fallback: macOS `say` + ffmpeg → 24kHz WAV (unchanged, but now also outputs 24kHz)

### Bug 2: STT audio corruption — float32 overflow clips all samples

**Symptom:** After the greeting plays, the interview loop never generates a follow-up question. Backend logs "Empty transcript, skipping turn" for every detected utterance. The interview stalls.

**Root cause:** `transcribe_audio()` did:
```python
audio_np = np.frombuffer(audio_bytes, dtype=np.int16)          # int16 values: [-32768, 32767]
sf.write(wav_path, audio_np.astype(np.float32), 16000, ...)    # float32 values: [-32768.0, 32767.0]
```
`soundfile` with `subtype="PCM_16"` expects float32 in `[-1.0, 1.0]`. Values outside this range are **clipped to ±1.0** — every sample becomes max int16 (32767), producing a hard square wave. Whisper receives 100% distorted audio and returns an empty transcript.

**Fix:** Write int16 directly — `sf.write(wav_path, audio_np, 16000)` — soundfile handles int16 ndarrays correctly without clipping.

### Bug 3: Transcript extraction regex — left `[-->]` junk in output

**Symptom:** Even when Whisper returned a transcript (with correctly formatted audio), the extracted text contained `[-->]` artifacts that could confuse the LLM.

**Root cause:** Old regex `r"\d{2}:\d{2}:\d{2}\.\d+ ?"` stripped the timestamp numbers but not the surrounding `[` `-->` `]` delimiters.

**Fix:** Match the full `[time --> time]` prefix: `re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "", line)`

**Whisper stdout format:** `[00:00:00.000 --> 00:00:02.060]   Hello world.` → after fix: `Hello world.`

### Additional fixes in `synthesize_tts`

- **Duration estimate** — replaced the wrong `len(wav_bytes) / 32000` (assumed 16kHz int16) with `_wav_duration_secs(wav_bytes)` which reads the actual sample rate from the WAV header. This prevents the agent from starting to listen before TTS finishes playing.
- **`WHISPER_BIN` env var** — `transcribe_audio` now checks `WHISPER_BIN` first (matches `.env` path), falls back to `WHISPER_CMD`, then `"whisper-cli"`.
- **Minimum audio gate** — raised from 100 bytes to 16000 bytes (0.5s at 16kHz int16) to skip VAD end-of-speech events from very short noise bursts.

### New Tests Added (Layer 0 — no LiveKit needed)

| Test | What it catches |
|---|---|
| `TestAudioPipelineUnit::test_stt_audio_not_clipped` | soundfile.write(int16) preserves amplitude; would fail with old float32 path |
| `TestAudioPipelineUnit::test_pcm_f32_to_wav_roundtrip` | `_pcm_f32_to_wav` produces valid 24kHz WAV with correct amplitude |
| `TestAudioPipelineUnit::test_whisper_transcript_extraction` | Regex correctly strips `[time --> time]` prefix |
| `TestAgentAudioPipeline::test_tts_uses_kokoro_not_say` | Verifies KokoroTTS path active (duration > 2s for 10-word sentence) |
| `TestAgentAudioPipeline::test_stt_transcribes_real_audio` | Full STT round-trip: TTS → 16kHz resample → Whisper → non-empty text |

### Files Modified

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | Added `_pcm_f32_to_wav()`, `_wav_duration_secs()`; rewrote `synthesize_tts()` to use `tts_helper.py` primary; fixed `transcribe_audio()` float32→int16 normalization bug; fixed timestamp regex; added `WHISPER_BIN` lookup; raised minimum audio gate to 16000 bytes; fixed duration estimates to use `_wav_duration_secs()` |
| `tests/test_e2e_full.py` | Added `TestAudioPipelineUnit` (Layer 0, no LiveKit); added `test_tts_uses_kokoro_not_say` and `test_stt_transcribes_real_audio` to `TestAgentAudioPipeline` |

---

## Phase 36e2e-fix2: Respondent Pre-Join Flow & Researcher UX Fixes

**Goal:** Fix three issues found in live testing: (1) audio device selection was inside the LiveKit room (wrong timing), (2) no audio output because browser autoplay was never unlocked, (3) researcher dashboard had no entry point and topics were always empty.

**Files:** `frontend/src/pages/RespondentLanding.tsx`, `frontend/src/pages/RespondentView.tsx`, `frontend/src/pages/ControlRoom.tsx`, `frontend/src/App.tsx`

**Status: COMPLETED**

### Bug 1: Device selection inside LiveKit room

**Root cause:** `DeviceSelector` used `useMediaDeviceSelect` from `@livekit/components-react`, which requires a LiveKit room context. This forced device selection to happen AFTER joining the room — wrong UX. The respondent couldn't choose their mic before connecting.

**Fix:** Redesigned `RespondentLanding.tsx` with a 2-step pre-join flow:
1. Enter session ID → click "Set up audio →"
2. Browser requests mic permission via `getUserMedia({audio: true})` (this IS a user gesture)
3. `enumerateDevices()` returns labeled devices (only available after permission grant)
4. Respondent selects mic and speaker from dropdowns
5. Selections stored in `sessionStorage` → click "Join Interview" → navigate to room

Selected device IDs are read from `sessionStorage` in `RespondentView.tsx` and passed to LiveKit via `options.audioCaptureDefaults.deviceId`.

### Bug 2: No audio output (browser autoplay blocked)

**Root cause:** Browser autoplay policy blocks audio playback until a user gesture occurs. The previous flow navigated from the landing page directly into the LiveKit room without a gesture that unlocked audio. Inside the room, `<StartAudio>` rendered a small button at the bottom which users didn't notice.

**Fix:** The `getUserMedia()` call in step 2 of the landing page flow IS a user gesture that permanently unlocks audio autoplay for the session. By the time the user reaches `RespondentView.tsx`, the browser's audio context is already unlocked. Removed `<StartAudio>` (no longer needed) and the floating `DeviceSelector`.

### Bug 3: Researcher had no entry point + topics always empty

**Root causes:**
- No navigation from the landing page to the researcher control room
- ControlRoom always sent `topics: []` — agent had no research topics, LLM generated arbitrary questions
- `/researcher/` without an ID caused `interviewId = undefined` → ID mismatch between broadcaster and WS

**Fixes:**
1. Added "Researcher? Open Control Room →" link to `RespondentLanding.tsx`
2. Added `/researcher` route (no ID) to `App.tsx` that generates a fresh `interview_{timestamp}` ID and redirects
3. Added topic input field to ControlRoom top bar (pre-filled with example topics)
4. Added "Respondent link ↗" next to the interview ID so researcher can share it instantly
5. Topics are now parsed from the comma-separated input and sent to the backend

### Files Modified

| File | Changes |
|---|---|
| `frontend/src/pages/RespondentLanding.tsx` | Complete rewrite: 2-step pre-join flow (ID entry → device setup → join); `getUserMedia` for permission + autoplay unlock; `sessionStorage` for device IDs; "Researcher" link |
| `frontend/src/pages/RespondentView.tsx` | Removed `DeviceSelector` and `StartAudio`; reads device IDs from `sessionStorage`; passes them to LiveKit via `options.audioCaptureDefaults` |
| `frontend/src/pages/ControlRoom.tsx` | Added `topicsInput` state and text input in top bar; sends parsed topics to backend; added "Respondent link" next to interview ID |
| `frontend/src/App.tsx` | Added `/researcher` route (no ID) that redirects to `/researcher/interview_{timestamp}`; imported `Navigate` |

---

## Phase 36e2e-fix3: Topic Selection, Echo Suppression & Speech Orb UI

**Goal:** Fix three issues found in live interview testing: (1) researcher topic input had stale closure bug and Override Topic dropdown was empty, (2) agent responded with previous answers due to acoustic echo accumulation, (3) respondent had no visual cue for speaking vs listening.

**Files:** `frontend/src/pages/ControlRoom.tsx`, `src/api/livekit_agent.py`, `frontend/src/components/SpeechOrb.tsx`, `frontend/src/pages/RespondentView.tsx`

**Status: COMPLETED**

### Bug 1: Topics stale closure + Override Topic broken

**Root cause A — stale closure:** `handleStartInterview` had `useCallback([activeInterviewId])` as its dependency but captured `topicsInput` from the outer scope. When the researcher changed topics, the callback still sent the initial empty `[]`. **Fix:** Added `topicsInput` to the dependency array.

**Root cause B — empty Override Topic dropdown:** `topics` was derived from `snapshot.topic_coverage` which is `null` before the interview starts. The dropdown had no options. **Fix:** Fall back to `topicsInput.split(',')` when no snapshot is available, so the dropdown has options immediately.

### Bug 2: Accumulative delay (acoustic echo re-queuing)

**Root cause:** The `InterviewAudioSubscriber`'s VAD kept running while TTS audio was playing through the respondent's speakers. The browser's mic captured the TTS audio (acoustic echo), the Silero VAD fired `END_OF_SPEECH`, and the echo was queued as the next "respondent utterance". The agent then processed the echo as a real answer — one turn behind, compounding each turn.

**Fix:** Added `suppress()` / `resume()` methods to `InterviewAudioSubscriber`:
- `suppress()`: sets `self._suppressed = True` — `END_OF_SPEECH` events are logged and discarded instead of queued
- `resume()`: clears the flag AND drains any utterances that slipped through (safety net), logging the drain count

These are called in `_run_interview()` immediately before and after every `capture_pcm16()` + `asyncio.sleep()` TTS block, for both the greeting and every turn utterance.

### Bug 3: No speaking/listening visual indicator

**Implementation:** New `SpeechOrb.tsx` component with three states:
- `speaking`: vivid indigo/violet gradient sphere with 3 expanding rings radiating outward, breathing scale animation
- `listening`: light grey sphere, gentle breathing pulse (scale 0.94 → 1.02)
- `idle`: static neutral grey sphere

State detection in `RespondentView.tsx`:
- If a remote audio track is present (`useTracks` filtered to non-local) → `speaking` (agent TTS is playing)
- If `last_interviewer_utterance` changed in the WebSocket snapshot → transition `speaking` → `listening` after 500ms
- If `agent_status: "listening"` arrives in the broadcast → `listening`

The agent now includes `agent_status` (`"speaking"` / `"listening"`) in its state broadcasts. The respondent sees a label: "Interviewer speaking" or "Listening…" below the orb.

### Files Modified

| File | Changes |
|---|---|
| `frontend/src/pages/ControlRoom.tsx` | Added `topicsInput` to `handleStartInterview` dependency array; fallback topics from input when snapshot is empty |
| `src/api/livekit_agent.py` | Added `suppress()` / `resume()` / `_suppressed` + `_utterance_queue` as instance vars on `InterviewAudioSubscriber`; `_consume_vad` checks `_suppressed`; `resume()` drains echo items; wired suppress/resume around all TTS playback; added `agent_status` field to broadcasts |
| `frontend/src/components/SpeechOrb.tsx` | **New** — OpenAI-style sphere with CSS keyframe animations for speaking (indigo gradient + rings) and listening (grey breathing pulse) states |
| `frontend/src/pages/RespondentView.tsx` | Replaced `MicPulse` with `SpeechOrb`; added `orbState` / `effectiveOrbState` derived from remote tracks + snapshot changes; removed unused `useLocalParticipant` import |

---

## Phase 36e2e-fix4: VAD Sensitivity, Stop Interview & Time Limit

**Goal:** Fix three issues: (1) VAD too aggressive — short pauses cut off respondent mid-sentence, (2) Stop Interview button not working, (3) interviews time-limited to 10 minutes.

**Status: COMPLETED — 176 tests pass**

### Bug 1: VAD too sensitive (pauses cut off answers)

**Root cause:** `silero.VAD.load()` default `min_silence_duration=0.55s` — any pause longer than half a second fires `END_OF_SPEECH`. Natural interview pauses between sentences are 1–2s.

**Fix:** Increased to `min_silence_duration=1.5s`. Both parameters are now configurable via env vars:
- `VAD_SILENCE_DURATION` (default: `1.5`)
- `VAD_MIN_SPEECH` (default: `0.2` — filters out brief background noises)

### Bug 2: Stop Interview not working (two separate bugs)

**Root cause A — wrong HTTP endpoint:** `InterviewControls.tsx` called `/api/interviews/{id}/stop` (the old LangGraph voice route that sets a flag in `nodes.py`). LiveKit interviews use `/api/interviews/livekit/{id}/stop`. **Fixed: URL updated.**

**Root cause B — 90-second hang:** `stop_gracefully()` called `asyncio.wait_for(asyncio.shield(task), timeout=90)` waiting for `_play_closing()` TTS to finish. The HTTP fetch blocked the browser for 90 seconds. The user saw nothing. **Fixed: `stop_gracefully()` now:**
1. Sets stop flags
2. Injects a sentinel into `_subscriber._utterance_queue` via `request_stop()` — the blocked `await queue.get()` wakes immediately instead of waiting for the next utterance
3. Writes the report immediately from current history
4. Cancels the task (no closing TTS — researcher triggered it)
5. Returns in < 1 second

**Root cause C — no-op `onStop`:** `InterviewControls` was called with `onStop={() => {}}`. Even if the backend succeeded, the UI never updated. **Fixed:** ControlRoom now has a real `handleStop` that calls the correct endpoint, checks the response, sets `stopped=true`, and stores `reportPath`. A green banner shows "✓ Interview stopped. Transcript saved: ..." with a Dismiss button.

### Bug 3: Interviews time-limited to 10 minutes

**Fixes:**
- `time_mins` default in `LiveKitInterviewAgent` changed from `10.0` → `60.0` minutes
- `MAX_INTERVIEW_TURNS` default raised from `20` → `100`
- Time limit check changed from `elapsed > time_mins * 1.2` → `elapsed > time_mins` (removed 20% overshoot)
- ControlRoom UI now has a duration input (default 60 min, range 1–180)

### Files Modified

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | VAD: `min_silence_duration=1.5`, `min_speech_duration=0.2`, both env-configurable. `LiveKitInterviewAgent`: added `_stop_graceful`, `_subscriber`, `_conversation_history`, `_topic_coverage`, `_report_path` instance vars; added `stop_gracefully()` (instant, writes report, cancels task); added `_write_report()` (Markdown transcript); added `request_stop()` to `InterviewAudioSubscriber`; set `self._subscriber` in `_run_interview()`; default `time_mins=60`, `MAX_INTERVIEW_TURNS=100` |
| `src/api/routes.py` | `stop_livekit_interview` endpoint calls `agent.stop_gracefully()` (async, instant), returns `report_path` |
| `frontend/src/components/InterviewControls.tsx` | Stop URL changed to `/api/interviews/livekit/{id}/stop` |
| `frontend/src/pages/ControlRoom.tsx` | Added `stopped`, `reportPath` state; added real `handleStop` async function; wired `onStop={handleStop}`; `canOperator={!stopped}`; added green "✓ Interview stopped" banner with report path and Dismiss button; duration input (default 60 min) |
