# Primary Market Research Voice Agent — Implementation Plan

## Overview

A LangGraph-based market research interviewer that conducts live spoken interviews in the browser using LiveKit WebRTC for audio. The agent asks open-ended questions, probes shallow answers, tracks topic coverage, and produces a transcript report.

---

## System Architecture

```
Researcher Browser            Respondent Browser
  /researcher/:id               /interview/:id
       │                              │
  Control Room UI               RespondentView
  (topics, start, stop)         (SpeechOrb, device setup)
       │                              │
       └──── WebSocket (/ws/researcher) ◄─────┐
                                              │
                     FastAPI Backend (port 8000)
                     ├── REST: /api/interviews/livekit
                     ├── WS:  /ws/researcher/{id}
                     └── LiveKit Agent (livekit_agent.py)
                                   │
                            LiveKit Server
                            (port 7880, --node-ip 127.0.0.1)
                                   │
                     Silero VAD ──►│◄── WebRTC Audio
                     Whisper STT   │
                     KokoroTTS ───►│
                     LangGraph LLM │
```

### Key Files

| File | Purpose |
|---|---|
| `src/api/server.py` | FastAPI app factory, CORS, static file serving |
| `src/api/routes.py` | REST endpoints: start/stop interview, token generation |
| `src/api/livekit_agent.py` | LiveKit agent: VAD, STT, LLM, TTS pipeline |
| `src/api/livekit_endpoint.py` | JWT token generation for respondent and agent |
| `src/api/websocket.py` | WebSocket broadcaster for researcher real-time state |
| `src/graph.py` | LangGraph compiled interview graph |
| `src/nodes.py` | Graph nodes: interviewer, evaluator, router |
| `src/schema.py` | InterviewState TypedDict and Pydantic output models |
| `src/prompts.py` | LLM prompt templates |
| `frontend/src/pages/ControlRoom.tsx` | Researcher dashboard |
| `frontend/src/pages/RespondentView.tsx` | Respondent interview UI |
| `frontend/src/pages/RespondentLanding.tsx` | Pre-join flow with device selection |
| `frontend/src/components/SpeechOrb.tsx` | Animated orb: speaking / thinking / listening |
| `frontend/src/hooks/useResearcherWS.ts` | WebSocket hook for real-time state |
| `tts_helper.py` | KokoroTTS subprocess (runs in tts_venv Python) |

### How to Run

```bash
# Terminal 1: LiveKit server
./start-livekit.sh

# Terminal 2: FastAPI backend
uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000 --reload

# Terminal 3: React frontend
cd frontend && npm run dev

# Run tests
python3 -m pytest tests/ --timeout=90 -q
```

### Environment Variables (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `LIVEKIT_URL` | LiveKit server URL (must be `127.0.0.1`, not `localhost`) | `ws://127.0.0.1:7880` |
| `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | JWT signing keys | required |
| `WHISPER_BIN` | Path to `whisper-cli` binary | — |
| `WHISPER_MODEL` | Path to `.bin` model file | — |
| `TTS_VENV_PYTHON` | Python in `tts_venv` (has KokoroTTS) | — |
| `TTS_HELPER` | Path to `tts_helper.py` | — |
| `LM_STUDIO_URL` | OpenAI-compatible LLM endpoint | `http://127.0.0.1:1234/v1` |
| `VAD_SILENCE_DURATION` | Silence before END_OF_SPEECH (seconds) | `1.5` |
| `VAD_MIN_SPEECH` | Min speech duration (seconds) | `0.2` |

---

## Foundation: CLI Voice Agent (Phases 1–34)

These phases built the core interview logic that the web layer wraps. All are **COMPLETED**.

| Phase | What was built |
|---|---|
| 1 | `InterviewState` TypedDict, `EvaluatorOutput` and `CoverageUpdate` Pydantic models |
| 2 | `VoiceInterface` ABC with `MockVoiceInterface` and `AIVoiceInterface` (KokoroTTS + Whisper) |
| 3 | LangGraph nodes: `interviewer_node`, `listen_and_evaluate_node`, `route_graph`. LM Studio via `ChatOpenAI` |
| 4 | Compiled graph with `MemorySaver` checkpointer; CLI entry point with `--resume` |
| 5 | Real `aivoice_engine` integration: `tts_helper.py` subprocess, whisper-cli STT |
| 6–9 | Async nodes; `LiveKitVoiceInterface`; Silero VAD replacing RMS-based VAD; `AgentSession` |
| 10–11 | Voice stop command; VAD endpointing fixes (hysteresis, adaptive noise floor) |
| 12–13 | Coverage evaluator improvements; error handling; LLM retry logic (async exponential backoff) |
| 14 | `MemorySaver` checkpointing; annotated state with LangGraph reducers; actual elapsed-time tracking |
| 15–16 | Smart topic selection; structured probing; graduated urgency; VAD config consolidation |
| 17 | 176 unit tests; structured logging; critical bug fix (interviews stopping after 2 turns); speech detection fix |
| 18–19 | Multi-interview aggregation; closing statement; interview flow robustness (probe-limit → topic switch) |
| 20–21 | YAML topic templates; per-topic `min_turns`; semantic coverage matching via `sentence-transformers` |
| 22–23 | LangGraph integration tests; closing statement spoken; 3/4 coverage threshold |
| 24 | Sliding-window history context; periodic LLM summarization |
| 25–27 | Voice stop command ("stop interview"); JSON report export; per-user VAD calibration |
| 28 | SQLite checkpoint persistence design (not activated by default — uses `MemorySaver`) |
| 29–34 | Topic transition phrases; warm-up question; nuanced completeness scoring; async retry; semantic matching |

**Key architectural decisions from this phase:**
- All LLM calls use `ChatOpenAI` pointing at LM Studio (`http://127.0.0.1:1234/v1`)
- Conversation history uses LangGraph's `add_messages` reducer (never drops messages)
- `topic_coverage` reducer never downgrades status (fully → partial is impossible)
- Reports written as both `.md` and `.json`

---

## Phase 35a: Web Backend & Transport Layer

**Status: COMPLETED**

Established the HTTP + WebSocket server the dashboard connects to.

**What was built:**
- `src/api/server.py` — FastAPI app with CORS for `localhost:3000/5173`
- `src/api/routes.py` — REST endpoints: health, interviews CRUD, aggregation trigger
- `src/api/websocket.py` — `StateBroadcaster`: `/ws/researcher/{id}` (full state) and `/ws/respondent/{id}` (lightweight)
- `src/api/auth.py` — JWT/API key auth for researcher access
- WebSocket stability: replaced `asyncio.wait_for(ws.receive())` with plain `await ws.receive()` + separate ping task to avoid Python 3.12+ `asyncio.timeout()` cancellation bug corrupting Starlette WebSocket state

**Files:** `src/api/server.py`, `src/api/routes.py`, `src/api/websocket.py`, `src/api/auth.py`

---

## Phase 36-livekit: WebRTC Migration

**Status: IMPLEMENTED**

Replaced the custom Web Audio API + plain WebSocket audio transport with LiveKit WebRTC.

**Architecture:** The React frontend uses `<LiveKitRoom>` for WebRTC audio I/O. The Python backend runs a LiveKit agent worker that joins the same room, subscribes to the respondent's mic (via Silero VAD), transcribes with Whisper, generates questions via LLM, and publishes TTS audio back.

**Key components built:**
- `src/api/livekit_agent.py` — `LiveKitInterviewAgent`, `InterviewAudioSubscriber` (Silero VAD streaming), `InterviewAudioPublisher` (TTS track), `synthesize_tts` (KokoroTTS via tts_venv), `transcribe_audio` (Whisper)
- `src/api/livekit_endpoint.py` — JWT tokens: respondent (publish + subscribe) and agent (publish + subscribe + admin)
- Frontend `<LiveKitRoom>` with `audio={true}` replacing `ScriptProcessorNode`, `AudioContext`, and raw WebSocket chunks
- `<RoomAudioRenderer />` handles multi-track mixing and autoplay policy

**Why LiveKit over raw WebSocket audio:**
| Problem (WebSocket) | LiveKit solution |
|---|---|
| Manual float32/int16 conversion bugs | WebRTC handles codec and format |
| Custom endpointing (silence timer) | Silero neural VAD |
| Event loop blocking from subprocess I/O | Async WebRTC pipeline |
| Ping/pong keepalive races | LiveKit SDK handles reconnection |

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | New — agent worker, VAD, STT, TTS pipeline |
| `src/api/livekit_endpoint.py` | New — JWT token generation |
| `src/api/server.py` | Added livekit_router |
| `src/api/routes.py` | Added `/api/interviews/livekit` and `/api/interviews/livekit/{id}/stop` |
| `frontend/src/pages/RespondentView.tsx` | `<LiveKitRoom>` replacing Web Audio hooks |
| `frontend/package.json` | Added `@livekit/components-react`, `livekit-client` |
| `requirements.txt` | Added `livekit`, `livekit-api`, `livekit-agents`, `livekit-plugins-silero` |

---

## Phase 36: Respondent UI — Bug Fixes Applied During Development

All fixes below were discovered during live testing and applied iteratively.

### Fix: Respondent mic never published
`<LiveKitRoom audio={true}>` was missing — the SDK doesn't auto-publish without this prop. Also merged two 30s wait loops into a single 60s loop checking both participant presence and mic track.

### Fix: TTS not playing in browser
Three bugs: (1) `capture_pcm16` was `def` not `async def`, so `await source.capture_frame()` was never awaited. (2) Wrong attribute `participant.track_sources` → `participant.track_publications`. (3) Non-existent `room.subscribe()` API call removed.

### Fix: Researcher not receiving state
State broadcast message was missing `{"type": "state", ...}` wrapper. Frontend hook checked `msg.type === 'state'` but the message had no `type` field.

### Fix: Interview URL navigation bug
`handleStartInterview` sent no `interview_id`, so backend generated `interview_{timestamp}` and frontend navigated away. Fixed: pass `interview_id: activeInterviewId` and only navigate if backend assigned a different ID.

### Fix: WebSocket stability (Starlette + Python 3.12+)
`asyncio.wait_for(ws.receive(), timeout)` corrupted Starlette's WebSocket state machine in Python 3.12+. Replaced with plain `await ws.receive()` + a separate `asyncio.create_task(_ping())` every 20 seconds.

### Fix: VAD concurrent tasks
`subscriber.listen()` ran audio push and VAD consumer sequentially. Split into concurrent `asyncio.create_task(_push_frames())` + `asyncio.create_task(_consume_vad())`.

---

## Phase 36e2e: E2E Test Suite & LiveKit Startup Fix

**Status: COMPLETED — 176 tests pass, 1 skipped**

### LiveKit WebRTC PeerConnection Failure
`--dev` mode overrides `rtc.node_ip` from YAML config. LiveKit auto-detected the LAN IP (`192.168.x.x`), DTLS handshake timed out due to macOS Application Firewall blocking non-loopback UDP.

**Fix:** `--node-ip 127.0.0.1` CLI flag always wins over `--dev`. `start-livekit.sh` wraps this correctly.

**`localhost` vs `127.0.0.1`:** macOS resolves `localhost` to `::1` (IPv6) first. Chrome's WebRTC only generates loopback ICE host candidates when the WebSocket signaling connects to `127.0.0.1` explicitly. With `::1`, Chrome uses LAN candidates (`192.168.x.x`) which can't pair with the server's `127.0.0.1:7881` — ICE fails. Changed `LIVEKIT_URL` from `ws://localhost:7880` → `ws://127.0.0.1:7880` everywhere.

### Test Architecture (4 Layers)

| Layer | What it tests | Needs LiveKit |
|---|---|---|
| 0 — Audio unit | WAV encoding, float32 normalization, Whisper regex | No |
| 1 — HTTP API | All REST endpoints via ASGI transport | No |
| 2 — LiveKit connectivity | Room connect, 2-participant visibility, audio track publish | Yes |
| 3 — Agent audio pipeline | TTS synthesis, AudioSource publish, Silero VAD | Yes |
| 4 — Full interview turn | Agent + Python-simulated respondent, greeting audio | Yes |

**Test infrastructure fixes:**
- `asyncio_default_test_loop_scope = session` — shared event loop prevents livekit-rtc Rust FFI from dispatching to closed loops
- `_TTS_CACHE` module dict — KokoroTTS cold-start (~15s) only happens once per session
- `subscriber.request_stop()` — sentinel in utterance queue wakes blocked `async for` immediately for clean test teardown
- Silero VAD explicit `gc.collect()` after test teardown prevents resource locks between tests

**Files:** `tests/test_e2e_full.py`, `tests/test_livekit_e2e.py`, `pytest.ini`, `start-livekit.sh`

---

## Phase 36e2e-fix1: TTS Quality & STT Audio Corruption

**Status: COMPLETED**

### TTS: Wrong Python environment (voice quality degraded)
`synthesize_tts()` tried `from aivoice_engine.tts import KokoroMLXTTS` from system Python. Import failed silently; fell back to macOS `say` (low quality).

**Fix:** Primary path calls `TTS_VENV_PYTHON TTS_HELPER --text "..."` subprocess. Output is float32 PCM at 24kHz; converted via `_pcm_f32_to_wav()` to a RIFF WAV so `capture_pcm16()` reads the sample rate from the header.

### STT: Float32 overflow clipping audio to square wave
```python
# WRONG — soundfile clips float32 > 1.0 to ±1.0 (square wave → Whisper returns "")
sf.write(path, audio_np.astype(np.float32), 16000, ...)

# FIXED — write int16 directly
sf.write(path, audio_np, 16000)
```

### STT: Whisper transcript regex left `[-->]` junk
Old: `re.sub(r"\d{2}:\d{2}:\d{2}\.\d+ ?", "")` — stripped timestamps but left `[-->]`.
New: `re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "")` — strips the full prefix.

### Duration estimate: wrong byte-rate formula
`len(wav_bytes) / 32000` assumed 16kHz int16. TTS is 24kHz. Replaced with `_wav_duration_secs(wav_bytes)` which reads sample rate from WAV header.

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | `synthesize_tts()` uses tts_venv subprocess; `_pcm_f32_to_wav()`; `_wav_duration_secs()`; `transcribe_audio()` int16 write fix; timestamp regex fix; `WHISPER_BIN` env var lookup |
| `tests/test_e2e_full.py` | Added `TestAudioPipelineUnit` (Layer 0); TTS and STT round-trip tests |

---

## Phase 36e2e-fix2: Respondent Pre-Join Flow & Researcher UX

**Status: COMPLETED**

### Device selection inside LiveKit room (wrong timing)
`DeviceSelector` used `useMediaDeviceSelect` which requires LiveKit room context — device selection happened after joining.

**Fix:** Redesigned `RespondentLanding.tsx` with a 2-step pre-join flow:
1. Enter session ID → "Set up audio →"
2. `getUserMedia({audio: true})` requests permission (also **unlocks browser autoplay** for the session)
3. `enumerateDevices()` returns labeled devices
4. Select mic and speaker from dropdowns
5. IDs stored in `sessionStorage` → "Join Interview" → navigate to room

`RespondentView.tsx` reads from `sessionStorage` and applies via `options.audioCaptureDefaults.deviceId`.

### Browser autoplay blocked (no audio from agent)
The `<StartAudio>` button was buried at the bottom and went unnoticed. The `getUserMedia()` call in step 2 of the landing page **is a user gesture** — it permanently unlocks audio autoplay for the session. Removed `<StartAudio>`.

### Researcher had no entry point + topics always empty
- Added "Researcher? Open Control Room →" link on landing page
- Added `/researcher` route that auto-generates `interview_{timestamp}` ID and redirects
- ControlRoom always sent `topics: []` — fixed with a topics text input (comma-separated)
- Added "Respondent link ↗" in ControlRoom header for sharing

**Files Modified:**

| File | Changes |
|---|---|
| `frontend/src/pages/RespondentLanding.tsx` | Complete rewrite: 2-step pre-join, `getUserMedia`, `sessionStorage`, "Researcher" link |
| `frontend/src/pages/RespondentView.tsx` | Removed `DeviceSelector` and `StartAudio`; reads device IDs from `sessionStorage` |
| `frontend/src/pages/ControlRoom.tsx` | Topics input; duration input; "Respondent link"; topics sent to backend |
| `frontend/src/App.tsx` | Added `/researcher` route with auto-ID generation |

---

## Phase 36e2e-fix3: Topic Selection, Echo Suppression & Speech Orb UI

**Status: COMPLETED**

### Topics stale closure
`handleStartInterview` had `useCallback([activeInterviewId])` but captured `topicsInput` — stale closure sent `[]`. Fixed: added `topicsInput` to dependency array.

Override Topic dropdown was empty before first snapshot. Fixed: falls back to `topicsInput.split(',')` when snapshot has no coverage yet.

### Acoustic echo accumulation (compounding delay)
The Silero VAD kept running while TTS audio played through the respondent's speakers. The mic picked up the echo, VAD fired `END_OF_SPEECH`, and the echo was queued as the next "respondent answer" — one turn behind, compounding each turn.

**Fix:** Added `suppress()` / `resume()` to `InterviewAudioSubscriber`:
- `suppress()`: VAD events discarded during TTS playback
- `resume()`: clears flag AND drains any echo utterances that slipped through

Called around every `capture_pcm16()` + `asyncio.sleep()` block.

### SpeechOrb UI (OpenAI-style)
New `SpeechOrb.tsx` component replacing `MicPulse`:

| State | Visual | When |
|---|---|---|
| `speaking` | Indigo/violet gradient + 3 expanding rings | Agent TTS playing |
| `thinking` | Warm grey + bouncing dots `...` | STT + LLM + TTS synthesis |
| `listening` | Light grey, breathing pulse | Waiting for respondent speech |
| `idle` | Static neutral grey | Before interview starts |

State driven by `agent_status` WebSocket messages (`broadcast_agent_status()`) — never by track presence (track is always published, even in silence).

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/websocket.py` | Added `broadcast_agent_status()` — lightweight `{type:"agent_status"}` message |
| `src/api/livekit_agent.py` | `broadcast_agent_status("thinking/speaking/listening")` at each transition |
| `frontend/src/hooks/useResearcherWS.ts` | Handles `agent_status` message type; exposes `agentStatus` |
| `frontend/src/components/SpeechOrb.tsx` | New — 4-state animated orb with CSS keyframes |
| `frontend/src/pages/RespondentView.tsx` | Uses `agentStatus` from WS hook; removed track-presence hack |

---

## Phase 36e2e-fix4: VAD Sensitivity, Stop Interview & Time Limit

**Status: COMPLETED — 176 tests pass**

### VAD too sensitive (pauses cut off answers)
`silero.VAD.load()` default `min_silence_duration=0.55s` — any pause > 0.55s fires `END_OF_SPEECH`. Natural interview pauses are 1–2s.

**Fix:** `min_silence_duration=1.5s` (configurable via `VAD_SILENCE_DURATION` env var). `min_speech_duration=0.2s` filters brief background noises (`VAD_MIN_SPEECH`).

### Stop Interview not working (three separate bugs)

**Bug A — Wrong URL:** `InterviewControls` called `/api/interviews/{id}/stop` (LangGraph voice route, does nothing to LiveKit agent). Changed to `/api/interviews/livekit/{id}/stop`.

**Bug B — 90-second hang:** `stop_gracefully()` waited for `_play_closing()` TTS to finish via `asyncio.wait_for(asyncio.shield(task), timeout=90)`. HTTP fetch blocked for 90 seconds; user saw nothing.

**Fix — instant stop:**
1. Set `_stop_graceful = True`, `_running = False`
2. Call `_subscriber.request_stop()` → injects `b""` sentinel into `_utterance_queue` → blocked `await queue.get()` wakes immediately
3. Write report from current history
4. Cancel task (no closing TTS for researcher-triggered stop)
5. Return in < 1 second

**Bug C — Silent no-op:** `onStop={() => {}}` in ControlRoom — UI never updated. Replaced with real `handleStop` that checks response, sets `stopped` state, and shows a green banner: "✓ Interview stopped. Transcript saved: `interview_report_{ts}.md`".

### Time-limited interviews
- `time_mins` default: `10` → `60` minutes
- `MAX_INTERVIEW_TURNS`: `20` → `100`
- ControlRoom has a duration number input (default 60, range 1–180 min)

**Files Modified:**

| File | Changes |
|---|---|
| `src/api/livekit_agent.py` | VAD `min_silence_duration=1.5`; `stop_gracefully()` instant (sentinel + cancel); `_write_report()`; `_subscriber` exposed; `request_stop()` on subscriber; default `time_mins=60`, `MAX_INTERVIEW_TURNS=100` |
| `src/api/routes.py` | Stop endpoint calls `stop_gracefully()`, returns `report_path` |
| `frontend/src/components/InterviewControls.tsx` | Stop URL → `/api/interviews/livekit/{id}/stop` |
| `frontend/src/pages/ControlRoom.tsx` | Real `handleStop`; `stopped` state; green banner; duration input |

---

## Double-Sleep Bug (Critical Performance Fix)

Discovered during live testing: `capture_pcm16()` paces audio frames at **real-time speed** (10ms per 240-sample frame via `AudioSource.capture_frame()` which blocks until the frame is accepted). The subsequent `asyncio.sleep(_wav_duration_secs(tts_audio) + 0.5)` was therefore redundant — doubling the blue-sphere duration.

For a 15-second question: `capture_pcm16` = 15s + `sleep(15.5s)` = **30.5 seconds** of blue orb. Exactly what users reported.

**Fix:** All `asyncio.sleep(_wav_duration_secs(...) + 0.5)` replaced with `asyncio.sleep(0.5)` (tail buffer only).

---

## Agent Status Broadcast Gap (Critical UX Fix)

After the greeting TTS finished, the code called `broadcast_state(snapshot)` which sends `{"type": "state", ...}`. The `useResearcherWS` hook only updates `agentStatus` from `{"type": "agent_status"}` messages — it ignores `agent_status` fields inside state messages. So the orb stayed blue indefinitely after the greeting.

**Fix:** Added `await broadcaster.broadcast_agent_status(self._interview_id, "listening")` immediately after `subscriber.resume()` in the greeting block.

---

## Known Limitations & Future Work

| Area | Current state | Potential improvement |
|---|---|---|
| Report generation | Markdown transcript from `_write_report()` | Integrate with full LangGraph `generate_report_node` for executive summary |
| WhatsApp interface | Designed (Phase 40), not implemented | Async interview via WhatsApp messages |
| SQLite checkpointing | Designed (Phase 28), using `MemorySaver` | Disk-backed for crash recovery across restarts |
| Closing statement on stop | Skipped for instant stop UX | Could play async without blocking HTTP response |
| LLM on cloud | LM Studio local only | Add `OPENAI_API_KEY` path for hosted models |
| Multi-interview aggregation | CLI only (`--aggregate`) | Surface in researcher dashboard |
