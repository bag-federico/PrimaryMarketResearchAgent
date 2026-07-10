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
| `WHATSAPP_CHANNEL_ENABLED` | Enable WhatsApp async channel | `false` |
| `WHATSAPP_MODE` | `echo` = echo bot; `interview` = full graph | `echo` |
| `TWILIO_ACCOUNT_SID` | Twilio account identifier | required |
| `TWILIO_AUTH_TOKEN` | Twilio signing secret (never logged or rendered) | required |
| `TWILIO_WHATSAPP_FROM` | Sender number e.g. `whatsapp:+14155238886` | required |
| `TWILIO_INVITE_CONTENT_SID` | Approved template SID for interview invite | required |
| `TWILIO_NUDGE_CONTENT_SID` | Approved template SID for idle nudge | required |
| `PUBLIC_BASE_URL` | Public HTTPS URL for Twilio webhook (ngrok/cloudflared) | required |
| `CHECKPOINT_DB_PATH` | SQLite checkpoint file path | `./data/checkpoints.sqlite` |
| `WHATSAPP_QUIET_HOURS` | Range when template sends are blocked (`HH-HH`) | `22-08` |
| `WHATSAPP_ACCEPT_VOICE_NOTES` | Transcribe inbound voice notes via Whisper | `true` |
| `WHATSAPP_DEBOUNCE_SECONDS` | Window to concatenate rapid multi-message answers | `8` |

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
| 15–16 | Smart topic selection; structured probing; graduated urgency (voice-channel-only — WhatsApp uses turn/deadline budgets per Phase 40c); VAD config consolidation |
| 17 | 176 unit tests; structured logging; critical bug fix (interviews stopping after 2 turns); speech detection fix |
| 18–19 | Multi-interview aggregation; closing statement; interview flow robustness (probe-limit → topic switch) |
| 20–21 | YAML topic templates; per-topic `min_turns`; semantic coverage matching via `sentence-transformers` |
| 22–23 | LangGraph integration tests; closing statement spoken; 3/4 coverage threshold |
| 24 | Sliding-window history context; periodic LLM summarization |
| 25–27 | Voice stop command ("stop interview"); JSON report export; per-user VAD calibration |
| 28 | SQLite checkpoint persistence design (not activated by default — uses `MemorySaver`) → **superseded by Phase 40a** (hard prerequisite for async WhatsApp turns) |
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
| 5 — WhatsApp multi-turn | Full async interview via `wa_simulator`; all personas; server-restart resume; modality mix; dedup; 3 concurrent respondents | No (simulator) |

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

## WhatsApp Async Channel (Phases 40a–40g)

**Privacy tiers:** Voice channel = fully local (LLM inference local, WebRTC audio stays on-device). WhatsApp channel = local LLM inference + third-party transport (Twilio/Meta handle message delivery). No interview content sent to Twilio beyond the text of questions and answers.

**Channel design (locked):** Interviewer output is text-only (no outbound TTS in v1). Respondent input is text and/or voice notes (transcribed via existing Whisper pipeline). Modality and response latency are recorded per turn as engagement signals. The LangGraph interview graph is shared with voice and must not fork — all channel differences live in adapters, config, and prompts.

The full engineering spec, test gates, and sandbox-setup checklist are in `whatsapp_channel_plan_v2.md`.

---

### Phase 40a — Durable state foundation & session registry

**Status: COMPLETED**

**Goal:** Interviews survive process restarts and resume per-turn by `interview_id`. Absorbs Phase 28 (SQLite checkpointing) as a hard prerequisite.

**What was built:**
- `src/persistence/checkpointer.py` — `AsyncSqliteSaver` singleton, WAL mode via `setup()`, lazy async init, `close_async_checkpointer()` for shutdown/tests
- `src/persistence/wa_sessions.py` — `WASessionRepository` with `wa_sessions` table, partial unique index (one active row per phone), full lifecycle transitions, `touch_inbound/outbound`, `increment_turn`
- `scripts/migrate_40a.py` — idempotent: creates `data/`, LangGraph checkpoint tables, `wa_sessions` table; safe to re-run
- `data/checkpoints.sqlite` — live database confirmed WAL mode
- `langgraph-checkpoint-sqlite>=3.1.0`, `aiosqlite>=0.22.0` added to `requirements.txt`
- Voice path (`_build_checkpointer`) unchanged — still returns `MemorySaver`

**Test gate: 7/7 PASSED** (`tests/test_persistence.py`) — checkpoint roundtrip (3 turns → new saver instance → turn 4), subprocess restart (no shared memory), one-active-per-phone (IntegrityError on dup), illegal-transition (ValueError), turn tracking, voice regression, module importability. 119 pre-existing tests green.

---

### Phase 40b — Twilio ingress/egress (no graph yet)

**Status: COMPLETED**

**Goal:** Secure, idempotent webhook in; template-aware sender out. Verified with echo bot before any interview logic.

**What was built:**
- `src/channels/whatsapp/config.py` — `WhatsAppConfig` dataclass, `load_config()`, `validate_if_enabled()`, quiet-hours parsing
- `src/channels/whatsapp/db.py` — `WADatabase` with `wa_inbound_dedup` (idempotency) and `wa_outbound_log` (delivery tracking) tables
- `src/channels/whatsapp/sender.py` — `WhatsAppSender` with `send_freeform`, `send_template`, `send`; `split_text()` (sentence-boundary), `in_quiet_hours()`, `WindowClosedError`, `QuietHoursError`
- `src/channels/whatsapp/webhook.py` — `handle_inbound` (signature validation, dedup, abuse guard, fast ack + background task), `handle_status_callback`, echo mode handler
- `src/channels/whatsapp/__init__.py` — package marker
- `src/api/server.py` — WhatsApp router included when channel enabled

**Test gate: 21/21 PASSED** (`tests/test_whatsapp_40b.py`) — signature valid/invalid/missing/bypass, dedup double-post, abuse guard, echo reply, window routing (open/closed), long message split, split spacing, quiet hours (blocks template/allows daytime/boundary/end/start/freeform), fast ack, status callback, config validation (fails when enabled+missing/passes when disabled).

**Key components:**
- `POST /api/webhooks/twilio/whatsapp` — `X-Twilio-Signature` validation, `wa_inbound_dedup` idempotency table, fast-ack + background task hand-off, abuse guard for unknown numbers
- `src/channels/whatsapp/sender.py` — `send_freeform`, `send_template`, long-message splitting (≥3s spacing), quiet-hours guard keyed to `respondent_tz`
- `POST /api/webhooks/twilio/status` — delivery tracking (`wa_outbound_log`)
- `WHATSAPP_MODE=echo` for acceptance testing
- `scripts/start-whatsapp-tunnel.sh` (ngrok/cloudflared) + `docs/sandbox-setup-checklist.md`

**Twilio sandbox credentials (configured in `.env`):**
- Account SID: `TWILIO_ACCOUNT_SID_PLACEHOLDER`
- From number: `whatsapp:+14155238886`
- Invite Content SID: `HXb5b62575e6e4ff6129ad7c8efe1f983e`

**Test gate:** signature valid/invalid/missing, dedup double-post, abuse guard, window routing (frozen time), long message split, quiet hours, fast ack (<1s). Manual gate: echo round-trip from real phone.

---

### Phase 40c — Async turn engine (graph integration)

**Status: COMPLETED**

**Goal:** Each inbound advances the shared graph exactly one turn and replies. Turn budgets replace elapsed-time urgency (voice-channel-only behavior).

**What was built:**
- `src/channels/base.py` — `InterviewChannel` protocol: `name`, `advance_one_turn`, `create_session`, `opt_out`
- `src/channels/whatsapp/turn_engine.py` — `TurnEngine`: keyword opt-out (STOP/BAJA), voice-note download + Whisper transcription, one graph step per turn, re-engagement recap (>4h gap), turn budget enforcement, per-phone asyncio lock, modality + latency recording
- `src/channels/whatsapp/shaping.py` — `WhatsAppShaper`: markdown stripping, ≤1 question, ≤2 sentences, structural marker removal
- `src/channels/whatsapp/webhook.py` — Updated `_process_inbound`: dispatches to `TurnEngine` when `WHATSAPP_MODE=interview`; handles START keyword for session activation
- `src/channels/whatsapp/db.py` — Added `_path` attribute to `WADatabase` for test DB path propagation through background tasks
- `src/persistence/wa_sessions.py` — No changes (used as-is)

**Test gate: 38/38 PASSED** (`tests/test_whatsapp_40c.py`) — keyword opt-out (STOP/BAJA), graph advances one turn, turn budget exhausted, re-engagement recap injected, no recap for recent, voice note transcription, voice note failure fallback, message shaping (bold/backticks/italic/code/hrule/blockquote/list markers/numbered lists/limit questions/limit sentences/remove markers/full pipeline/short text), kickoff creates session, start activates session, start non-invited returns false, webhook dispatches interview, progress signal parity, drop-off logs coverage, voice regression (graph builds/default state), turn engine opt_out/no session, opt-out keywords/normal messages.

**Key components:**

**Goal:** Each inbound advances the shared graph exactly one turn and replies. Turn budgets replace elapsed-time urgency (voice-channel-only behavior).

**Key components:**
- `src/channels/base.py` — `InterviewChannel` protocol
- `src/channels/whatsapp/turn_engine.py` — `handle_inbound`: keyword handling (STOP/BAJA opts out), voice-note download + Whisper transcription, one graph step per turn, re-engagement recap if gap > 4h, modality + latency recording
- `src/channels/whatsapp/shaping.py` — channel prompt variant (no markdown, one `?`, ≤2 sentences) + post-processor
- Normalized 0–1 **progress** signal: voice produces elapsed-time ratio, WhatsApp produces turn ratio — same graph node consumes both
- Topics ordered by research priority (not conversational flow) so drop-off respondents still answer high-value questions first
- `create_whatsapp_interview(topics, phone, budget)` kickoff → invite template → `active` on "START" reply

**Test gate:** full scripted interview, voice-note turn, turn budget wrap-up, recap injection, STOP mid-interview, kickoff flow, message shaping, progress signal parity, drop-off logging, voice regression.

---

### Phase 40d — Researcher UI: WhatsApp dashboard

**Status: COMPLETED — 20/20 tests pass.**

**Goal:** Give researchers a full web UI to manage WhatsApp interview campaigns — kickoff, monitor live progress, nudge dormant respondents, and read reports — without touching the command line or the database.

---

#### 40d-1 — Backend API

New routes mounted at `/api/whatsapp/`:

| Method | Path | Body / Query | Response |
|---|---|---|---|
| `GET` | `/api/whatsapp/sessions` | `?status=active,invited` | List of `WaSessionSummary` (see below) |
| `POST` | `/api/whatsapp/kickoff` | `{phone, topics[], max_turns, respondent_tz}` | `{interview_id, status}` |
| `POST` | `/api/whatsapp/sessions/{id}/nudge` | — | 200 or 409 (window open / quiet hours) |
| `GET` | `/api/whatsapp/sessions/{id}` | — | Full session with transcript excerpt |
| `GET` | `/api/whatsapp/sessions/{id}/report` | — | Report markdown + JSON |

`WaSessionSummary` schema:
```json
{
  "interview_id": "wa_abc123",
  "phone_masked": "+34···061",
  "status": "active",
  "turn_count": 4,
  "max_turns": 10,
  "last_activity": "2 hours ago",
  "modality_last": "voice_note",
  "topic_coverage": { "brand perception": "partially_covered", ... }
}
```

Phone masking rule: show country code + first 2 digits + `···` + last 3 digits. Raw E.164 never exposed in API responses.

Nudge logic (mirrors existing sender):
- Returns `409 { reason: "window_open" }` if the 24h messaging window is still active (respondent should reply — no need to nudge)
- Returns `409 { reason: "quiet_hours" }` if current time is inside respondent's `WHATSAPP_QUIET_HOURS`
- Otherwise sends the nudge template and returns 200

**Files to create/modify:**
- `src/api/whatsapp_routes.py` — new router
- `src/api/server.py` — mount at `/api/whatsapp`

---

#### 40d-2 — WhatsApp Dashboard page (`/whatsapp`)

New React route: `/whatsapp`

```
App.tsx additions:
  <Route path="/whatsapp" element={<WhatsAppDashboard />} />
```

**Layout:**

```
┌─────────────────────────────────────────────────────────┐
│  WhatsApp Interviews              [+ New Interview]      │
│  Filter: All ▼  |  Active ▼  |  Completed ▼             │
├──────────────┬──────────────────────────────────────────┤
│              │                                          │
│  Session     │   Session Detail                        │
│  List        │                                          │
│              │   +34···061           active   4/10      │
│  +34···061 ● │   Last reply: 2 hours ago  🎙 voice note │
│  active  4/10│                                          │
│  2h ago  🎙  │   Topic Coverage                        │
│              │   [brand perception  ████░░  62%]        │
│  +34···089 ○ │   [premium pricing   ██░░░░  34%]        │
│  invited 0/8 │   [ingredient trust  ░░░░░░   0%]        │
│  1d ago      │                                          │
│              │   Transcript                             │
│  +34···214 ✓ │   [Interviewer] When you browse pet...  │
│  completed   │   [Respondent] I always check the...    │
│  8/8  3d ago │   [Interviewer] What makes you trust... │
│              │   [Respondent] Mostly reviews and...    │
│              │                                    ↓    │
│              │   [Nudge]  [View Full Report]            │
└──────────────┴──────────────────────────────────────────┘
```

**Session list item:**
- Phone (masked)
- Status chip: green (active), amber (invited / awaiting), grey (completed), red (opted_out / expired)
- Turn counter: `4 / 10`
- Relative last activity: `2h ago`, `3d ago`
- Modality badge on last turn: 💬 text / 🎙 voice note

**Session detail panel (right side):**
- Reuses `TopicCoverageMap` component (existing) — no orb, no urgency HUD, no signal gauge (those are voice-only)
- Reuses `TranscriptionFeed` component (existing) — last 20 messages with role labels
- **Nudge button** — disabled if window open or quiet hours (tooltip explains why); calls `POST /api/whatsapp/sessions/{id}/nudge`
- **View Full Report** — opens the `.md` report in a new tab (only visible when `status === "completed"`)

**New Interview modal (triggered by `[+ New Interview]`):**

```
Phone number (E.164):  [ +15550001234        ]
Topics (one per line): [ specialty pet food  ]
                       [ premium pricing     ]
                       [ ingredient trust    ]
Max turns:             [ 10 ▾ ]
Timezone:              [ Europe/Madrid ▾ ]
                       [Cancel]  [Send Invite]
```

On submit: calls `POST /api/whatsapp/kickoff`, adds new session to list, shows "Invite sent ✓" toast.

**Auto-refresh:** session list polls `GET /api/whatsapp/sessions` every 30 seconds. Active sessions update turn count and last-activity without full page reload.

**Files to create:**
- `frontend/src/pages/WhatsAppDashboard.tsx` — main page
- `frontend/src/components/WaSessionList.tsx` — left-panel session list
- `frontend/src/components/WaSessionDetail.tsx` — right-panel detail
- `frontend/src/components/WaNewInterviewModal.tsx` — kickoff modal

**Files to modify:**
- `frontend/src/App.tsx` — add `/whatsapp` route
- `frontend/src/pages/RespondentLanding.tsx` — add "Researcher Dashboard" links (voice + WhatsApp)

---

#### 40d-3 — Navigation

Add a top-level nav bar visible on researcher routes:

```
[Voice Control Room]   [WhatsApp Dashboard]   [Reports]
```

Or a simpler approach: add a "WhatsApp →" link on the existing Control Room header.

---

#### 40d-4 — Test gate

**Status: COMPLETED — 20/20 tests pass (`tests/test_whatsapp_40d.py`)**

- `GET /api/whatsapp/sessions` returns correct summary schema; phone masked correctly ✓
- `POST /api/whatsapp/kickoff` creates session, sends invite, returns `interview_id` ✓
- Nudge returns 409 when window open; 409 when quiet hours; 200 otherwise ✓
- E.164 validation rejects `+34abc`, `15550001234` (no plus), empty string ✓
- GET session detail returns full schema with transcript and report_available ✓
- GET report returns 404 when no file; 200 with markdown when file exists ✓

---

### Phase 40e — Hardening & edge cases

**Status: COMPLETED — 11/11 tests pass (`tests/test_whatsapp_40e.py`)**

**What was built:**
- `src/channels/whatsapp/debounce.py` — `Debouncer` class: per-phone asyncio debounce, concatenates rapid multi-message answers; `get_debouncer()` / `reset_debouncer()` singleton API
- `src/channels/whatsapp/sweeper.py` — `ExpirySweeper` background task (every 15 min): transitions idle sessions past `idle_expires_at` to `expired`; purges `wa_inbound_dedup` and `wa_outbound_log` rows older than `WHATSAPP_RETENTION_DAYS` (default 90 days)
- `src/channels/whatsapp/webhook.py` — `_handle_interview_turn` wraps `engine.handle_inbound` via `Debouncer.submit()`; `WHATSAPP_DEBOUNCE_SECONDS=0` bypasses debounce
- `src/api/server.py` — `get_sweeper().start()` on startup, `stop()` on shutdown
- `src/persistence/wa_sessions.py` — `expire_idle()` method: finds sessions past `idle_expires_at`, transitions them to `expired`, returns list of expired IDs
- `tests/conftest.py` — autouse fixture that resets debouncer + sweeper singletons between tests
- `WHATSAPP_DEBOUNCE_SECONDS=0` in 40c `_make_test_env` (was unimplemented placeholder; now bypasses debounce for turn-engine unit tests)

**Test gate (11/11 PASSED):** debounce immediate (delay=0), debounce waits (delay>0), multi-message concatenation, timer reset, independent phones, sweeper expires idle, sweeper idempotent, dedup purge, outbound purge, expire_idle method, concurrent same-phone serialized via debounce.

---

### Phase 40f — E2E test layer (Layer 5) & CI closure

**Status: COMPLETED**

**Goal:** Self-contained scenario suite proving the whole channel — zero Twilio dependency, deterministic.

**What was built:**
- `tests/e2e/wa_simulator.py` — helper: signed Twilio form payloads, `_Outbox` capture
- `tests/test_whatsapp_40f.py` — 11 scenario tests using **real LM Studio** (no scripted LLM mocks):
  - `test_happy_path` — kickoff → START → 2 turns, real AI questions verified non-empty
  - `test_restart_midinterview` — 2 turns, singleton reset, 2 more turns; SQLite persists turn count
  - `test_opt_out_mid_interview` — STOP → opted_out, no outbound reply
  - `test_three_concurrent_phones` — 3 phones × 2 turns concurrently, no cross-contamination
  - `test_duplicate_delivery` — same MessageSid processed once (idempotency)
  - `test_mixed_modality` — text + voice note turns both increment counter
  - `test_turn_budget_exhaustion` — budget exhausted → closing message + completed status
  - `test_invalid_signature_rejected` — 403 on bad signature
  - `test_unknown_phone_dropped` — abuse guard silently drops unknown phones
  - `test_kickoff_session_state` — kickoff() creates invited session in DB
  - `test_concurrent_same_phone_serialized` — per-phone lock serializes concurrent turns
- `Makefile` with targets: `test-whatsapp-unit`, `test-whatsapp-e2e`, `test-whatsapp`, `test-all`
- Pre-existing bug fixed: `test_kickoff_creates_session` in 40c needed `in_quiet_hours` mocked to not fail at night

**Critical architectural fix during 40f:**
- `listen_and_evaluate_node` was not picking up WhatsApp answers (always called the voice interface)
- Added `_async_input: str | None` to `InterviewState`; when set, node skips all voice I/O
- `_advance_graph` now compiles graph with `interrupt_after=["interviewer"]` — each `ainvoke` call runs exactly one interviewer turn (evaluate prior answer → generate next question → pause)
- First call: fresh start, runs interviewer only (generates opening question)
- Subsequent calls: resume with `{"_async_input": answer}`, runs evaluator then interviewer
- `listen_and_evaluate_node` returns `"_async_input": None` to clear after use; avoids double-appending HumanMessage when using `add_messages` reducer
- Report path uses `CHECKPOINT_DB_PATH` directory so tests writing to tmpdir don't fail

**Test gate: 11/11 PASSED** (2 min, real LLM) — plus 77/77 WhatsApp unit total and 189/189 full suite (excluding LiveKit layers 2–4)

---

### Phase 40f — Post-review fixes (2026-07-06)

**Status: COMPLETED**

Two bugs found and fixed during first real-phone test (+15550001234):

**Bug 1 — Double-invited transition in kickoff():**
`WASessionRepository.create()` inserts with `status='invited'`. The subsequent `transition(interview_id, "invited")` raised `ValueError: Illegal transition 'invited' → 'invited'`, which was caught by the `except Exception:` block and logged as "Failed to send invite template" — hiding the real success. Fixed: removed the redundant `transition()` call from `kickoff()`.

**Bug 2 — Hardcoded topics in `_build_graph_session()`:**
`target_topics` was hardcoded to `["market entry strategy", "pricing sensitivity", "brand perception"]` regardless of what topics were passed to `kickoff()`. Fixed: `TurnEngine` now stores `_session_topics[interview_id] = topics` at kickoff time; `_build_graph_session()` reads from there (falls back to defaults on engine restart, where the checkpoint's stored state takes over).

**Real-phone validation (2026-07-06 21:07 CEST):**
- Invite template sent to +15550001234 → marked **read** within minutes
- 3 interview turns completed with real LLM responses
- Session persisted correctly in SQLite (`status=active`, `turn_count=3`)
- Server: uvicorn + ngrok tunnel (https://unloved-chili-yeah.ngrok-free.dev)

---

### Phase 40f — Live-session bug fixes round 2 (2026-07-06)

**Status: COMPLETED**

Three more issues discovered during live sandbox testing:

**Critical bug — interview always restarting from 0 (`get()` vs `aget()`):**
`_advance_graph()` called `checkpointer.get(config)` (synchronous) on an `AsyncSqliteSaver` instance. This raises `InvalidStateError: Synchronous calls to AsyncSqliteSaver are only allowed from a different thread` — caught silently by `except Exception: pass`. Result: `previous` was always `None`, `is_fresh` was always `True`, every reply restarted the interview from turn 0. Fixed: `await checkpointer.aget(config)`.

**Invite template — "Your appointment" copy replaced with freeform:**
The Twilio sandbox template (HXb5b62575e6e4ff6129ad7c8efe1f983e) had appointment-reminder copy the researcher cannot control. Added `WHATSAPP_INVITE_TEXT` to `WhatsAppConfig`; when set, `kickoff()` sends a freeform message instead of the template. Default: `"Hi! We're doing a quick research chat about {topics} — would love your take. Reply *START* whenever you're ready (takes about 5 min). Reply STOP to opt out."` Topics substituted via `{topics}` placeholder. Template path preserved for production (outbound outside 24h window).

**Opt-out keywords — Twilio TCPA intercept documented:**
`STOP`, `STOPALL`, `UNSUBSCRIBE`, `CANCEL`, `END`, `QUIT` are intercepted by Twilio/carriers at the TCPA compliance layer before our webhook fires, unsubscribing the number from the sandbox sender. Added explanatory comment; added `salir` as the recommended sandbox test word (triggers only our handler, not Twilio's carrier-level intercept). Removed duplicate `"adios"` entry.

**Test gate:** 59/59 unit (40b + 40c) pass. All 189/189 suite pass.

---

### Phase 40g — Production readiness (parallel track, start at 40a)

**Status: PLANNED — long lead time, start immediately**

- Meta/WhatsApp Business approval: WABA verification + registered sender via Twilio Self Sign-up (multi-week critical path)
- Template submissions: invite, nudge, courtesy-expiry in ES + EN; map approved ContentSids to env vars
- Production number + permanent public URL replacing the dev tunnel; signature validation re-verified
- `docs/production-cutover.md`: env diff sandbox→prod, template SID swap, opt-in evidence storage, rate/quality tier monitoring

**Execution order:** 40a → 40b → 40c → 40d ∥ 40e → 40f. 40g runs in parallel from day one. Voice regression suite runs at the end of every phase.

---

---

## Phase 41 — Cross-Channel Analysis Infrastructure

**Status: COMPLETED — 62 new tests pass (271 total suite, zero regressions)**

### Validation findings (2026-07-07)

Before designing the analysis layer, the current persistence state of each channel was audited:

#### Voice (LiveKit) interviews — ephemeral, no SQLite persistence

`livekit_agent.py` runs its own custom turn loop — it does **not** use the compiled LangGraph graph or the `AsyncSqliteSaver`. State lives entirely in Python dicts inside the running `asyncio.Task`:

```python
conversation_history: list[dict]   # [{"type": "ai"|"human", "content": "..."}]
topic_coverage: dict[str, str]     # {"brand perception": "partially_covered", ...}
```

On process restart, **all voice interview data is lost**. The only surviving artifact is an `.md` report written to disk by `_write_report()` at interview end. No `interview_id` → SQLite mapping exists for voice sessions.

The `checkpoints` SQLite table contains **only WhatsApp entries** (thread_ids prefixed `wa_`).

#### WhatsApp interviews — durable, SQLite-backed

Each turn goes through `TurnEngine._advance_graph()` → `app.ainvoke(...)` → persisted via `AsyncSqliteSaver` in the `checkpoints` / `writes` tables as serialized LangGraph state blobs. The full `InterviewState` TypedDict is recoverable at any time including:
- `conversation_history` (LangChain messages)
- `topic_coverage`, `topic_confidence`, `topic_turn_counts`
- `turn_count`, `time_elapsed_mins`

Session metadata lives in the `wa_sessions` table (status, turn_count, timestamps, phone, respondent_tz). Outbound delivery is tracked in `wa_outbound_log`. Modality (text vs voice_note) is captured in `TurnEngine._handle_inbound_locked` but **not written to a structured column** — it exists only in ephemeral local variables.

#### Current SQLite schema

```
checkpoints   — LangGraph blobs (WhatsApp only; columns: thread_id, checkpoint_id, checkpoint BLOB, metadata)
writes        — LangGraph pending writes
wa_sessions   — WhatsApp session registry (status, turn_count, phone, timestamps)
wa_inbound_dedup  — idempotency (message_sid, received_at)
wa_outbound_log   — delivery tracking (message_sid, phone, body_preview, status, sent_at)
```

#### Embedding library status

`sentence-transformers` is listed as an **optional, commented-out dependency** in `requirements.txt` (comment: "Phase 33, install via pip"). It is already used in `src/nodes.py` via a conditional import for semantic topic matching. Model `all-MiniLM-L6-v2` is the logical choice (384-dim, runs on CPU, ~80ms per sentence on Apple Silicon).

---

### Phase 41a — Unified interview registry and turn table

**Status: COMPLETED — 15/15 tests pass (`tests/test_analysis_41a.py`)**

**Goal:** A single source of truth for all interviews across channels, plus per-turn structured rows that can be queried and embedded without parsing checkpoint blobs.

#### New tables

```sql
-- One row per interview, regardless of channel
CREATE TABLE IF NOT EXISTS interviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id    TEXT NOT NULL UNIQUE,
    channel         TEXT NOT NULL,           -- 'voice' | 'whatsapp'
    status          TEXT NOT NULL DEFAULT 'running',
    target_topics   TEXT NOT NULL,           -- JSON array: ["brand perception", ...]
    turn_count      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    completed_at    TEXT,
    report_path     TEXT,                    -- absolute path to .md / .json on disk
    respondent_ref  TEXT,                    -- phone_masked for WA, null for voice
    time_allocated_mins REAL,
    time_elapsed_mins   REAL
);

-- One row per interviewer/respondent exchange
CREATE TABLE IF NOT EXISTS interview_turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    interview_id    TEXT NOT NULL REFERENCES interviews(interview_id),
    turn_number     INTEGER NOT NULL,
    role            TEXT NOT NULL,           -- 'interviewer' | 'respondent'
    content         TEXT NOT NULL,           -- raw text of the utterance
    topic           TEXT,                    -- topic in focus when this turn was recorded
    modality        TEXT,                    -- 'voice' | 'text' | 'voice_note' (WA only)
    created_at      TEXT NOT NULL,
    embedding       BLOB,                    -- float32 array (384-dim), NULL until computed
    UNIQUE(interview_id, turn_number, role)
);

CREATE INDEX IF NOT EXISTS idx_turns_interview ON interview_turns(interview_id);
CREATE INDEX IF NOT EXISTS idx_turns_topic     ON interview_turns(topic);
CREATE INDEX IF NOT EXISTS idx_turns_embedding ON interview_turns(id) WHERE embedding IS NOT NULL;
```

**Migration:** `scripts/migrate_41a.py` — idempotent, safe to re-run. Backfills `interviews` rows for existing `wa_sessions`, and extracts `interview_turns` from checkpoint blobs for completed WhatsApp interviews.

**Files to create/modify:**
- `src/persistence/interviews.py` — `InterviewRepository` with `upsert_interview()`, `record_turn()`, `list_interviews()`, `get_turns(interview_id)`, `get_unembedded_turns(limit)`
- `scripts/migrate_41a.py` — schema migration + WA backfill
- `data/checkpoints.sqlite` — schema extended in-place

**Test gate:** Repository unit tests — upsert, record turn, list, backfill idempotent; `UNIQUE` constraint prevents duplicate turns.

---

### Phase 41b — Voice interview persistence

**Status: COMPLETED — 7/7 tests pass (`tests/test_analysis_41b.py`)**

**Goal:** Wire `livekit_agent.py` to write to the new `interviews` and `interview_turns` tables. Must not block or slow the VAD → STT → LLM → TTS loop.

#### Design constraints

The voice interview loop must not slow down because of DB writes — a blocked `aiosqlite` call inside the main turn loop would delay TTS and degrade respondent experience. The solution is a **write-behind queue**: each turn appends to an `asyncio.Queue`; a background `asyncio.Task` drains it to SQLite concurrently.

```
main loop:
  transcript → queue.put_nowait(TurnRecord)    # never blocks

background writer:
  while True:
    record = await queue.get()
    await repo.record_turn(record)             # async DB write
```

#### What to persist (per turn)

| Field | Source |
|---|---|
| `interview_id` | `self._interview_id` |
| `turn_number` | `turn_count` |
| `role` | `"respondent"` (human) or `"interviewer"` (ai) |
| `content` | `transcript` or `utterance` |
| `topic` | `current_topic` at turn time |
| `modality` | always `"voice"` |
| `created_at` | `datetime.now(utc)` |

On `stop_gracefully()` or natural end: flush the queue, update `interviews.status = "completed"`, set `completed_at`, `report_path`, `time_elapsed_mins`, `turn_count`.

On `start()`: insert `interviews` row with `status = "running"`.

**Files to modify:**
- `src/api/livekit_agent.py` — add `InterviewRepository` ref, write-behind task, `record_turn` calls, `upsert_interview` on start/stop

**Test gate:** Mock the repo; verify queue drains correctly; verify on graceful stop the row is marked completed; verify no turn is lost if `stop_gracefully` is called mid-turn.

---

### Phase 41c — WhatsApp turn extraction

**Status: COMPLETED — 8/8 tests pass (`tests/test_analysis_41c.py`)**

**Goal:** Populate `interview_turns` for WhatsApp sessions in real-time (not just at completion).

The current `TurnEngine._advance_graph()` already has the utterance and respondent input. The simplest hook is in `_handle_inbound_locked`: after a turn succeeds, write two rows — one for the respondent answer (`role="respondent"`, `modality=modality`) and one for the AI utterance (`role="interviewer"`).

Because `TurnEngine` already receives `sessions: WASessionRepository` and `db: WADatabase`, we inject `interviews: InterviewRepository` as a fourth parameter. At `kickoff()`, insert the `interviews` row. At each successful turn, `record_turn()` for both roles.

**Modality column**: `modality` (text/voice_note) is already detected in `_handle_inbound_locked` — just pass it through to `record_turn`.

**Migration backfill** (in `migrate_41a.py`): for existing completed WhatsApp interviews, extract conversation history from the `checkpoints` blob and insert historical turn rows.

**Files to modify:**
- `src/channels/whatsapp/turn_engine.py` — inject `InterviewRepository`, call `record_turn` per turn
- `src/channels/whatsapp/webhook.py` — pass `InterviewRepository` instance to `TurnEngine`

**Test gate:** After one `handle_inbound` call, verify two turn rows exist; verify modality column matches detected modality; voice-channel regression passes.

---

### Phase 41d — Embedding pipeline

**Status: COMPLETED — 11/11 tests pass (`tests/test_analysis_41d.py`)**

**Goal:** Compute and cache 384-dimensional sentence embeddings for all respondent turns. Enable semantic similarity search and clustering.

#### Embedding model

`sentence-transformers/all-MiniLM-L6-v2` — 384-dim, CPU-friendly, already used in `src/nodes.py` for topic matching. Add it formally to `requirements.txt`.

Loading is slow (~2s cold start). Load once at worker start and cache in memory (same pattern as `_TTS_CACHE` in `test_e2e_full.py`).

#### Pipeline design

A background `asyncio.Task` (started alongside the sweeper in `server.py`) runs every 60 seconds:

```
embedder loop (60s interval):
  turns = await repo.get_unembedded_turns(limit=50)
  if not turns: sleep; continue
  texts = [t.content for t in turns]
  vectors = model.encode(texts, batch_size=32)  # runs in thread pool
  for turn, vec in zip(turns, vectors):
      await repo.update_embedding(turn.id, vec.astype(np.float32).tobytes())
```

Only **respondent turns** are embedded (interviewer utterances are templated and carry no analytical signal). The `get_unembedded_turns` query filters `WHERE role = 'respondent' AND embedding IS NULL`.

Embeddings are stored as raw `BLOB` (float32 little-endian, 384 × 4 = 1536 bytes per row). No vector extension needed — cosine similarity computed in Python at query time.

**New file:** `src/analysis/embedder.py` — `EmbeddingWorker` class (start/stop like `ExpirySweeper`)

**Files to modify:**
- `requirements.txt` — add `sentence-transformers>=2.7.0`
- `src/persistence/interviews.py` — add `get_unembedded_turns()`, `update_embedding()`
- `src/api/server.py` — start `EmbeddingWorker` on startup

**Test gate:** Insert two turns with no embedding → run one worker cycle → both rows have non-null embeddings; cosine similarity of identical text = 1.0; cosine similarity of unrelated text < 0.5.

---

### Phase 41e — Analysis backend API

**Status: COMPLETED — 13/13 tests pass (`tests/test_analysis_41e.py`)**

**Goal:** REST endpoints that accept a topic focus + set of interview IDs and return clustered summaries and key quotes.

#### Routes (mounted at `/api/analysis`)

| Method | Path | Body / Query | Response |
|---|---|---|---|
| `GET` | `/api/analysis/interviews` | `?channel=voice,whatsapp` | List of `InterviewMeta` |
| `POST` | `/api/analysis/run` | `{interview_ids[], topic_focus, min_cluster_size}` | `AnalysisResult` |

#### `AnalysisResult` schema

```json
{
  "analysis_id": "an_abc123",
  "topic_focus": "premium pricing",
  "interview_count": 12,
  "turn_count": 47,
  "executive_summary": "...",
  "clusters": [
    {
      "cluster_id": 0,
      "label": "Price-sensitive with quality trade-off",
      "size": 14,
      "representative_quotes": ["I'll pay more if...", "The ingredient list matters..."],
      "summary": "Respondents in this cluster accept premium pricing when..."
    },
    ...
  ],
  "unclustered_quotes": [...],
  "coverage_across_interviews": { "premium pricing": "partially_covered: 3, fully_covered: 9" }
}
```

#### Clustering algorithm

No external vector DB required. All in-process Python:

1. Load respondent turns for the selected interviews + topic (via `interview_turns WHERE topic = ? AND role = 'respondent'`)
2. Fetch embeddings from DB (already computed by Phase 41d)
3. Build `N × 384` numpy matrix
4. Compute cosine similarity matrix
5. Agglomerative clustering with `sklearn.AgglomerativeClustering(metric='cosine', linkage='average')` — `n_clusters` chosen by the researcher or auto-detected via silhouette score
6. Per-cluster: pick 3 representative quotes (closest to centroid), call LLM to write a cluster summary
7. Overall executive summary: LLM call with all cluster summaries as context

**Why agglomerative over UMAP+HDBSCAN:**
- Fewer dependencies (`scikit-learn` is already transitive via `sentence-transformers`)
- Deterministic output (no UMAP random seed issues)
- Silhouette score gives an objective measure of cluster quality
- Works well at the expected scale (10–200 respondent turns per analysis run)

**Async note:** Clustering and LLM calls run in `asyncio.to_thread()` to avoid blocking the event loop.

**Files to create:**
- `src/analysis/clustering.py` — `cluster_turns(turns, min_cluster_size) → list[Cluster]`
- `src/analysis/summarizer.py` — `summarize_cluster(quotes) → str`, `summarize_overall(clusters) → str`
- `src/api/analysis_routes.py` — FastAPI router
- `src/api/server.py` — mount at `/api/analysis`

**Test gate:** 20 synthetic turns (5 per cluster, 4 clusters) → clustering returns 4 groups with correct size; executive summary is non-empty; route returns 200 with valid schema; empty interview_ids → 400; no turns for topic → 204.

---

### Phase 41f — Analysis tab UI

**Status: COMPLETED — 8/8 tests pass (`tests/test_analysis_41f.py`)**

**Goal:** A third researcher tab where the researcher selects interviews and a topic, runs analysis, and reads clustered findings.

#### Route

`/analysis` — added to `App.tsx` and `ResearcherNav`.

#### Layout

```
Research Hub  |  🎙 Voice  |  💬 WhatsApp  |  📊 Analysis
```

**Left panel (300px) — query builder:**
```
Topic focus:     [ premium pricing       ▾ ]
Channels:        [x] Voice   [x] WhatsApp
Interviews:      [ Select all (12)       ]
                   ☑ wa_abc123  +34···061  8 turns
                   ☑ wa_def456  +34···089  6 turns
                   ☑ interview_1735...    4 turns
Min cluster sz:  [ 2  ]
                 [ Run Analysis ]
```

**Right panel — results:**
- Loading spinner while analysis runs (POST is synchronous, typically 5–30s)
- Executive summary card
- Cluster cards (expandable): label, size, representative quotes, cluster summary
- "Unclustered" section for turns that didn't fit any cluster

**New files:**
- `frontend/src/pages/AnalysisDashboard.tsx`
- `frontend/src/components/AnalysisQueryBuilder.tsx`
- `frontend/src/components/ClusterCard.tsx`

**Files to modify:**
- `frontend/src/App.tsx` — add `/analysis` route
- `frontend/src/components/ResearcherNav.tsx` — add Analysis tab

**Test gate:** UI builds without TypeScript errors; query builder populates from `GET /api/analysis/interviews`; run button calls `POST /api/analysis/run` with correct body; clusters render with quotes.

---

### Execution order and dependencies

```
41a (schema + repo)
  → 41b (voice persistence)  — requires 41a
  → 41c (WA turn extraction) — requires 41a
  → 41d (embeddings)         — requires 41a (needs turn rows to embed)
        → 41e (analysis API) — requires 41a + 41d (needs embeddings)
              → 41f (UI)     — requires 41e
```

41b and 41c can be built in parallel after 41a.

### Risks and open questions

| Risk | Mitigation |
|---|---|
| Embedding worker blocks server startup (2s model load) | Load model lazily on first batch, not at `start()` |
| Voice DB writes slow TTS loop | Write-behind queue (Phase 41b design) — never awaits in the hot path |
| Checkpoint blob parsing breaks on schema changes | Backfill migration uses try/except per row; partial failures logged, not fatal |
| Too few turns for meaningful clustering (< 10 respondents) | Silhouette-score gate: if score < 0.2, return single cluster with executive summary only |
| LLM cluster summarization is slow for large runs | Batch: max 200 turns per analysis run; warn researcher if limit hit |

---

---

## Phase 42 — Longitudinal Insight Tracking

**Status: COMPLETED — 327 total tests pass, zero failures, zero errors (2:28 runtime)**

### Validation findings (2026-07-08)

Before finalising Phase 42, three specific hypotheses were tested empirically against the live database (29 respondent turns, 5 WhatsApp sessions):

---

#### Validated Q1 — Automatic centroid detection (no topic pre-selection required)

**Test:** Run clustering across ALL respondent turns with no topic filter. Does the algorithm find meaningful themes without the researcher nominating a topic?

**Result:** Algorithmically yes — silhouette 0.368 at k=5, 0.405 at k=9. Natural clusters emerged:
- Cluster: Price-quality trade-off ("I valórate the quality and price", "trying to stay mid-range", "price, value-added relationship")
- Cluster: Vet / formula recommendation ("approved by vets", "Vet recommendation", "Formula for my dog")
- Cluster: Ingredient / brand perception ("Ingredients and brand reputation", "Breed size and calorie content")

**Critical finding — data quality gate is mandatory:** 34% of turns (10/29) had **empty content** (respondents simply did not reply to several questions in those sessions). A further 24% were noise turns: "Quit", "Can you hear me now?", "do you speak Spanish", "can you create a Python script", "A lot!", "It influences a lot of" (truncated messages). After removing empty + noise, ~12 substantive turns remained from 29. Without the quality gate, these contaminate every cluster.

**Design consequence:** A **content quality pre-filter** is a mandatory step before any clustering. The filter must:
1. Exclude empty content (`len(content.strip()) == 0`)
2. Exclude below-threshold turns (< `MIN_FRAGMENT_WORDS`, default = 5 words)
3. Flag opt-out patterns ("Quit", "Stop", "salir") — these are session artefacts, not responses

Topic pre-selection becomes **optional**: the researcher can cluster all turns (discovery mode) or filter to a specific topic (focus mode). Both paths must go through the quality gate first.

---

#### Validated Q2 — Semantic splitting of responses

**Test:** Do respondents give multi-topic answers within a single turn that would be diluted by whole-turn embedding?

**WhatsApp data (1–10 words per turn):** No splitting needed. Short responses like "Royal canin", "Vet recommendation", "77 euros" are already single-concept units. Splitting would be destructive.

**Voice data (25–41 words per turn):** Splitting is **essential**. Measured intra-turn sentence similarity:
- Turn 1 (41 words) → 2 sentences, similarity = **0.113** (very different meanings in same turn)
- Turn 2 (26 words) → 2 sentences, similarity = **0.113**
- Turn 3 (26 words) → 3 sentences, similarity = **0.172**
- Turn 4 (41 words) → 6 sentences, similarity = **0.061** (extremely diverse within one turn)

A similarity of 0.06–0.17 between sentences within a single turn is lower than the inter-cluster distance (~0.3–0.5). Embedding the turn as a whole would average these into a centroid that fits no cluster cleanly.

**Design consequence:** Introduce an **`interview_fragments`** table as the unit of embedding and clustering — not `interview_turns`. Rules:
- WhatsApp turn (`len ≤ 25 words`): 1 turn → 1 fragment (no split)
- Voice turn (`len > 25 words`): 1 turn → N fragments via sentence boundary splitting (`(?<=[.!?])\s+`), each fragment ≥ `MIN_FRAGMENT_WORDS` words
- `interview_fragments` has FK back to `interview_turns` (`turn_id`) for context retrieval
- Embeddings are stored on `interview_fragments`, not `interview_turns`
- Quality gate also applies at fragment level (fragments < MIN_FRAGMENT_WORDS dropped)

This supersedes the embedding column on `interview_turns` introduced in Phase 41d. The Phase 41 migration will add the fragments table alongside it.

---

#### Validated Q3 — Local LLM for insight title generation

**Test:** Is the local LLM (LM Studio) usable for generating cluster labels from respondent quotes?

**Setup:** Model `qwen3.6-35b-a3b-mlx` running locally at `http://127.0.0.1:1234/v1`. Already confirmed producing real interview questions and evaluation responses (Phase 40f real-phone validation, 2026-07-06).

**API layer already implemented:** `src/analysis/summarizer.py` (Phase 41e) already contains `label_cluster()`, `summarize_cluster()`, and `summarize_overall()` — all calling `_build_llm()` + `_retry_invoke()` via `asyncio.to_thread()`. The code path is tested and working.

**Expected latency:** `qwen3.6-35b-a3b-mlx` is a 35B parameter model quantised to ~3–4 bits (~15–20 GB). Label generation (short prompt + 3–5 word output): estimated 2–8 seconds per cluster on Apple Silicon. For 5 clusters: 10–40 seconds total. Acceptable for an on-demand analysis run.

**Design consequence:** Reuse `summarizer.py` unchanged. Add two safeguards:
1. **LM Studio health check** before running analysis: `GET /v1/models` with 3s timeout. If unreachable → use top representative quote (the fragment closest to the centroid) as the label, skip LLM summaries, return `llm_available: false` in the result.
2. **Document LM Studio as a required runtime dependency** in the UI (show a warning banner if `/v1/models` returns an error when the researcher opens the Analysis tab).

---

#### Updated architectural decisions from validation

| Decision | Before validation | After validation |
|---|---|---|
| Topic selection | Mandatory (researcher picks topic) | Optional — discovery mode (all turns) and focus mode (one topic) |
| Embedding unit | `interview_turns.embedding` (1 turn = 1 vector) | `interview_fragments` table (1 sentence = 1 vector for voice; 1 turn = 1 vector for WhatsApp) |
| Content quality | Not gated | Mandatory pre-filter: empty content and < 5-word turns excluded before any clustering |
| LLM for labels | New component needed | Already in `src/analysis/summarizer.py` — reuse directly |
| LLM unavailability | Not handled | Fallback: top-quote-as-label; `llm_available: false` flag in API response |

---

#### Clustering properties confirmed (unchanged)

Agglomerative clustering with cosine distance is **fully deterministic** — identical inputs produce identical labels and centroids every run. This is the critical property that makes centroid comparison across time possible. Centroid-to-centroid cosine similarity when comparing runs on identical data ranges **0.41–0.85**. Threshold **0.65** separates "same cluster recognised" from "genuinely new cluster". Silhouette at k=5 on current data: 0.368.

#### Current temporal data constraint (unchanged)

All 29 embeddable turns are from 2026-07-07. Voice sessions from 2026-06-28 have zero turns in `interview_turns` — the migration extracted metadata but not transcript content. Phase 42a fixes this. After 42a: 2 time periods available.

#### Why re-clustering per time window is wrong (unchanged)

Sliding-window clustering produces inconsistent labels across windows. The correct design is a **reference run**: cluster once to establish stable centroid vectors, then assign new turns by nearest-centroid distance. New patterns surface as fringe assignments or as unmatched centroids when comparing reference runs over time.

#### Definition of a valid insight (updated)

> "A valid insight is a trend of connected inputs."

Operationally, using `interview_fragments` as the unit:
- **Connected inputs** = fragments assigned to the same cluster (cosine distance < 0.45 to centroid)
- **Trend** = cluster membership grows, persists, or newly appears across at least two distinct time periods
- **Valid** = meets: ≥ 3 fragments from ≥ 2 distinct respondents, appearing in ≥ 2 distinct time buckets
- Noise exclusion: fragments from below-quality turns (empty, < 5 words, opt-out) excluded at fragment level

---

### Phase 42a — Voice turn extraction + interview_fragments architecture (prerequisite)

**Status: COMPLETED — 19 tests pass (`tests/test_analysis_42a.py`)**

**Goal:** (1) Extract respondent turns from voice `.md` reports and insert into `interview_turns`. (2) Introduce the `interview_fragments` table as the embedding unit, replacing the embedding column on `interview_turns`. Without both, the June 28 voice data is invisible AND voice responses embed as diluted multi-concept vectors.

#### Voice report format (confirmed parseable)

The `## Full Interview Transcript` section uses:
```
Interviewer: <text>
Interviewee: <text>
```

Regex `^(Interviewer|Interviewee): (.+)$` with `re.MULTILINE` → 8–10 turns per report (confirmed on `interview_report_20260628_150939.md` → 10 turns).

#### Content quality gate (new — required before embedding)

Before any turn is stored as a fragment, it must pass:
1. `len(content.strip()) > 0` — exclude empty turns (10/29 = 34% of current WhatsApp data)
2. `word_count(content) >= 5` — exclude sub-threshold responses ("A lot!", "Royal canin", "Quit")
3. Pattern exclude: `content.strip().lower() in OPT_OUT_KEYWORDS` — opt-out artefacts

Turns that fail the gate are stored in `interview_turns` with `quality_pass = 0`. They are never fragmented or embedded, and are excluded from all clustering and analysis queries.

#### interview_fragments table (new)

```sql
CREATE TABLE IF NOT EXISTS interview_fragments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id      INTEGER NOT NULL REFERENCES interview_turns(id),
    interview_id TEXT NOT NULL,
    fragment_idx INTEGER NOT NULL,         -- position within the turn (0-based)
    content      TEXT NOT NULL,
    embedding    BLOB,                     -- float32 384-dim; NULL until computed
    created_at   TEXT NOT NULL,
    UNIQUE(turn_id, fragment_idx)
);

CREATE INDEX IF NOT EXISTS idx_fragments_interview ON interview_fragments(interview_id);
CREATE INDEX IF NOT EXISTS idx_fragments_no_emb ON interview_fragments(id) WHERE embedding IS NULL;
```

#### Fragmentation rules

```
WhatsApp turn (word_count ≤ 25):
    → 1 fragment = full content

Voice turn (word_count > 25):
    → split on sentence boundaries: re.split(r'(?<=[.!?])\s+', content)
    → keep fragments where word_count(fragment) >= 5
    → store each as a separate interview_fragments row
```

Validated rationale: intra-turn sentence similarity for voice turns = 0.06–0.17 (measured on real data), meaning sentences within a single voice turn are semantically more different than turns from different clusters. Embedding the full turn would average across unrelated concepts.

#### interview_turns quality_pass column

```sql
ALTER TABLE interview_turns ADD COLUMN quality_pass INTEGER NOT NULL DEFAULT 1;
```

All new turns written with `quality_pass = 1` if they pass the gate, `0` if not. Migration backfills existing rows.

#### EmbeddingWorker update

`EmbeddingWorker` now queries `interview_fragments WHERE embedding IS NULL` (not `interview_turns`). The `interview_turns.embedding` column from Phase 41d becomes unused but is not dropped (backward compatibility). All clustering and analysis code must use `interview_fragments` as the embedding source.

**Files to modify:**
- `scripts/migrate_41a.py` — add `_extract_voice_report_turns`, `_build_fragments`, `_backfill_quality_pass`
- `src/persistence/interviews.py` — add `InterviewRepository.record_fragment()`, `get_unembedded_fragments()`, `update_fragment_embedding()`, `get_fragments_for_analysis()`
- `src/analysis/embedder.py` — switch from `interview_turns` to `interview_fragments`

**Test gate:** After migration: ≥16 voice turns in `interview_turns`; voice turns with >25 words have ≥2 rows in `interview_fragments`; WhatsApp turns with ≤25 words have exactly 1 fragment; empty/noise turns have `quality_pass=0` and zero fragments; fragments table has embeddings after one `process_batch()` cycle.

---

### Phase 42b — Persist analysis runs (operates on interview_fragments)

**Status: COMPLETED — 13 tests pass (`tests/test_analysis_42b.py`)**

**Goal:** Store clustering results durably so they can be compared across time and retrieved without re-running. All clustering now operates on `interview_fragments`, not `interview_turns`.

#### New tables

```sql
CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id          TEXT NOT NULL PRIMARY KEY,  -- "run_{uuid8}"
    created_at      TEXT NOT NULL,
    topic_focus     TEXT NOT NULL,
    interview_ids   TEXT NOT NULL,              -- JSON array
    k               INTEGER NOT NULL,           -- number of clusters
    silhouette      REAL NOT NULL,
    turn_count      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_clusters (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL REFERENCES analysis_runs(run_id),
    cluster_id  INTEGER NOT NULL,
    label       TEXT,
    summary     TEXT,
    centroid    BLOB NOT NULL,                  -- float32 384-dim, L2-normalised
    size        INTEGER NOT NULL,
    UNIQUE(run_id, cluster_id)
);

CREATE TABLE IF NOT EXISTS fragment_cluster_assignments (
    fragment_id INTEGER NOT NULL,               -- references interview_fragments.id
    run_id      TEXT NOT NULL,
    cluster_id  INTEGER NOT NULL,
    distance    REAL NOT NULL,                  -- cosine distance (1 - similarity)
    is_fringe   INTEGER NOT NULL DEFAULT 0,     -- 1 if distance > 0.45
    PRIMARY KEY (fragment_id, run_id)
);

CREATE INDEX IF NOT EXISTS idx_assignments_run_cluster
    ON fragment_cluster_assignments(run_id, cluster_id);
```

**Key decisions:**
- `centroid BLOB` stores the float32 384-dim average embedding of cluster members, L2-normalised. This is the reference vector for future assignment of new turns.
- `distance` in assignments is cosine distance (1 − similarity), not cosine similarity, so lower = closer = better match. Stored for filtering "fringe" assignments (distance > 0.5 = turn doesn't fit well in any cluster).
- `silhouette` on `analysis_runs` allows the researcher to see run quality at a glance.

**Files to create/modify:**
- `src/persistence/interviews.py` — add `AnalysisRunRepository` or extend `InterviewRepository` with run/cluster/assignment methods
- `src/analysis/clustering.py` — return centroid vectors alongside cluster objects
- `scripts/migrate_41a.py` — add schema creation

**Test gate:** Persist a run, retrieve it, verify centroids deserialise correctly; assignment round-trip; unique constraint on (run_id, cluster_id).

---

### Phase 42c — Turn assignment API

**Status: COMPLETED — 10 tests pass (`tests/test_analysis_42c.py`)**

**Goal:** Given a reference run (with stored centroids), assign any new turns to the nearest centroid without re-clustering. This is the O(N × K) step that replaces O(N² clustering) for incremental data.

#### Assignment algorithm

```
For each unassigned turn in topic_focus + interview_ids:
    vec = blob_to_vector(turn.embedding)
    distances = [1 - dot(vec, centroid_i) for each cluster i]
    best_cluster = argmin(distances)
    best_distance = min(distances)
    store TurnClusterAssignment(turn_id, run_id, best_cluster, best_distance)
```

A turn with `best_distance > 0.45` is a "fringe" assignment — it doesn't fit well into any existing cluster and is a candidate for signalling a new emerging cluster in future runs.

**New `POST /api/analysis/assign` endpoint:**
```json
{
  "run_id": "run_abc123",
  "interview_ids": ["wa_xxx", "wa_yyy"]
}
→ { "assigned": 14, "fringe": 2, "unembedded": 0 }
```

**Files to create/modify:**
- `src/analysis/clustering.py` — `assign_to_run(run_id, turns) → assignments`
- `src/api/analysis_routes.py` — `POST /api/analysis/assign`
- `src/persistence/interviews.py` — `save_assignments`, `get_assignments_for_run`

**Test gate:** Run a reference clustering, save it, add 5 new turns, assign → correct cluster IDs returned; fringe turns correctly identified; unembedded turns skipped gracefully.

---

### Phase 42d — Temporal aggregation and insight scoring

**Status: COMPLETED — 15 tests pass (`tests/test_analysis_42d.py`)**

**Goal:** Group turn assignments by time bucket and compute trend metrics per cluster. Output the insight objects that drive the UI.

#### Temporal aggregation

Interviews have `created_at` timestamps. Group by configurable time bucket:
- `"day"` — useful during active data collection
- `"week"` — default; balances granularity with sample size
- `"month"` — useful for long-running studies

For each `(bucket, cluster_id)` pair, compute:
```python
{
  "bucket": "2026-W27",
  "cluster_id": 3,
  "turn_count": 6,
  "interview_count": 2,      # distinct sessions
  "respondent_count": 2,     # distinct respondents (by interview_id)
  "avg_distance": 0.22,      # compactness within cluster at this time
  "fringe_count": 1          # turns with distance > 0.45
}
```

#### Insight scoring algorithm

An **insight** is a cluster entry in the temporal timeline. It is scored 0–1 on two axes:

**Support score** = how many distinct respondents said something semantically similar
```
support = min(1.0, respondent_count / 5)   # 5 respondents = full support
```

**Trend score** = the temporal pattern
```
if cluster first appears in this bucket → "emerging"   (high trend score)
if cluster is present in ≥3 consecutive buckets → "established"
if cluster is shrinking over last 3 buckets → "fading"
if cluster appears, disappears, reappears → "recurring"
```

**Validity gate:**
- Must have `respondent_count ≥ 2` (one person is not a trend)
- Must appear in `≥ 2 distinct time buckets` OR have support_score ≥ 0.4 (at least 2 respondents in same period)
- Fringe turns excluded from trend scoring (distance > 0.45)

#### New cluster detection between runs

When comparing run T to run T+1:
```
For each cluster C_new in T+1:
    best_match_sim = max(cosine_sim(C_new.centroid, C_old.centroid) for C_old in T)
    if best_match_sim < 0.65:
        → NEW_CLUSTER: emerging perspective not present in T
    elif best_match_sim > 0.90:
        → STABLE_CLUSTER: same perspective as in T
    else:
        → DRIFTING_CLUSTER: perspective evolved / broadened
```

**Files to create:**
- `src/analysis/trends.py` — `compute_trends(run_id, time_bucket) → TrendResult`, `score_insight(cluster_timeline) → InsightScore`, `compare_runs(run_id_1, run_id_2) → ClusterDelta`

**Test gate:** Synthetic dataset with 3 clusters, 2 time periods → correct trend labels; new cluster at T+1 detected when sim < 0.65; fading cluster detected when count drops to 0; minimum support gate filters one-respondent signals.

---

### Phase 42e — Trend API endpoints (with LLM health check)

**Status: COMPLETED — 10 tests pass (`tests/test_analysis_42e.py`)**

**Goal:** REST endpoints that return structured trend results. LLM label generation is handled by the existing `src/analysis/summarizer.py` with a mandatory health-check fallback.

#### LM Studio health check

Every call to `POST /api/analysis/trends/run` first calls `GET http://127.0.0.1:1234/v1/models` with a 3-second timeout:
- **Reachable** → run clustering, assign fragments, call `summarizer.label_cluster()` and `summarizer.summarize_cluster()` for each cluster as today in Phase 41e
- **Unreachable** → run clustering and assignment without LLM; set `cluster.label` = top representative quote (the fragment with minimum cosine distance to centroid, truncated to 60 chars); set `cluster.summary` = `null`; include `"llm_available": false` in the response

This is the same model (`qwen3.6-35b-a3b-mlx`) and calling pattern already validated in Phase 40f (real WhatsApp sessions) and Phase 41e (cluster summarization). No new LLM code needed — reuse `src/analysis/summarizer.py` unchanged.

**Latency:** Confirmed ~2–8s per cluster label for this model on Apple Silicon. Analysis with 5 clusters = 10–40s total LLM time. Run on background thread via `asyncio.to_thread()` (already implemented).

#### Routes (mounted at `/api/analysis`)

| Method | Path | Body / Query | Response |
|---|---|---|---|
| `POST` | `/api/analysis/trends/run` | `{topic_focus, interview_ids[], time_bucket, min_support}` | `TrendResult` |
| `GET` | `/api/analysis/trends/{run_id}` | — | Saved `TrendResult` |
| `GET` | `/api/analysis/trends/{run_id}/timeline` | `?bucket=week` | Time-bucketed cluster counts |
| `POST` | `/api/analysis/trends/compare` | `{run_id_1, run_id_2}` | `ClusterDelta` |

#### `TrendResult` schema

```json
{
  "run_id": "run_abc123",
  "topic_focus": "premium pricing",
  "time_bucket": "week",
  "interview_count": 7,
  "turn_count": 24,
  "timeline": [
    {
      "bucket": "2026-W26",
      "cluster_weights": { "0": 4, "1": 2, "2": 0, "3": 1 }
    },
    {
      "bucket": "2026-W27",
      "cluster_weights": { "0": 3, "1": 4, "2": 3, "3": 0 }
    }
  ],
  "insights": [
    {
      "cluster_id": 1,
      "label": "Value-conscious buyers",
      "trend": "growing",
      "support_score": 0.6,
      "first_seen": "2026-W26",
      "representative_quotes": ["I'd pay more if...", "..."],
      "summary": "Respondents accept premium pricing when..."
    },
    {
      "cluster_id": 2,
      "label": "Quality-first mindset",
      "trend": "emerging",
      "support_score": 0.4,
      "first_seen": "2026-W27",
      "representative_quotes": ["The ingredient list..."],
      "summary": "New cluster from W27: respondents increasingly citing..."
    }
  ]
}
```

**Files to create/modify:**
- `src/api/analysis_routes.py` — 4 new routes
- `src/api/server.py` — no change needed (router already mounted)

**Test gate:** `POST /trends/run` returns 200 with timeline array; `GET /trends/{run_id}` returns persisted result; `POST /trends/compare` returns delta with correct new/stable/drifting labels; blank topic → 422; unknown run_id → 404.

---

### Phase 42f — Trend visualization UI

**Status: COMPLETED — 10 tests pass (`tests/test_analysis_42f.py`)**

**Goal:** Extend the Analysis tab with a Trends sub-view where researchers can see cluster evolution over time and read scored insights.

#### LM Studio warning banner

If `/v1/models` is unreachable when the Analysis tab opens, show a yellow banner:
```
⚠ LM Studio not running — cluster labels will use representative quotes instead of AI summaries.
  Start LM Studio and reload to enable AI summaries.
```

#### Discovery mode vs Focus mode

Two modes selectable in the query builder:
- **Discovery** (default): no topic filter — cluster ALL respondent fragments across selected interviews. The algorithm finds themes automatically. Researcher sees what topics naturally emerge.
- **Focus**: researcher selects a specific topic → only fragments from that topic are clustered → deeper sub-theme analysis within one topic.

Both modes apply the content quality gate before clustering.

#### Navigation

Add a tab switcher within the Analysis page (not a new top-level nav tab):

```
📊 Analysis
  [Static Analysis] [Trend Tracker]
```

"Static Analysis" = Phase 41 view (pick interviews + optional topic, run clustering, get summary).
"Trend Tracker" = Phase 42 view — adds timeline, trend badges, insight scores.

#### Trend Tracker layout

```
┌──────────────────────────────────────────────────────────────┐
│ Topic: [ premium pricing ▾ ]  Bucket: [ Week ▾ ]  [Run]      │
├─────────────────────────────────────────────────────────────┤
│ INSIGHTS (3)                                                  │
│ ┌──────────────────────────┐ ┌──────────────────────────┐   │
│ │ 🌱 EMERGING              │ │ 📈 GROWING               │   │
│ │ Quality-first mindset    │ │ Value-conscious buyers   │   │
│ │ First seen: W27          │ │ W26: ██  W27: █████      │   │
│ │ 2 respondents            │ │ 5 respondents across 3   │   │
│ │ "The ingredient list..." │ │ sessions                 │   │
│ └──────────────────────────┘ └──────────────────────────┘   │
│                                                              │
│ TIMELINE                                                     │
│      W26   W27   W28                                         │
│ C1   ████  ███   ██    Value-conscious                       │
│ C2   ░░░   ████  ████  Quality-first (EMERGING W27)          │
│ C3   ██    ██    ░░░   Price-resistant (FADING)              │
└──────────────────────────────────────────────────────────────┘
```

**Components to build:**
- `TrendTimeline.tsx` — horizontal bar chart (CSS-only, no D3): one row per cluster, one column per bucket, bar width = turn count
- `InsightCard.tsx` — card with trend badge (🌱 Emerging / 📈 Growing / 📉 Fading / 🔁 Recurring), support score bar, representative quotes
- `TrendDashboard.tsx` — parent page with query controls and the two components above

**Files to create:**
- `frontend/src/components/TrendTimeline.tsx`
- `frontend/src/components/InsightCard.tsx`
- `frontend/src/pages/TrendDashboard.tsx`

**Files to modify:**
- `frontend/src/pages/AnalysisDashboard.tsx` — add [Static Analysis] / [Trend Tracker] tab switcher
- `frontend/src/types/analysis.ts` — add `TrendResult`, `InsightScore`, `TimelineBucket`

**Test gate:** UI builds without TypeScript errors; `TrendTimeline` renders with mocked data (3 clusters × 3 weeks); `InsightCard` shows correct badge for emerging/growing/fading; query controls populate from `GET /api/analysis/topics`; run button calls `POST /api/analysis/trends/run`.

---

### Execution order and dependencies

```
42a (voice turn extraction) — prerequisite for meaningful temporal data
  → 42b (persist runs)       — needed before assignment
  → 42c (assignment API)     — needs 42b
  → 42d (trend scoring)      — needs 42b + 42c
        → 42e (API)          — needs 42d
              → 42f (UI)     — needs 42e
```

42b and 42c can be built in parallel with 42d (scoring algorithm can be unit-tested with synthetic data).

### Data requirements and minimum viable conditions

| Condition | Minimum for trend | Current state |
|---|---|---|
| Time periods | ≥ 2 distinct buckets | 1 (all sessions on 2026-07-07); 2 after 42a voice fix |
| Respondent turns | ≥ 6 per topic per period | 6–12 in July; ~4–8 in June after 42a |
| Distinct respondents | ≥ 3 per trend | 2–3 per topic today |
| Cluster stability | Silhouette > 0.20 | 0.37 confirmed |

The system degrades gracefully: if only 1 time period exists, trend analysis shows a "static snapshot" rather than a timeline and disables trend badges. If a cluster has support from only 1 respondent, it is shown but marked "weak signal — single respondent".

### Risks and mitigations

| Risk | Mitigation |
|---|---|
| Too few data points for trend detection | Graceful degradation: static snapshot with "insufficient temporal data" banner when only 1 time period; minimum 2 periods enforced at API level |
| Empty / noise turns contaminate clusters (validated: 34% empty, 24% noise in current data) | Mandatory content quality gate — 5-word minimum, empty excluded, opt-out patterns excluded — applied before fragment creation |
| Voice turn semantic dilution (validated: intra-sentence sim 0.06–0.17) | Sentence-level fragmentation for turns >25 words — each fragment embeds independently and assigns to its own cluster |
| LM Studio not running when analysis triggered | Health check on every `POST /trends/run` with 3s timeout; fallback to representative-quote-as-label; `llm_available: false` in response |
| Fragment explosion: one long voice response → many fragments, inflating cluster sizes | Fragment count capped at 10 per turn; short sentences (< 5 words) dropped at fragmentation time |
| Cluster label inconsistency across runs | Labels re-generated per run by LLM; never rely on label text for cross-run matching — use centroid cosine similarity (≥ 0.65 = same cluster) |
| Voice turns have imprecise topic labels (whole-interview label) | Acceptable for V1 — topic label is used as optional filter, not as ground truth; fragment-level topic labelling is a future improvement |

---

## Phase 43 — Open Source MIT Release

**Status: COMPLETED**

**Goal:** Prepare the codebase for public release under the MIT License.

### Changes made

| File | Change |
|---|---|
| `LICENSE` | New — MIT License, copyright Federico Baguear 2026 |
| `CONTRIBUTING.md` | New — setup instructions, test gate, credential policy |
| `README.md` | License section updated from "Internal use only" to MIT; example phone → `+15550001234` |
| `src/voice_interface.py` | Hardcoded LiveKit API key and secret replaced with `devkey` / `devsecret` (override via `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` in `.env`) |
| `.env.example` | Added all missing variables: LiveKit, WhatsApp/Twilio, `WHATSAPP_INVITE_TEXT`; all secrets use clearly fictional placeholder values |
| `.gitignore` | Added `data/` (covers SQLite + WAL), `.DS_Store`, `SONDEA_HTML/`; replaced partial database path entries |
| `scripts/kickoff_whatsapp.py` | Default phone replaced `+34666278061` → `+15550001234` |
| `tests/test_whatsapp_40*.py` | `TEST_PHONE` constant: `+34666278061` → `+15550001234` |
| `tests/test_analysis_41*.py` | Same phone replacement |
| `tests/test_persistence.py` | Same phone replacement |
| `frontend/src/components/WaNewInterviewModal.tsx` | Placeholder phone in UI → `+15550001234` |
| `plan.md` | Phone references in real-device test notes → `+15550001234` |

### What was NOT in git history

`.env` was gitignored throughout the project's history — real Twilio and LiveKit credentials were never committed. Verified with `git log -- .env` (no results).

### Remaining considerations for production open-source deployment

- Rotate the Twilio `TWILIO_AUTH_TOKEN` and LiveKit `LIVEKIT_API_KEY/SECRET` after any public repository push (precautionary — credentials were in `.env` only, but rotation is best practice).
- The `data/` directory (SQLite with respondent transcripts) must never be committed — now enforced by `.gitignore`.
- WhatsApp channel requires a Twilio account and Meta WABA approval (see Phase 40g). The sandbox number (`+14155238886`) is Twilio-provided and safe to document publicly.

---

## Phase 44 — Interview flow fix: coverage tracking, history-aware questions, interview completion

**Status: COMPLETED — 24/24 tests pass (`tests/test_interview_flow_44.py`)**

### Channel scope

The bugs split by channel. The WhatsApp path goes through `src/nodes.py` via the compiled LangGraph graph (correct evaluator-before-generation order, `route_graph` coverage termination). The LiveKit voice path uses its own custom turn loop with critical omissions.

| Bug | Affects | Root cause location |
|---|---|---|
| Evaluator runs after question generation | **LiveKit only** | `src/api/livekit_agent.py` main loop |
| No coverage-complete termination | **LiveKit only** | `src/api/livekit_agent.py` main loop |
| Snapshot sends hardcoded coverage metadata | **LiveKit only** | `src/api/livekit_agent.py` broadcast snapshot |
| `current_topic` missing from graph result | **WhatsApp only** | `src/channels/whatsapp/turn_engine.py` `_advance_graph` |
| WhatsApp turn persistence stores wrong topic | **WhatsApp only** | `src/channels/whatsapp/turn_engine.py` `_handle_inbound_locked` |

### What was changed

**`src/api/livekit_agent.py`**

- Added `import math`
- Added `topic_turn_counts` and `topic_confidence` dicts to loop initialization
- Reordered main turn loop: `_evaluate_response` now runs BEFORE `_select_topic` and `_generate_utterance` (on turn 1, `current_topic` is `None` so evaluation is skipped for the greeting reply)
- After evaluation, `topic_turn_counts[current_topic] += 1` and `topic_confidence[current_topic]` are updated from the evaluator's returned confidence
- Added coverage-complete exit condition mirroring `route_graph` (all covered OR 3/4 addressed, guarded by `MIN_TURNS_BEFORE_END`); the final respondent turn is persisted to history/DB before breaking
- Greeting snapshot uses `{t: 0.0}` / `{}` instead of `{t: 50}` / `{}`
- Per-turn snapshot uses `dict(topic_confidence)` / `dict(topic_turn_counts)` instead of hardcoded values
- Extended `_evaluate_response` return to `tuple[dict[str, str], float, float]` — third value is confidence (0.0 on failure)

**`src/channels/whatsapp/turn_engine.py`**

- `_advance_graph` return dict now includes `"current_topic": result.get("current_topic", "")`
- `_handle_inbound_locked` topic derivation uses `result.get("current_topic") or next(...)` instead of always guessing from coverage

### Test gate (24/24 PASSED — `tests/test_interview_flow_44.py`)

| Class | Tests | What they verify |
|---|---|---|
| `TestEvaluatorOrder` | 4 | 3-value return; zero confidence on failure; coverage is updated before topic selection |
| `TestCoverageTermination` | 6 | Exits on all-covered; exits on 3/4 threshold; does not exit below MIN_TURNS; does not exit with insufficient coverage; single-topic; env-var gate |
| `TestSnapshotFields` | 5 | topic_turn_counts increments; topic_confidence set from evaluator; snapshot not hardcoded; zero confidence preserved; confidence extracted correctly |
| `TestNoRepeatedQuestions` | 3 | fully_covered topic never re-selected; unaddressed topics take priority; falls back to partially_covered when all addressed |
| `TestAdvanceGraphCurrentTopic` | 2 | `_advance_graph` includes `current_topic` key; value matches graph state |
| `TestPersistTurnsUsesCurrentTopic` | 4 | Prefers current_topic over coverage guess; falls back correctly when empty; None when nothing addressed; documents old bug behavior |

---

## Phase 45 — Paralinguistic analysis + acoustic emotion (both channels)

**Status: COMPLETED — 48/48 tests pass (`tests/test_voice_features_45.py`)**

### Design principle: divergence as triage signal

Acoustic emotion labels are not trusted in isolation. Instead, dimensional emotion (valence/arousal/dominance) is generated as per-turn metadata and compared against text sentiment (VADER). The **text–acoustic divergence** score drives a **SME review flag** — a binary signal that tells researchers which turns warrant human interpretation rather than automated inference. This keeps the pattern consistent with the project's "don't let one signal source drive conclusions unchecked" approach.

Typical flagged patterns:
- Positive words + negative acoustic tone → possible social-desirability masking
- Positive words + high vocal arousal → possible stress behind positive framing
- High divergence (> 0.5) regardless of direction → ambiguous signal requiring review

### Motivation

The current pipeline discards everything except the text of each respondent answer. Both the voice waveform and async response patterns carry signals about engagement and certainty that can sharpen follow-up questions in real time and enrich post-hoc analysis.

The phase covers **three input types** across the two channels:

| Input | Channel | Signals available |
|---|---|---|
| Live microphone audio | LiveKit voice | Pitch, energy, speaking rate, VAD-measured pause, voice quality (HNR) |
| WhatsApp voice note audio | WhatsApp | Same audio signals — OGG already downloaded and converted to WAV for Whisper |
| WhatsApp text message | WhatsApp | Response latency (async pause), message length, text hesitation markers |

All three types populate the same `interview_turns` columns. Audio columns are `NULL` for text messages; `response_latency_ms` is `NULL` for live voice.

### Open-source toolchain

| Library | What it provides | Why chosen |
|---|---|---|
| `librosa` | Pitch via YIN/pYIN, RMS energy | Pure Python, CPU-friendly |
| `parselmouth` | Praat-quality F0, HNR, jitter, shimmer | Gold standard for speech quality; Python bindings |

No additional audio capture needed. LiveKit provides `utterance_audio` (WAV bytes) at the Whisper call point. WhatsApp's `_transcribe_voice_note` already downloads `audio_bytes` (OGG → WAV) — currently discarded after transcription.

### Paralinguistic features per respondent turn

```python
@dataclass
class VoiceMetadata:
    # Audio — populated for LiveKit voice and WA voice notes; None for WA text
    pitch_mean_hz: float | None
    pitch_std_hz: float | None
    speaking_rate_wpm: float | None
    energy_rms: float | None
    voice_quality_hnr: float | None
    duration_ms: int | None
    pause_before_ms: int | None        # LiveKit: VAD gap; WA voice note: same; None for WA text
    # Async timing — WhatsApp text only
    response_latency_ms: int | None    # ms since last outbound message
    # Text — all modalities
    hesitation_count: int              # "um", "uh", "er", "you know", "hmm", "well..."
    message_word_count: int
```

### Schema additions (`_ensure_voice_metadata_schema()` in `scripts/migrate_41a.py`)

```sql
ALTER TABLE interview_turns ADD COLUMN pitch_mean_hz REAL;
ALTER TABLE interview_turns ADD COLUMN pitch_std_hz REAL;
ALTER TABLE interview_turns ADD COLUMN speaking_rate_wpm REAL;
ALTER TABLE interview_turns ADD COLUMN energy_rms REAL;
ALTER TABLE interview_turns ADD COLUMN voice_quality_hnr REAL;
ALTER TABLE interview_turns ADD COLUMN duration_ms INTEGER;
ALTER TABLE interview_turns ADD COLUMN pause_before_ms INTEGER;
ALTER TABLE interview_turns ADD COLUMN response_latency_ms INTEGER;
ALTER TABLE interview_turns ADD COLUMN hesitation_count INTEGER;
ALTER TABLE interview_turns ADD COLUMN message_word_count INTEGER;
```

### Schema additions (17 new columns, idempotent migration via `InterviewRepository.open()`)

```sql
-- Acoustic (audio channels): pitch_mean_hz, pitch_std_hz, speaking_rate_wpm,
--   energy_rms, voice_quality_hnr, duration_ms, pause_before_ms
-- Timing (WhatsApp text only): response_latency_ms
-- Text (all modalities): hesitation_count, message_word_count
-- Dimensional emotion (audio): acoustic_valence, acoustic_arousal, acoustic_dominance
-- Text sentiment: text_valence
-- Divergence analysis: text_acoustic_divergence, sme_review_flag, sme_flag_reason
```

### Architecture by channel

**LiveKit voice**: `analyse_voice(wav_bytes, transcript, pause_before_ms)` in `asyncio.to_thread()` after STT. Runs pitch (librosa YIN), RMS, speaking rate, HNR (parselmouth, gracefully skipped on Python 3.14+), and dimensional emotion (audEERING wav2vec2 if model downloaded). Voice signal injected into `_generate_utterance()` as appended urgency text.

**WhatsApp voice notes**: New `_transcribe_and_analyse_voice_note()` replaces `_transcribe_voice_note()`. Reads the 16kHz WAV bytes before deleting temp files, runs `analyse_voice()` in thread. Metadata stored in `_persist_turns()` via `update_turn_voice_metadata()`.

**WhatsApp text**: `analyse_text_only()` computes `response_latency_ms` (from `session.last_outbound_at`), VADER text valence, hesitation count, word count. `voice_signal` injected into `ainvoke` resume input as `"voice_signal"` key when any signal exceeds its threshold. `interviewer_node` reads it from state, appends as `RESPONDENT ENGAGEMENT SIGNAL: …` in `probe_note`, and clears the field after use. Ordinary neutral messages produce an empty `voice_signal` and inject nothing.

### Divergence + SME flagging

```
text_acoustic_divergence = |text_valence − acoustic_valence| / 2  ∈ [0, 1]

Flag when divergence > 0.35 AND any pattern:
  A. text_v > +0.20 AND acoustic_v < −0.10  → "positive text, negative acoustic tone"
  B. text_v > +0.20 AND arousal > +0.35     → "positive words, high vocal stress"
  C. divergence > 0.50                       → "high divergence"
```

### Files built / modified

| File | Change |
|---|---|
| `src/analysis/voice_features.py` | New — `VoiceMetadata`, `EmotionScore`, `analyse_voice()`, `analyse_text_only()`, `compute_divergence()`, `should_flag_for_sme()`, `build_voice_signal_text()` |
| `src/persistence/interviews.py` | 17 new migration columns in `open()`; `update_turn_voice_metadata()`; `get_sme_flagged_turns()` |
| `src/schema.py` | `voice_signal: str` added to `InterviewState` |
| `src/nodes.py` | `interviewer_node` reads `voice_signal` from state, appends as `RESPONDENT ENGAGEMENT SIGNAL: …` in `probe_note` (injected into LLM system prompt), clears field in return dict |
| `src/api/livekit_agent.py` | Call `analyse_voice()` after STT; pass `voice_signal` to `_generate_utterance()`; DB writer handles `__voice_meta__` queue items |
| `src/channels/whatsapp/turn_engine.py` | `_transcribe_and_analyse_voice_note()`; `analyse_text_only()` for text modality; `voice_signal` in graph resume; `voice_meta` in `_persist_turns()` |
| `src/api/analysis_routes.py` | `GET /api/analysis/sme-review` endpoint with `interview_ids` filter |
| `requirements.txt` | `librosa>=0.10.0`, `parselmouth>=0.4.3`, `vaderSentiment>=3.3.2` |
| `tests/test_voice_features_45.py` | 48 tests — see below |

### Test gate (48/48 PASSED — `tests/test_voice_features_45.py`)

| Class | Tests | What they cover |
|---|---|---|
| `TestPitchExtraction` | 2 | F0 mean ≈ 440 Hz for 440 Hz sine; std non-negative |
| `TestEnergyExtraction` | 2 | RMS near 0 for silence; significant for sine |
| `TestSpeakingRate` | 3 | WPM from word count + duration; word count stored; duration_ms stored |
| `TestHesitationCount` | 4 | Common markers; zero for clean text; case insensitive; empty string |
| `TestDimensionalEmotion` | 3 | [-1,+1] remapping; None when model unavailable; stored in VoiceMetadata |
| `TestTextSentiment` | 4 | Positive/negative/neutral VADER; None for empty text |
| `TestDivergenceAndSMEFlag` | 7 | Divergence formula; max 1.0; zero when equal; flag patterns A/B/C; no flag below threshold; stored in metadata |
| `TestVoiceSignalText` | 8 | Empty for ordinary answer; pause/slow/hesitation/flag/latency/short-reply/negative-valence chips |
| `TestGracefulDegradation` | 3 | Corrupt WAV nulls audio fields but populates text fields; empty bytes; `analyse_text_only` |
| `TestDbSchemaAndRoundTrip` | 3 | All 17 columns present + idempotent; update round-trip; `get_sme_flagged_turns` returns flagged only |
| `TestSchemaVoiceSignalField` | 1 | `voice_signal` in `InterviewState.__annotations__` |
| `TestLiveKitVoiceSignalInjection` | 2 | `voice_signal` param in `_generate_utterance`; signal appears in LLM prompt |
| `TestWhatsAppVoiceSignalInjection` | 4 | Signal in resume input when non-empty; absent when empty; `analyse_text_only` for text modality; SME route registered |

### Post-completion bug fixes (2026-07-10 live testing)

Four bugs found and fixed during first real-session tests with voice notes and text messages:

**Bug 1 — `_persist_turns` turn_number collision on process restart:**
`TurnEngine` is recreated on every webhook call, so `_turn_counters` always reset to `{}`. Every inbound after the first tried `turn_number = 1` → `INSERT OR IGNORE` silently skipped the row → the second respondent's content was never stored → no voice_meta → no badge in the transcript. Fix: `_persist_turns` now queries `MAX(turn_number)` from `interview_turns` at call time and uses `MAX + 1` for the respondent slot, `MAX + 2` for the interviewer slot. Resilient to process restarts.

**Bug 2 — Transcript API did not carry `voice_meta`:**
`_get_transcript` in `whatsapp_routes.py` returned checkpoint messages without any voice metadata. The frontend `WaSessionDetail` tried content-string matching against a separately fetched `GET /api/analysis/turns/{id}` response — but migration-inserted duplicate rows with null metadata caused the content dict to overwrite the acoustic-rich row. Fix: `_get_transcript` now enriches each respondent message with `voice_meta` from the DB at the API level, preferring the row with acoustic data when duplicates exist for the same content.

**Bug 3 — Old server process held stale code:**
The backend uvicorn was started without `--reload`, so changes to `_get_transcript` were never loaded. Fix: backend now started with `--reload` (`uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000 --reload`).

**Bug 4 — Pre-Phase-45 turns showed no badge:**
Turns recorded before Phase 45 was deployed have `text_valence IS NULL`. The existing `POST /api/analysis/backfill-text-meta` endpoint (added in Phase 45) runs VADER + hesitation count for all such turns. Run once after deployment to populate historical sessions.

**Files modified by bug fixes:**
| File | Change |
|---|---|
| `src/channels/whatsapp/turn_engine.py` | `_persist_turns` uses `MAX(turn_number)` from DB; removed `_turn_counters` dict |
| `src/api/whatsapp_routes.py` | `_get_transcript` enriches checkpoint messages with `voice_meta` from DB; prefers acoustic-rich row when duplicate content exists |
| `frontend/src/components/WaSessionDetail.tsx` | Uses `m.voice_meta` from transcript API directly; `turnMeta` content-match as fallback only |
| `frontend/src/pages/ControlRoom.tsx` | DB-derived transcript fallback when `wsMessages` is empty (completed interviews); 15s periodic refresh for live interviews |

### Note on parselmouth (Python 3.14)

`parselmouth` currently fails to import on Python 3.14 due to its `stopit` transitive dependency using the deprecated `pkg_resources`. HNR values are `None` until a compatible build is available. All other features (librosa, VADER, audEERING) work correctly. Graceful degradation is in place.

### Dependencies

```
librosa>=0.10.0         # pitch, RMS — pure Python + numpy
parselmouth>=0.4.3      # Praat Python bindings — F0, HNR (Python 3.14 compat pending)
vaderSentiment>=3.3.2   # text sentiment — no model download, ~250 KB
# audEERING wav2vec2 model downloaded from HuggingFace on first use (~1.2 GB)
# transformers + torch already installed as sentence-transformers dependencies
```

---

## Known Limitations & Future Work

| Area | Current state | Potential improvement |
|---|---|---|
| Report generation | Markdown transcript from `_write_report()` | Integrate with full LangGraph `generate_report_node` for executive summary |
| WhatsApp interface | Planned — see Phases 40a–40g below | Full async interview channel via Twilio |
| SQLite checkpointing | Absorbed into Phase 40a as hard prerequisite | Required for per-turn async resume across restarts |
| Closing statement on stop | Skipped for instant stop UX | Could play async without blocking HTTP response |
| LLM on cloud | LM Studio local only | Add `OPENAI_API_KEY` path for hosted models |
| Multi-interview aggregation | CLI only (`--aggregate`) | Surface in researcher dashboard |
