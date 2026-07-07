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
Phone number (E.164):  [ +34666278061        ]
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
- E.164 validation rejects `+34abc`, `34666278061` (no plus), empty string ✓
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

Two bugs found and fixed during first real-phone test (+34666278061):

**Bug 1 — Double-invited transition in kickoff():**
`WASessionRepository.create()` inserts with `status='invited'`. The subsequent `transition(interview_id, "invited")` raised `ValueError: Illegal transition 'invited' → 'invited'`, which was caught by the `except Exception:` block and logged as "Failed to send invite template" — hiding the real success. Fixed: removed the redundant `transition()` call from `kickoff()`.

**Bug 2 — Hardcoded topics in `_build_graph_session()`:**
`target_topics` was hardcoded to `["market entry strategy", "pricing sensitivity", "brand perception"]` regardless of what topics were passed to `kickoff()`. Fixed: `TurnEngine` now stores `_session_topics[interview_id] = topics` at kickoff time; `_build_graph_session()` reads from there (falls back to defaults on engine restart, where the checkpoint's stored state takes over).

**Real-phone validation (2026-07-06 21:07 CEST):**
- Invite template sent to +34666278061 → marked **read** within minutes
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

**Status: PLANNED**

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

## Known Limitations & Future Work

| Area | Current state | Potential improvement |
|---|---|---|
| Report generation | Markdown transcript from `_write_report()` | Integrate with full LangGraph `generate_report_node` for executive summary |
| WhatsApp interface | Planned — see Phases 40a–40g below | Full async interview channel via Twilio |
| SQLite checkpointing | Absorbed into Phase 40a as hard prerequisite | Required for per-turn async resume across restarts |
| Closing statement on stop | Skipped for instant stop UX | Could play async without blocking HTTP response |
| LLM on cloud | LM Studio local only | Add `OPENAI_API_KEY` path for hosted models |
| Multi-interview aggregation | CLI only (`--aggregate`) | Surface in researcher dashboard |
