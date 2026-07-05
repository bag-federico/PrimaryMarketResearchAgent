# LiveKit E2E Test Framework — Phase 36-livekit

Test file: `tests/test_livekit_e2e.py`

## Quick start

```bash
# All tests (unit + integration + LiveKit server)
pytest tests/test_livekit_e2e.py -v

# Fast (no LiveKit server required)
pytest tests/test_livekit_e2e.py -v -m "not livekit_server"

# LiveKit server layer only
pytest tests/test_livekit_e2e.py -v -m livekit_server
```

## Test layers

### 1. Unit — `TestTokenGeneration`

Validates JWT claim structure without I/O.

| Test | What it verifies |
|---|---|
| `test_respondent_token_claims` | Token is a valid 3-part JWT |
| `test_agent_token_has_room_admin` | Agent token includes `room_admin=True, hidden=True` |
| `test_respondent_and_agent_tokens_differ` | Different identities produce different tokens |
| `test_token_uses_env_credentials` | Missing `LIVEKIT_API_KEY` → HTTP 500 |

### 2. Unit — `TestAudioProcessing`

Validates the entire audio pipeline without network calls.

| Test | What it verifies |
|---|---|
| `test_wav_header_stripped_correctly` | WAV RIFF header correctly stripped; embedded sample rate read |
| `test_resampler_preserves_duration` | 16kHz → 24kHz resampling keeps duration within 2% |
| `test_resampler_noop_same_rate` | Identity returned when from_sr == to_sr |
| `test_subscriber_resample_frame` | AudioFrame resampled 48kHz→16kHz with correct samples_per_channel |
| `test_subscriber_resample_frame_noop` | Same-rate AudioFrame returned as-is (identity) |
| `test_capture_pcm16_sends_chunked_frames` | 10ms chunks (240 samples @ 24kHz) sent to AudioSource |
| `test_capture_pcm16_accepts_wav_wrapped_audio` | WAV-wrapped bytes processed without crash |
| `test_capture_pcm16_noop_on_empty` | Empty bytes → no frames captured |

### 3. Unit — `TestAgentHeuristics`

Validates interviewer strategy logic.

| Test | What it verifies |
|---|---|
| `test_select_topic_prefers_unaddressed` | `_select_topic` picks `unaddressed` over `partially_covered` |
| `test_select_topic_falls_back_to_partial` | Falls back to `partially_covered` when nothing unaddressed |
| `test_select_topic_keeps_current_when_all_covered` | Returns current topic when all are `fully_covered` |
| `test_urgency_normal_at_start` | 0% elapsed → `normal` |
| `test_urgency_caution_at_60_percent` | `ratio > 0.60` → `caution` (boundary is exclusive) |
| `test_urgency_urgent_at_85_percent` | `ratio > 0.80` → `urgent` |
| `test_urgency_wrapup_at_high_coverage` | `ratio > 0.95` → `wrap-up` |
| `test_urgency_wrapup_at_full_coverage` | `coverage_rate >= 0.75` → `wrap-up` regardless of time |
| `test_summary_returns_last_human_turns` | Summary contains last 3 human utterances |
| `test_summary_empty_on_no_human_turns` | Empty history → empty string |

### 4. Integration — `TestHTTPEndpoints`

Tests FastAPI routes via `httpx.AsyncClient` (ASGI transport, no live server needed).

| Test | What it verifies |
|---|---|
| `test_health_check` | `GET /api/health` → `{status: "ok"}` |
| `test_livekit_room_endpoint_requires_credentials` | Missing credentials → HTTP 500 |
| `test_livekit_room_endpoint_generates_token` | `POST /api/livekit/room` returns JWT + room_name |
| `test_agent_token_endpoint_generates_token` | `POST /api/livekit/agent-token` returns JWT |
| `test_list_interviews_returns_list` | `GET /api/interviews` returns array |
| `test_get_nonexistent_interview_is_404` | Unknown ID → HTTP 404 |
| `test_start_livekit_interview_returns_running` | `POST /api/interviews/livekit` → `{status: "running"}` |
| `test_start_livekit_interview_idempotent` | Same `interview_id` twice → same response ID |

> **Route note:** `livekit_endpoint.py` router is mounted with `prefix="/api"` in `server.py`.
> Token endpoints are at `/api/livekit/room` and `/api/livekit/agent-token`.

### 5. Integration — `TestResearcherWebSocket`

Validates the researcher WS sends `{type: "initial"}` and holds the connection open.

**Requires:** `pip install httpx-ws` (currently skipped if not installed)

| Test | What it verifies |
|---|---|
| `test_researcher_ws_sends_initial_message` | First message is `{type:"initial", interview_id:...}` |
| `test_researcher_ws_stays_open_under_ping` | Connection survives 2 seconds (ping task fires every 20s) |

### 6. Unit — `TestVADStreamingAPI`

Verifies the livekit-agents VAD API contract (push_frame, async iteration, VADEvent fields).

| Test | What it verifies |
|---|---|
| `test_vad_stream_is_async_iterable` | `stream` has `push_frame`, `__aiter__`, `__anext__` |
| `test_vad_event_type_end_of_speech_exists` | `VADEventType.END_OF_SPEECH` exists |
| `test_vad_event_has_frames_field` | `VADEvent.frames` is a list |
| `test_vad_push_frame_processes_audio` | Pushing a 100ms silent frame doesn't raise |

### 7. LiveKit server — `TestLiveKitRoom`

**Requires:** LiveKit server at `127.0.0.1:7880`  
**Skipped automatically** when server is unreachable.

| Test | What it verifies |
|---|---|
| `test_room_connects_and_disconnects` | `room.connect()` succeeds; state is `CONN_CONNECTED` |
| `test_audio_source_can_publish_track` | `LocalAudioTrack` publishes; 3 frames of silence captured |
| `test_interview_audio_publisher_end_to_end` | `InterviewAudioPublisher.start()` + `capture_pcm16(wav)` |
| `test_room_reconnects_after_disconnect` | Fresh token reconnects twice in sequence |

### 8. VAD pipeline — `TestVADPipeline`

Tests what is verifiable with synthetic audio.

> **Note on synthetic audio:** Silero VAD is a neural detector trained on real human speech.
> Pure sine waves and tones correctly produce near-zero speech probability —
> `END_OF_SPEECH` only fires on genuine voiced speech. Tests here verify the
> pipeline mechanics rather than speech detection accuracy.

| Test | What it verifies |
|---|---|
| `test_vad_processes_frames_without_crashing` | push_frame + aclose() doesn't raise |
| `test_vad_emits_inference_done_events` | ≥1 `INFERENCE_DONE` event emitted |
| `test_vad_inference_done_has_probability` | `probability` in [0, 1] for every event |
| `test_vad_correctly_classifies_silence_as_non_speech` | avg speech probability < 0.5 for silence |
| `test_vad_end_of_speech_event_has_frames_if_fired` | If `END_OF_SPEECH` fires, `frames` list is non-empty |

## Known issues found and fixed during test development

### 1. Urgency threshold is exclusive at 60%

`_compute_urgency` uses `ratio > 0.60` (strictly greater than). Exactly 6 minutes elapsed out of 10 returns `"normal"`, not `"caution"`. This is correct behaviour — the test was wrong.

### 2. LiveKit token endpoints mounted at `/api` prefix

`livekit_endpoint.py` router is included with `prefix="/api"` in `server.py`. Token endpoints are `/api/livekit/room` and `/api/livekit/agent-token`, not `/livekit/room`.

### 3. `asyncio.wait_for(ws.receive(), timeout)` corrupts Starlette 1.0 WebSocket state

Python 3.12+ reimplemented `asyncio.wait_for` using `asyncio.timeout()`, which injects `CancelledError` into the wrapped coroutine on timeout. Starlette's `ws.receive()` doesn't handle `CancelledError`, leaving the WebSocket state machine in `DISCONNECTED` state after the first timeout fires. Subsequent `receive()` or `send_text()` calls raise `RuntimeError`.

**Fix** (`src/api/websocket.py`): Replaced `asyncio.wait_for(ws.receive(), timeout=30.0)` in both `researcher_ws` and `respondent_ws` with a plain `await ws.receive()` loop. Application-level keepalive pings are sent via a separate `asyncio.create_task(_ping())` every 20 seconds.

### 4. `cancelledRef` bug in `useResearcherWS.ts` (React StrictMode)

React StrictMode (dev) double-invokes effects: mount → cleanup → remount. The cleanup sets `cancelledRef.current = true`. The second `connect()` call never reset it, so any close of the second connection silently dropped reconnects.

**Fix** (`frontend/src/hooks/useResearcherWS.ts`): Added `cancelledRef.current = false` at the start of `connect()`.

## Deprecation notice

`livekit-plugins-silero` is deprecated in livekit-agents 1.6.4. The bundled VAD is now preferred:

```python
# Current (deprecated but functional)
from livekit.plugins import silero
vad = silero.VAD.load(sample_rate=16000)

# Future replacement
from livekit.agents import inference
vad = inference.VAD(model="silero")
```

Migration can wait until `livekit-plugins-silero` is removed in v2.0.
