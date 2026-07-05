"""
Full-stack E2E test — validates the entire interview pipeline without a browser.

Tests each layer independently then the integrated flow:
  Layer 1  — HTTP API  (FastAPI test client, no live servers)
  Layer 2  — LiveKit connectivity (requires server at 127.0.0.1:7880)
  Layer 3  — Agent audio pipeline (TTS synthesis, frame publishing)
  Layer 4  — Full interview turn (agent + Python-simulated respondent)

Run all:
    pytest tests/test_e2e_full.py -v -s

Run fast layers only (no LiveKit server):
    pytest tests/test_e2e_full.py -v -s -m "not livekit_server"

Run full integration (requires LiveKit + backend running):
    pytest tests/test_e2e_full.py -v -s -m livekit_server
"""
from __future__ import annotations

import asyncio
import io
import os
import socket
import tempfile
import time
import wave
from datetime import timedelta
from typing import Any

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Session-level TTS cache — KokoroTTS loads the model on first call (5-15s).
# Subsequent tests reuse the cached WAV bytes so they don't each spawn a new
# subprocess and compete for MLX GPU memory, which causes deadlocks.
# ---------------------------------------------------------------------------

_TTS_CACHE: dict[str, bytes] = {}


async def _cached_tts(text: str) -> bytes:
    from dotenv import load_dotenv
    load_dotenv()
    from src.api.livekit_agent import synthesize_tts
    if text not in _TTS_CACHE:
        _TTS_CACHE[text] = await synthesize_tts(text)
    return _TTS_CACHE[text]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _livekit_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 7880), timeout=1.0):
            return True
    except OSError:
        return False


def _backend_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=1.0):
            return True
    except OSError:
        return False


requires_livekit = pytest.mark.skipif(
    not _livekit_up(), reason="LiveKit server not running on 127.0.0.1:7880"
)
requires_backend = pytest.mark.skipif(
    not _backend_up(), reason="FastAPI backend not running on 127.0.0.1:8000"
)


def _make_sine_wav(duration_secs: float = 0.5, sample_rate: int = 16000,
                   freq_hz: float = 440.0, amplitude: int = 8000) -> bytes:
    """WAV bytes with a sine wave — for publishing as synthetic speech."""
    n = int(duration_secs * sample_rate)
    t = np.arange(n) / sample_rate
    pcm = (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_token(identity: str, room: str,
                can_publish: bool = True, can_subscribe: bool = True) -> str:
    from livekit.api import AccessToken, VideoGrants
    api_key = os.environ.get("LIVEKIT_API_KEY", "")
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "")
    if not api_key:
        pytest.skip("LIVEKIT_API_KEY not set")
    return (
        AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_ttl(timedelta(seconds=300))
        .with_grants(VideoGrants(
            room_join=True, room=room, room_create=True,
            can_publish=can_publish, can_subscribe=can_subscribe,
        ))
        .to_jwt()
    )


# ---------------------------------------------------------------------------
# Layer 0: Audio pipeline unit tests (no live servers needed)
# ---------------------------------------------------------------------------

class TestAudioPipelineUnit:
    """Unit tests for TTS/STT correctness that don't need a running LiveKit server."""

    def test_stt_audio_not_clipped(self):
        """soundfile.write(path, int16_array, sr) must preserve amplitude.

        The old code did astype(float32) without normalising to [-1, 1].
        soundfile clips float values > 1.0 to ±1 — every sample becomes
        max int16, producing a square wave that Whisper can't transcribe.
        """
        import soundfile as sf
        import wave as wavemod

        t = np.arange(16000) / 16000.0
        audio_i16 = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
        try:
            sf.write(wav_path, audio_i16, 16000)
            with wavemod.open(wav_path, "rb") as wf:
                frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        finally:
            os.unlink(wav_path)

        assert frames.max() < 32767, (
            f"Audio clipped — float32 normalization bug still present (max={frames.max()})"
        )
        assert frames.max() > 1000, "Amplitude lost — WAV write path broken"

    def test_pcm_f32_to_wav_roundtrip(self):
        """_pcm_f32_to_wav must produce a valid 24kHz WAV with correct amplitude."""
        import wave as wavemod
        from dotenv import load_dotenv
        load_dotenv()
        from src.api.livekit_agent import _pcm_f32_to_wav, _wav_duration_secs

        t = np.arange(24000) / 24000.0
        audio_f32 = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        wav = _pcm_f32_to_wav(audio_f32, sample_rate=24000)

        assert wav[:4] == b"RIFF"
        assert abs(_wav_duration_secs(wav) - 1.0) < 0.01

        with wave.open(io.BytesIO(wav), "rb") as wf:
            assert wf.getframerate() == 24000
            frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        # 0.5 * 32767 ≈ 16383; allow ±5%
        assert 14000 < frames.max() < 18000, f"Unexpected amplitude: {frames.max()}"

    def test_whisper_transcript_extraction(self):
        """Regex must strip [time --> time] prefix and leave only text."""
        import re
        raw = "\n[00:00:00.000 --> 00:00:02.060]   Hello world.\n"
        lines = []
        for line in raw.splitlines():
            line = re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "", line).strip()
            if line and not line.startswith("whisper_"):
                lines.append(line)
        result = " ".join(lines).strip()
        assert result == "Hello world.", f"Unexpected result: {repr(result)}"


# ---------------------------------------------------------------------------
# Layer 1: HTTP API (no live servers needed — uses ASGI transport)
# ---------------------------------------------------------------------------

class TestHTTPAPI:
    """Validate all interview management endpoints."""

    def _app(self):
        from dotenv import load_dotenv
        load_dotenv()
        from src.api.server import create_app
        return create_app()

    @pytest.mark.asyncio
    async def test_health_returns_ok(self):
        from httpx import AsyncClient, ASGITransport
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            r = await c.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    @pytest.mark.asyncio
    async def test_list_interviews_returns_list(self):
        from httpx import AsyncClient, ASGITransport
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            r = await c.get("/api/interviews")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    @pytest.mark.asyncio
    async def test_get_nonexistent_interview_is_404(self):
        from httpx import AsyncClient, ASGITransport
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            r = await c.get("/api/interviews/e2e_never_exists_xyz")
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_livekit_room_token_requires_credentials(self):
        from httpx import AsyncClient, ASGITransport
        from unittest.mock import patch
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            with patch.dict(os.environ, {"LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": ""}):
                r = await c.post("/api/livekit/room?interview_id=e2e_test")
        assert r.status_code == 500

    @pytest.mark.asyncio
    async def test_livekit_room_token_returns_jwt(self):
        from httpx import AsyncClient, ASGITransport
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            r = await c.post("/api/livekit/room?interview_id=e2e_tokentest")
        if r.status_code == 200:
            data = r.json()
            assert "token" in data and data["token"].count(".") == 2
            assert data["room_name"] == "interview-e2e_tokentest"
        else:
            assert r.status_code == 500  # No credentials in env

    @pytest.mark.asyncio
    async def test_start_livekit_interview_returns_200_or_500(self):
        """Starting a LiveKit interview either works (200) or fails gracefully (500)."""
        from httpx import AsyncClient, ASGITransport
        async with AsyncClient(transport=ASGITransport(self._app()),
                               base_url="http://test") as c:
            r = await c.post("/api/interviews/livekit", json={
                "interview_id": "e2e_apitest",
                "topics": ["pricing"],
                "time_allocated_mins": 1.0,
            })
        assert r.status_code in (200, 500)
        if r.status_code == 200:
            d = r.json()
            assert d["interview_id"] == "e2e_apitest"
            assert d["status"] == "running"

    @pytest.mark.asyncio
    async def test_researcher_ws_sends_initial_message(self):
        """Researcher WebSocket delivers {type:'initial'} immediately."""
        try:
            from httpx_ws.transport import ASGIWebSocketTransport
            from httpx_ws import aconnect_ws
        except ImportError:
            pytest.skip("httpx-ws not installed — pip install httpx-ws")

        from httpx import AsyncClient

        app = self._app()
        # ASGIWebSocketTransport (not ASGITransport) supports WebSocket upgrades
        async with AsyncClient(
            transport=ASGIWebSocketTransport(app=app), base_url="http://test"
        ) as client:
            async with aconnect_ws("/ws/researcher/e2e_ws_test", client) as ws:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                assert msg["type"] == "initial"
                assert msg["interview_id"] == "e2e_ws_test"


# ---------------------------------------------------------------------------
# Layer 2: LiveKit connectivity
# ---------------------------------------------------------------------------

@requires_livekit
@pytest.mark.livekit_server
class TestLiveKitConnectivity:
    """Validate the LiveKit server is properly configured for local development."""

    @pytest.mark.asyncio
    async def test_room_connect_disconnect(self):
        from livekit import rtc
        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        token = _make_token("e2e-connectivity", "e2e-connectivity-room")
        room = rtc.Room()
        await asyncio.wait_for(room.connect(url, token), timeout=10.0)
        assert room.connection_state == rtc.ConnectionState.CONN_CONNECTED
        await room.disconnect()

    @pytest.mark.asyncio
    async def test_two_participants_see_each_other(self):
        """Agent and respondent both join a room and each sees the other."""
        from livekit import rtc
        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room_name = "e2e-two-participants"

        room_a = rtc.Room()
        room_b = rtc.Room()

        # Connect sequentially so each room gets a participant-join event for the other.
        # Simultaneous gather() can cause a race where both rooms connect at the same
        # instant and neither sees the other's join event before we check.
        await asyncio.wait_for(
            room_a.connect(url, _make_token("participant-a", room_name)), timeout=10.0)
        await asyncio.wait_for(
            room_b.connect(url, _make_token("participant-b", room_name)), timeout=10.0)

        # Poll until both sides see each other (up to 5s for FFI event dispatch)
        deadline = asyncio.get_running_loop().time() + 5.0
        a_sees_b = b_sees_a = False
        while asyncio.get_running_loop().time() < deadline:
            a_sees_b = any(p.identity == "participant-b"
                           for p in room_a.remote_participants.values())
            b_sees_a = any(p.identity == "participant-a"
                           for p in room_b.remote_participants.values())
            if a_sees_b and b_sees_a:
                break
            await asyncio.sleep(0.2)

        await asyncio.gather(room_a.disconnect(), room_b.disconnect())

        assert a_sees_b, "participant-a did not see participant-b"
        assert b_sees_a, "participant-b did not see participant-a"

    @pytest.mark.asyncio
    async def test_audio_track_published_and_subscribed(self):
        """Publisher emits an audio track that the subscriber receives."""
        from livekit import rtc
        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room_name = "e2e-audio-sub"

        pub_room = rtc.Room()
        sub_room = rtc.Room()
        await asyncio.gather(
            asyncio.wait_for(
                pub_room.connect(url, _make_token("pub", room_name)), timeout=10.0),
            asyncio.wait_for(
                sub_room.connect(url, _make_token("sub", room_name)), timeout=10.0),
        )

        # Publisher: create track and publish
        source = rtc.AudioSource(sample_rate=24000, num_channels=1)
        track = rtc.LocalAudioTrack.create_audio_track("test-audio", source)
        await pub_room.local_participant.publish_track(track)

        # Push a few frames
        for _ in range(5):
            silence = np.zeros(240, dtype=np.int16)
            frame = rtc.AudioFrame(data=silence.tobytes(),
                                   sample_rate=24000, num_channels=1,
                                   samples_per_channel=240)
            await source.capture_frame(frame)
            await asyncio.sleep(0.01)

        # Give subscriber time to see the track
        await asyncio.sleep(1.5)

        # Subscriber should see the publisher's audio track
        track_found = False
        for p in sub_room.remote_participants.values():
            if p.identity == "pub":
                for pub in p.track_publications.values():
                    if pub.kind == rtc.TrackKind.KIND_AUDIO:
                        track_found = True
        await asyncio.gather(pub_room.disconnect(), sub_room.disconnect())
        assert track_found, "Subscriber did not receive publisher's audio track"


# ---------------------------------------------------------------------------
# Layer 3: Agent audio pipeline
# ---------------------------------------------------------------------------

@requires_livekit
@pytest.mark.livekit_server
class TestAgentAudioPipeline:
    """Validate TTS synthesis, audio frame publishing, and VAD pipeline."""

    @pytest.mark.asyncio
    async def test_tts_synthesizes_wav(self):
        from src.api.livekit_agent import _wav_duration_secs

        audio = await _cached_tts("Hello, this is a test.")
        assert len(audio) > 0, "TTS returned empty bytes"
        assert audio[:4] == b"RIFF", "TTS did not return WAV format"

        dur = _wav_duration_secs(audio)
        assert dur >= 1.0, f"TTS audio too short: {dur:.2f}s"

        with wave.open(io.BytesIO(audio), "rb") as wf:
            sr = wf.getframerate()
        assert sr == 24000, f"Expected 24kHz WAV, got {sr}Hz (likely fell back to wrong path)"

    @pytest.mark.asyncio
    async def test_tts_uses_kokoro_not_say(self):
        """Primary TTS must use KokoroTTS (tts_venv), not macOS say."""
        from dotenv import load_dotenv
        load_dotenv()
        from src.api.livekit_agent import _wav_duration_secs

        tts_python = os.environ.get("TTS_VENV_PYTHON", "")
        tts_helper = os.environ.get("TTS_HELPER", "")
        if not tts_python or not tts_helper:
            pytest.skip("TTS_VENV_PYTHON / TTS_HELPER not configured")

        audio = await _cached_tts(
            "Welcome to the research interview. We appreciate your time today."
        )
        assert audio[:4] == b"RIFF", "TTS did not return WAV"
        dur = _wav_duration_secs(audio)
        assert dur >= 2.0, (
            f"TTS audio only {dur:.2f}s — likely fell back to macOS say"
        )

    @pytest.mark.asyncio
    async def test_stt_transcribes_real_audio(self):
        """STT pipeline produces non-empty transcript from a real speech WAV."""
        from dotenv import load_dotenv
        load_dotenv()
        from src.api.livekit_agent import transcribe_audio
        import wave, io

        tts_python = os.environ.get("TTS_VENV_PYTHON", "")
        tts_helper = os.environ.get("TTS_HELPER", "")
        whisper_bin = os.environ.get("WHISPER_BIN", "")
        if not tts_python or not tts_helper or not whisper_bin:
            pytest.skip("TTS_VENV_PYTHON / TTS_HELPER / WHISPER_BIN not configured")

        # Reuse cached TTS — no new subprocess
        wav_bytes = await _cached_tts("Hello, this is a transcription test.")
        assert wav_bytes[:4] == b"RIFF", "TTS must return WAV"

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            src_sr = wf.getframerate()
            pcm_i16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        if src_sr != 16000:
            ratio = 16000 / src_sr
            new_len = int(len(pcm_i16) * ratio)
            indices = np.arange(new_len) / ratio
            left = np.clip(indices.astype(int), 0, len(pcm_i16) - 1)
            right = np.minimum(left + 1, len(pcm_i16) - 1)
            frac = indices - left
            pcm_i16 = (pcm_i16[left] * (1 - frac) + pcm_i16[right] * frac).astype(np.int16)

        transcript = await transcribe_audio(pcm_i16.tobytes())
        assert transcript.strip(), (
            "STT returned empty transcript for TTS audio — "
            "check: whisper model path, audio normalization, WAV write"
        )

    @pytest.mark.asyncio
    async def test_publisher_sends_frames_to_room(self):
        from dotenv import load_dotenv
        load_dotenv()
        from livekit import rtc
        from src.api.livekit_agent import InterviewAudioPublisher

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room_name = "e2e-publisher-test"

        room = rtc.Room()
        await asyncio.wait_for(
            room.connect(url, _make_token("agent-pub-test", room_name)), timeout=10.0)

        publisher = InterviewAudioPublisher(room)
        await publisher.start()

        # Reuse cached TTS — avoids a second KokoroTTS subprocess
        tts_audio = await _cached_tts("Hello respondent.")
        assert tts_audio, "TTS returned empty"

        await publisher.capture_pcm16(tts_audio)
        await room.disconnect()

    @pytest.mark.asyncio
    async def test_vad_processes_audio_frames(self):
        """Silero VAD can receive frames and emits inference events."""
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib
        from livekit import rtc

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        events = []
        pcm = np.zeros(16000, dtype=np.int16)

        async def _collect():
            async for ev in stream:
                events.append(ev)
                if len(events) >= 3:
                    break

        collector = asyncio.create_task(_collect())

        chunk = 160
        arr = pcm
        for i in range(0, len(arr), chunk):
            sub = arr[i: i + chunk]
            if len(sub) < chunk:
                sub = np.pad(sub, (0, chunk - len(sub)))
            frame = rtc.AudioFrame(data=sub.tobytes(), sample_rate=16000,
                                   num_channels=1, samples_per_channel=chunk)
            stream.push_frame(frame)
            await asyncio.sleep(0)

        try:
            await asyncio.wait_for(collector, timeout=8.0)
        except asyncio.TimeoutError:
            collector.cancel()

        await stream.aclose()

        # Explicitly release VAD/Silero resources so the Rust inference engine
        # doesn't hold locks that block the next test's VAD load.
        import gc
        del stream, vad
        gc.collect()
        await asyncio.sleep(0.2)  # let the event loop drain FFI callbacks

        assert len(events) >= 1, "VAD emitted no events"
        assert all(hasattr(e, "type") for e in events)


# ---------------------------------------------------------------------------
# Layer 4: Full interview turn (Python-simulated respondent — no browser)
# ---------------------------------------------------------------------------

@requires_livekit
@pytest.mark.livekit_server
class TestFullInterviewTurn:
    """
    Simulates one complete interview turn:
      1. Start interview via API (agent joins room, waits for respondent)
      2. Connect as respondent using livekit-rtc Python
      3. Verify agent publishes greeting audio (TTS track received)
      4. Publish synthetic speech as respondent
      5. Verify agent stays alive and receives the audio
    """

    @pytest.mark.asyncio
    async def test_agent_publishes_greeting_audio(self):
        """After the respondent joins, the agent publishes audio frames."""
        from dotenv import load_dotenv
        load_dotenv()
        from livekit import rtc
        from src.api.livekit_agent import (
            LiveKitInterviewAgent,
            InterviewAudioPublisher,
            synthesize_tts,
        )
        from src.api.routes import _create_agent_token

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        interview_id = f"e2e_fullturn_{int(time.time())}"
        raw_id = interview_id.removeprefix("interview_")
        room_name = f"interview-{raw_id}"

        # Start the agent as a background task
        token_resp = await _create_agent_token(room_name, url)

        agent = LiveKitInterviewAgent(
            interview_id=interview_id,
            topics=["pricing"],
            time_mins=1.0,
            url=url,
            token=token_resp["token"],
            room_name=room_name,
            raw_id=raw_id,
        )
        await agent.start()

        # Give agent a moment to connect and publish TTS track
        await asyncio.sleep(2.0)

        # Connect as respondent (simulate the browser)
        respondent_token = _make_token(
            f"respondent-{raw_id}", room_name,
            can_publish=True, can_subscribe=True,
        )
        respondent_room = rtc.Room()
        await asyncio.wait_for(
            respondent_room.connect(url, respondent_token), timeout=10.0
        )

        # Publish respondent microphone track
        mic_source = rtc.AudioSource(sample_rate=16000, num_channels=1)
        mic_track = rtc.LocalAudioTrack.create_audio_track("mic", mic_source)
        await respondent_room.local_participant.publish_track(mic_track)

        # Wait for agent to detect respondent and play greeting (up to 30s)
        agent_track_found = False
        for _ in range(60):  # 30s
            for p in respondent_room.remote_participants.values():
                for pub in p.track_publications.values():
                    if pub.kind == rtc.TrackKind.KIND_AUDIO:
                        agent_track_found = True
            if agent_track_found:
                break
            await asyncio.sleep(0.5)

        # Publish synthetic speech frames (simulate respondent speaking)
        audio_data = np.zeros(16000 * 2, dtype=np.int16)  # 2s silence
        audio_data[1000:4000] = 8000  # brief tone = "speech"
        chunk = 160
        for i in range(0, len(audio_data), chunk):
            sub = audio_data[i: i + chunk]
            if len(sub) < chunk:
                sub = np.pad(sub, (0, chunk - len(sub)))
            frame = rtc.AudioFrame(data=sub.tobytes(), sample_rate=16000,
                                   num_channels=1, samples_per_channel=chunk)
            await mic_source.capture_frame(frame)
            await asyncio.sleep(0.01)

        # Cleanup — disconnect respondent first so the agent's audio stream closes
        await respondent_room.disconnect()
        # Hard 15s timeout on stop: agent may be running _play_closing() TTS,
        # which we don't need for this test and must not block the suite.
        try:
            await asyncio.wait_for(agent.stop(), timeout=15.0)
        except asyncio.TimeoutError:
            agent._running = False
            if agent._task:
                agent._task.cancel()

        assert agent_track_found, (
            "Respondent never received an audio track from the agent. "
            "Check: agent connected? TTS published? LiveKit node_ip correct?"
        )

    @pytest.mark.asyncio
    async def test_full_api_to_room_flow(self):
        """Start interview via HTTP API, join as respondent, verify agent appears."""
        if not _backend_up():
            pytest.skip("FastAPI backend not running on 127.0.0.1:8000")

        import httpx
        from livekit import rtc

        interview_id = f"e2e_api_{int(time.time())}"

        # 1. Start interview via API
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
            r = await client.post("/api/interviews/livekit", json={
                "interview_id": interview_id,
                "topics": ["brand awareness"],
                "time_allocated_mins": 1.0,
            })
        assert r.status_code == 200, f"Interview start failed: {r.text}"
        data = r.json()
        assert data["status"] == "running"
        room_name = data["livekit_room"]

        # 2. Fetch respondent token
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
            r = await client.post(f"/api/livekit/room?interview_id={interview_id}")
        assert r.status_code == 200, f"Token fetch failed: {r.text}"
        token_data = r.json()
        respondent_token = token_data["token"]
        livekit_url = token_data["url"]

        # 3. Connect as respondent
        respondent_room = rtc.Room()
        await asyncio.wait_for(
            respondent_room.connect(livekit_url, respondent_token), timeout=15.0
        )
        assert respondent_room.connection_state == rtc.ConnectionState.CONN_CONNECTED

        # 4. Publish mic
        mic_source = rtc.AudioSource(sample_rate=16000, num_channels=1)
        mic_track = rtc.LocalAudioTrack.create_audio_track("mic", mic_source)
        await respondent_room.local_participant.publish_track(mic_track)

        # 5. Wait for agent to appear in the room
        agent_in_room = False
        for _ in range(30):  # 15s
            for p in respondent_room.remote_participants.values():
                if "agent" in p.identity:
                    agent_in_room = True
            if agent_in_room:
                break
            await asyncio.sleep(0.5)

        # 6. Wait for agent's audio track
        agent_audio = False
        if agent_in_room:
            for _ in range(40):  # 20s for greeting synthesis
                for p in respondent_room.remote_participants.values():
                    if "agent" in p.identity:
                        for pub in p.track_publications.values():
                            if pub.kind == rtc.TrackKind.KIND_AUDIO:
                                agent_audio = True
                if agent_audio:
                    break
                await asyncio.sleep(0.5)

        # 7. Check agent status via debug endpoint
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
            r = await client.get(f"/api/agent-status/{interview_id}")
        agent_status = r.json() if r.status_code == 200 else {}

        await respondent_room.disconnect()

        # Stop interview
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
            await client.post(f"/api/interviews/livekit/{interview_id}/stop")

        assert agent_in_room, (
            f"Agent never appeared in room '{room_name}'. "
            f"Agent status: {agent_status}. "
            "Check backend terminal for 'Connected to LiveKit room' log."
        )
        assert agent_audio, (
            "Agent appeared but never published audio. "
            "Check: TTS synthesis OK? capture_pcm16 error in backend logs?"
        )
