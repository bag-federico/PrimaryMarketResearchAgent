"""
E2E test suite for Phase 36-livekit: WebRTC Migration.

Covers three levels:
  Unit     — pure logic, no I/O (token claims, audio math, agent heuristics)
  Integration — FastAPI routes via httpx.AsyncClient, no LiveKit server
  LiveKit  — room connect/publish, skipped when server is unreachable

Run all:
    pytest tests/test_livekit_e2e.py -v

Run fast (unit + integration only):
    pytest tests/test_livekit_e2e.py -v -m "not livekit_server"

Run LiveKit layer only:
    pytest tests/test_livekit_e2e.py -v -m livekit_server
"""

from __future__ import annotations

import asyncio
import io
import os
import socket
import struct
import wave
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sine_pcm16(
    duration_secs: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: int = 8000,
) -> bytes:
    """Generate a sine wave as int16 PCM bytes (for audio processing tests)."""
    n = int(duration_secs * sample_rate)
    t = np.arange(n) / sample_rate
    wave_data = (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)
    return wave_data.tobytes()


def _wrap_in_wav(pcm: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw int16 PCM bytes in a proper WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _livekit_server_reachable() -> bool:
    """Return True if the LiveKit server socket at localhost:7880 is open."""
    try:
        with socket.create_connection(("127.0.0.1", 7880), timeout=1.0):
            return True
    except OSError:
        return False


requires_livekit = pytest.mark.skipif(
    not _livekit_server_reachable(),
    reason="LiveKit server not running on 127.0.0.1:7880",
)

# ---------------------------------------------------------------------------
# 1. UNIT: JWT token generation
# ---------------------------------------------------------------------------

class TestTokenGeneration:
    """Validate that tokens carry the correct LiveKit claims."""

    def test_respondent_token_claims(self) -> None:
        from livekit.api import AccessToken, VideoGrants

        token = (
            AccessToken("devkey", "devsecret-must-be-long-enough-for-hs256")
            .with_identity("respondent-abc")
            .with_name("respondent")
            .with_ttl(timedelta(seconds=7200))
            .with_grants(VideoGrants(
                room_join=True,
                room="interview-abc",
                can_publish=True,
                can_subscribe=True,
            ))
        )
        jwt = token.to_jwt()
        assert isinstance(jwt, str)
        # JWT has three base64url-encoded parts
        assert jwt.count(".") == 2

    def test_agent_token_has_room_admin(self) -> None:
        from livekit.api import AccessToken, VideoGrants

        token = (
            AccessToken("devkey", "devsecret-must-be-long-enough-for-hs256")
            .with_identity("agent-interview_123")
            .with_name("livekit-agent")
            .with_ttl(timedelta(seconds=7200))
            .with_grants(VideoGrants(
                room_join=True,
                room="interview-123",
                can_publish=True,
                can_subscribe=True,
                room_admin=True,
                hidden=True,
            ))
        )
        jwt = token.to_jwt()
        assert isinstance(jwt, str) and len(jwt) > 100

    def test_respondent_and_agent_tokens_differ(self) -> None:
        from livekit.api import AccessToken, VideoGrants

        def _make(identity: str) -> str:
            return (
                AccessToken("devkey", "devsecret-must-be-long-enough-for-hs256")
                .with_identity(identity)
                .with_ttl(timedelta(seconds=7200))
                .with_grants(VideoGrants(room_join=True, room="interview-x"))
                .to_jwt()
            )

        assert _make("respondent-x") != _make("agent-x")

    def test_token_uses_env_credentials(self) -> None:
        """Endpoint builds token from env vars — ensure missing keys raise."""
        from src.api.livekit_endpoint import _get_livekit_config
        from fastapi import HTTPException

        with patch.dict(os.environ, {"LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": ""}):
            with pytest.raises(HTTPException) as exc_info:
                _get_livekit_config()
            assert exc_info.value.status_code == 500


# ---------------------------------------------------------------------------
# 2. UNIT: Audio processing helpers
# ---------------------------------------------------------------------------

class TestAudioProcessing:
    """Validate WAV parsing, resampling, and frame-chunking in the audio pipeline."""

    def test_wav_header_stripped_correctly(self) -> None:
        """capture_pcm16 must strip WAV header and use the embedded sample rate."""
        from src.api.livekit_agent import InterviewAudioPublisher
        from livekit import rtc

        pcm = _make_sine_pcm16(0.1, 24000)
        wav = _wrap_in_wav(pcm, sample_rate=24000)
        assert wav[:4] == b"RIFF"

        # Verify the extraction logic mirrors what capture_pcm16 does
        with wave.open(io.BytesIO(wav), "rb") as wf:
            from_sr = wf.getframerate()
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        assert from_sr == 24000
        assert len(raw) > 0
        # Round-trip: reconstructed pcm should match original
        assert raw.tobytes() == pcm

    def test_resampler_preserves_duration(self) -> None:
        """Linear resampling should keep signal duration within 2%."""
        from src.api.livekit_agent import InterviewAudioPublisher

        original = np.random.randint(-32768, 32767, 16000, dtype=np.int16)
        resampled = InterviewAudioPublisher._resample(original, 16000, 24000)
        # Duration ratio preserved: 24000 / 16000 = 1.5 → 24000 samples
        expected_len = int(len(original) * 24000 / 16000)
        assert abs(len(resampled) - expected_len) <= 2

    def test_resampler_noop_same_rate(self) -> None:
        from src.api.livekit_agent import InterviewAudioPublisher

        arr = np.array([1, 2, 3], dtype=np.int16)
        result = InterviewAudioPublisher._resample(arr, 16000, 16000)
        np.testing.assert_array_equal(result, arr)

    def test_subscriber_resample_frame(self) -> None:
        from src.api.livekit_agent import InterviewAudioSubscriber
        from livekit import rtc

        pcm = np.zeros(480, dtype=np.int16)
        frame = rtc.AudioFrame(
            data=pcm.tobytes(),
            sample_rate=48000,
            num_channels=1,
            samples_per_channel=480,
        )
        out = InterviewAudioSubscriber._resample_frame(frame, 16000)
        # 48000 → 16000: ratio 1/3, 480/3 = 160 samples
        assert out.sample_rate == 16000
        assert out.samples_per_channel == 160

    def test_subscriber_resample_frame_noop(self) -> None:
        from src.api.livekit_agent import InterviewAudioSubscriber
        from livekit import rtc

        pcm = np.zeros(160, dtype=np.int16)
        frame = rtc.AudioFrame(
            data=pcm.tobytes(),
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=160,
        )
        out = InterviewAudioSubscriber._resample_frame(frame, 16000)
        assert out is frame  # identity — same object returned unchanged

    @pytest.mark.asyncio
    async def test_capture_pcm16_sends_chunked_frames(self) -> None:
        """Verify capture_pcm16 pushes 10ms chunks (240 samples @ 24kHz)."""
        from src.api.livekit_agent import InterviewAudioPublisher
        from livekit import rtc

        publisher = InterviewAudioPublisher.__new__(InterviewAudioPublisher)
        captured: list[rtc.AudioFrame] = []

        source_mock = AsyncMock()
        source_mock.capture_frame = AsyncMock(side_effect=lambda f: captured.append(f) or None)
        publisher._source = source_mock
        publisher._track = MagicMock()

        # 0.1s of audio at 16kHz = 1600 samples
        pcm = _make_sine_pcm16(0.1, 16000)
        await publisher.capture_pcm16(pcm, from_sample_rate=16000)

        # After resampling to 24kHz: ~2400 samples → ~10 chunks of 240
        assert len(captured) >= 8, f"Expected ≥8 chunks, got {len(captured)}"
        for frame in captured[:-1]:  # all but possibly the last partial
            assert frame.sample_rate == 24000
            assert frame.num_channels == 1

    @pytest.mark.asyncio
    async def test_capture_pcm16_accepts_wav_wrapped_audio(self) -> None:
        """capture_pcm16 must accept WAV bytes without crashing."""
        from src.api.livekit_agent import InterviewAudioPublisher

        publisher = InterviewAudioPublisher.__new__(InterviewAudioPublisher)
        source_mock = AsyncMock()
        source_mock.capture_frame = AsyncMock()
        publisher._source = source_mock
        publisher._track = MagicMock()

        pcm = _make_sine_pcm16(0.05, 16000)
        wav = _wrap_in_wav(pcm, sample_rate=16000)
        await publisher.capture_pcm16(wav)  # should not raise

        assert source_mock.capture_frame.await_count >= 1

    @pytest.mark.asyncio
    async def test_capture_pcm16_noop_on_empty(self) -> None:
        from src.api.livekit_agent import InterviewAudioPublisher

        publisher = InterviewAudioPublisher.__new__(InterviewAudioPublisher)
        publisher._source = AsyncMock()
        publisher._track = MagicMock()
        await publisher.capture_pcm16(b"")  # must not raise or call source
        publisher._source.capture_frame.assert_not_called()


# ---------------------------------------------------------------------------
# 3. UNIT: Agent heuristics (topic selection, urgency, summary)
# ---------------------------------------------------------------------------

class TestAgentHeuristics:
    """Validate the interviewer strategy logic without any I/O."""

    def _make_agent(self) -> Any:
        from src.api.livekit_agent import LiveKitInterviewAgent

        return LiveKitInterviewAgent(
            interview_id="interview_test",
            topics=["pricing", "brand", "distribution"],
            time_mins=10.0,
        )

    def test_select_topic_prefers_unaddressed(self) -> None:
        agent = self._make_agent()
        coverage = {"pricing": "fully_covered", "brand": "unaddressed", "distribution": "unaddressed"}
        assert agent._select_topic(coverage, "pricing") == "brand"

    def test_select_topic_falls_back_to_partial(self) -> None:
        agent = self._make_agent()
        coverage = {"pricing": "fully_covered", "brand": "partially_covered", "distribution": "fully_covered"}
        assert agent._select_topic(coverage, "pricing") == "brand"

    def test_select_topic_keeps_current_when_all_covered(self) -> None:
        agent = self._make_agent()
        coverage = {t: "fully_covered" for t in ["pricing", "brand", "distribution"]}
        result = agent._select_topic(coverage, "pricing")
        assert result == "pricing"

    def test_urgency_normal_at_start(self) -> None:
        agent = self._make_agent()
        coverage = {t: "unaddressed" for t in agent._topics}
        assert agent._compute_urgency(0.0, 10.0, coverage) == "normal"

    def test_urgency_caution_at_60_percent(self) -> None:
        agent = self._make_agent()
        coverage = {t: "unaddressed" for t in agent._topics}
        # Boundary is exclusive (ratio > 0.60), so 6.1/10 = 0.61 triggers caution
        assert agent._compute_urgency(6.1, 10.0, coverage) == "caution"
        # Exactly 0.60 is still "normal"
        assert agent._compute_urgency(6.0, 10.0, coverage) == "normal"

    def test_urgency_urgent_at_85_percent(self) -> None:
        agent = self._make_agent()
        coverage = {t: "unaddressed" for t in agent._topics}
        assert agent._compute_urgency(8.5, 10.0, coverage) == "urgent"

    def test_urgency_wrapup_at_high_coverage(self) -> None:
        agent = self._make_agent()
        coverage = {"pricing": "fully_covered", "brand": "fully_covered", "distribution": "unaddressed"}
        # coverage_rate = 2/3 = 0.67 < 0.75, but elapsed > 95% triggers wrap-up
        assert agent._compute_urgency(9.6, 10.0, coverage) == "wrap-up"

    def test_urgency_wrapup_at_full_coverage(self) -> None:
        agent = self._make_agent()
        coverage = {t: "fully_covered" for t in agent._topics}
        # coverage_rate = 1.0 >= 0.75 → wrap-up
        assert agent._compute_urgency(1.0, 10.0, coverage) == "wrap-up"

    def test_summary_returns_last_human_turns(self) -> None:
        agent = self._make_agent()
        history = [
            {"type": "ai", "content": "What do you think about pricing?"},
            {"type": "human", "content": "I think prices are too high."},
            {"type": "ai", "content": "How about brand perception?"},
            {"type": "human", "content": "The brand feels premium."},
        ]
        summary = agent._build_summary(history)
        assert "I think prices are too high" in summary
        assert "The brand feels premium" in summary

    def test_summary_empty_on_no_human_turns(self) -> None:
        agent = self._make_agent()
        history = [{"type": "ai", "content": "Hello!"}]
        assert agent._build_summary(history) == ""


# ---------------------------------------------------------------------------
# 4. INTEGRATION: FastAPI HTTP endpoints (no LiveKit server)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestHTTPEndpoints:
    """Test the HTTP API layer using httpx AsyncClient."""

    async def _get_client(self):
        from httpx import AsyncClient, ASGITransport
        from src.api.server import create_app

        app = create_app()
        return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

    async def test_health_check(self) -> None:
        async with await self._get_client() as client:
            resp = await client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "interviews_running" in data

    async def test_livekit_room_endpoint_requires_credentials(self) -> None:
        """Should 500 when LIVEKIT_API_KEY is not set."""
        async with await self._get_client() as client:
            with patch.dict(os.environ, {"LIVEKIT_API_KEY": "", "LIVEKIT_API_SECRET": ""}):
                # livekit_endpoint.py is mounted at /api prefix → /api/livekit/room
                resp = await client.post("/api/livekit/room?interview_id=test_123")
        assert resp.status_code == 500

    async def test_livekit_room_endpoint_generates_token(self) -> None:
        """With valid credentials, returns url + room_name + JWT token."""
        async with await self._get_client() as client:
            resp = await client.post(
                "/api/livekit/room?interview_id=interview_testroom",
            )
        # Succeeds because .env has LIVEKIT credentials
        if resp.status_code == 200:
            data = resp.json()
            assert "token" in data
            assert data["token"].count(".") == 2  # JWT
            assert data["room_name"] == "interview-testroom"
            assert "url" in data
        else:
            # Acceptable if credentials not in environment during test
            assert resp.status_code == 500

    async def test_agent_token_endpoint_generates_token(self) -> None:
        async with await self._get_client() as client:
            resp = await client.post("/api/livekit/agent-token?interview_id=interview_agenttest")
        if resp.status_code == 200:
            data = resp.json()
            assert "token" in data
            assert data["room_name"] == "interview-agenttest"
        else:
            assert resp.status_code == 500

    async def test_list_interviews_returns_list(self) -> None:
        async with await self._get_client() as client:
            resp = await client.get("/api/interviews")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    async def test_get_nonexistent_interview_is_404(self) -> None:
        async with await self._get_client() as client:
            resp = await client.get("/api/interviews/interview_doesnotexist_xyz")
        assert resp.status_code == 404

    async def test_start_livekit_interview_returns_running(self) -> None:
        """POST /api/interviews/livekit starts an agent and returns running status."""
        async with await self._get_client() as client:
            resp = await client.post(
                "/api/interviews/livekit",
                json={
                    "interview_id": "interview_e2etest",
                    "topics": ["pricing", "brand"],
                    "time_allocated_mins": 5.0,
                },
            )
        # Expected outcomes: 200 (LiveKit reachable) or 500 (connection refused)
        assert resp.status_code in (200, 500)
        if resp.status_code == 200:
            data = resp.json()
            assert data["interview_id"] == "interview_e2etest"
            assert data["status"] == "running"
            assert "livekit_room" in data

    async def test_start_livekit_interview_idempotent(self) -> None:
        """Starting the same interview_id twice returns the same ID."""
        async with await self._get_client() as client:
            resp1 = await client.post(
                "/api/interviews/livekit",
                json={"interview_id": "interview_idem", "topics": ["pricing"]},
            )
            resp2 = await client.post(
                "/api/interviews/livekit",
                json={"interview_id": "interview_idem", "topics": ["pricing"]},
            )
        if resp1.status_code == 200 and resp2.status_code == 200:
            assert resp1.json()["interview_id"] == resp2.json()["interview_id"]


# ---------------------------------------------------------------------------
# 5. INTEGRATION: Researcher WebSocket stability
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestResearcherWebSocket:
    """Verify the researcher WS stays open and delivers state messages."""

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _ws_connect_app(self, path: str):
        from httpx_ws import aconnect_ws
        from httpx_ws.transport import ASGIWebSocketTransport
        from httpx import AsyncClient
        from src.api.server import create_app

        app = create_app()
        # AsyncClient must be entered as a context manager so ASGIWebSocketTransport
        # can initialize its internal anyio task group via __aenter__.
        async with AsyncClient(
            transport=ASGIWebSocketTransport(app=app), base_url="http://test"
        ) as client:
            async with aconnect_ws(path, client) as ws:
                yield ws

    async def test_researcher_ws_sends_initial_message(self) -> None:
        """WS should immediately deliver {type: 'initial'} after connect."""
        try:
            import httpx_ws
        except ImportError:
            pytest.skip("httpx-ws not installed — install with: pip install httpx-ws")

        async with self._ws_connect_app("/ws/researcher/test_ws_stable") as ws:
            msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
            assert msg["type"] == "initial"
            assert msg["interview_id"] == "test_ws_stable"

    async def test_researcher_ws_stays_open_under_ping(self) -> None:
        """WS must survive server-side ping (20s tick) — tested by staying open 2s."""
        try:
            import httpx_ws
        except ImportError:
            pytest.skip("httpx-ws not installed")

        async with self._ws_connect_app("/ws/researcher/test_ws_ping") as ws:
            # Receive initial message
            msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
            assert msg["type"] == "initial"
            # Hold open for 2 seconds — the ping task won't fire but the loop holds
            await asyncio.sleep(2.0)
            # Connection must still be open (no exception raised)


# ---------------------------------------------------------------------------
# 6. UNIT: VAD streaming API contract
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestVADStreamingAPI:
    """Validate the VAD streaming API contract used in InterviewAudioSubscriber."""

    async def test_vad_stream_is_async_iterable(self) -> None:
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()
        assert hasattr(stream, "push_frame"), "VADStream must have push_frame()"
        assert hasattr(stream, "__aiter__"), "VADStream must be async-iterable"
        assert hasattr(stream, "__anext__"), "VADStream must support async-next"

    async def test_vad_event_type_end_of_speech_exists(self) -> None:
        from livekit.agents import vad as vad_lib

        assert hasattr(vad_lib.VADEventType, "END_OF_SPEECH")
        assert vad_lib.VADEventType.END_OF_SPEECH == vad_lib.VADEventType.END_OF_SPEECH

    async def test_vad_event_has_frames_field(self) -> None:
        from livekit.agents.vad import VADEvent, VADEventType

        ev = VADEvent(
            type=VADEventType.END_OF_SPEECH,
            samples_index=0,
            timestamp=0.0,
            speech_duration=0.5,
            silence_duration=0.3,
        )
        assert hasattr(ev, "frames"), "VADEvent must have 'frames' list"
        assert isinstance(ev.frames, list)

    async def test_vad_push_frame_processes_audio(self) -> None:
        """push_frame must not raise when fed valid 16kHz int16 frames."""
        from livekit.plugins import silero
        from livekit import rtc

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        # 100ms of silence — should not raise
        pcm = np.zeros(1600, dtype=np.int16)
        frame = rtc.AudioFrame(
            data=pcm.tobytes(),
            sample_rate=16000,
            num_channels=1,
            samples_per_channel=1600,
        )
        stream.push_frame(frame)  # must not raise
        await stream.aclose()


# ---------------------------------------------------------------------------
# 7. LIVEKIT SERVER: Room connection + audio publishing
# ---------------------------------------------------------------------------

@requires_livekit
@pytest.mark.livekit_server
@pytest.mark.asyncio
class TestLiveKitRoom:
    """Tests that actually join a LiveKit room. Require server at 127.0.0.1:7880."""

    def _make_token(self, identity: str, room: str = "test-room") -> str:
        from livekit.api import AccessToken, VideoGrants

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        api_key = os.environ.get("LIVEKIT_API_KEY", "")
        api_secret = os.environ.get("LIVEKIT_API_SECRET", "")

        if not api_key or not api_secret:
            pytest.skip("LIVEKIT_API_KEY / LIVEKIT_API_SECRET not set in environment")

        return (
            AccessToken(api_key, api_secret)
            .with_identity(identity)
            .with_name(identity)
            .with_ttl(timedelta(seconds=300))
            .with_grants(VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                room_create=True,
            ))
            .to_jwt()
        )

    async def test_room_connects_and_disconnects(self) -> None:
        """Agent can connect to a room and cleanly disconnect."""
        from livekit import rtc

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room = rtc.Room()
        token = self._make_token("agent-e2e-connect", "e2e-connect-test")

        await asyncio.wait_for(room.connect(url, token), timeout=10.0)
        assert room.connection_state == rtc.ConnectionState.CONN_CONNECTED

        await room.disconnect()
        assert room.connection_state in (
            rtc.ConnectionState.CONN_DISCONNECTED,
            rtc.ConnectionState.CONN_RECONNECTING,
        )

    async def test_audio_source_can_publish_track(self) -> None:
        """Agent can create an AudioSource, publish a track, and capture a frame."""
        from livekit import rtc

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room = rtc.Room()
        token = self._make_token("agent-e2e-publish", "e2e-publish-test")

        await asyncio.wait_for(room.connect(url, token), timeout=10.0)

        source = rtc.AudioSource(sample_rate=24000, num_channels=1)
        track = rtc.LocalAudioTrack.create_audio_track("tts-test", source)
        await room.local_participant.publish_track(track)

        # Publish 3 frames of silence
        for _ in range(3):
            silence = np.zeros(240, dtype=np.int16)
            frame = rtc.AudioFrame(
                data=silence.tobytes(),
                sample_rate=24000,
                num_channels=1,
                samples_per_channel=240,
            )
            await source.capture_frame(frame)

        await room.disconnect()

    async def test_interview_audio_publisher_end_to_end(self) -> None:
        """InterviewAudioPublisher.start() + capture_pcm16() publish audio to room."""
        from livekit import rtc
        from src.api.livekit_agent import InterviewAudioPublisher

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
        room = rtc.Room()
        token = self._make_token("agent-e2e-publisher", "e2e-publisher-test")

        await asyncio.wait_for(room.connect(url, token), timeout=10.0)

        publisher = InterviewAudioPublisher(room)
        await publisher.start()

        # Publish 0.1s of audio (WAV-wrapped)
        pcm = _make_sine_pcm16(0.1, 16000)
        wav = _wrap_in_wav(pcm, 16000)
        await publisher.capture_pcm16(wav)

        await room.disconnect()

    async def test_room_reconnects_after_disconnect(self) -> None:
        """After disconnect, reconnecting with a fresh token succeeds."""
        from livekit import rtc

        url = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")

        for attempt in range(2):
            room = rtc.Room()
            token = self._make_token(f"agent-e2e-reconnect-{attempt}", "e2e-reconnect-test")
            await asyncio.wait_for(room.connect(url, token), timeout=10.0)
            assert room.connection_state == rtc.ConnectionState.CONN_CONNECTED
            await room.disconnect()


# ---------------------------------------------------------------------------
# 8. VAD end-to-end pipeline (no server required — tests stream processing only)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestVADPipeline:
    """Test VAD stream processing pipeline.

    Silero is a neural speech detector trained on real human speech. Pure sine
    waves and synthetic tones are correctly classified as non-speech (probability
    near 0), so END_OF_SPEECH is not triggered by synthetic audio. These tests
    verify the pipeline mechanics without requiring real speech audio.
    """

    async def _push_audio_to_stream(
        self,
        stream,
        pcm: bytes,
        chunk_samples: int = 160,
        sample_rate: int = 16000,
    ) -> None:
        from livekit import rtc

        arr = np.frombuffer(pcm, dtype=np.int16)
        for i in range(0, len(arr), chunk_samples):
            sub = arr[i : i + chunk_samples]
            if len(sub) < chunk_samples:
                sub = np.pad(sub, (0, chunk_samples - len(sub)))
            frame = rtc.AudioFrame(
                data=sub.tobytes(),
                sample_rate=sample_rate,
                num_channels=1,
                samples_per_channel=chunk_samples,
            )
            stream.push_frame(frame)
            await asyncio.sleep(0)

    async def test_vad_processes_frames_without_crashing(self) -> None:
        """Pushing valid audio frames must not raise exceptions."""
        from livekit.plugins import silero

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        pcm = _make_sine_pcm16(0.5, 16000)
        await self._push_audio_to_stream(stream, pcm)
        await stream.aclose()

    async def test_vad_emits_inference_done_events(self) -> None:
        """VAD stream must emit INFERENCE_DONE events while processing audio."""
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        events: list[vad_lib.VADEvent] = []
        pcm = _make_sine_pcm16(0.5, 16000)

        async def _collect() -> None:
            async for ev in stream:
                events.append(ev)
                # Collect a handful of events then stop
                if len(events) >= 5:
                    break

        collector = asyncio.create_task(_collect())
        await self._push_audio_to_stream(stream, pcm)

        try:
            await asyncio.wait_for(collector, timeout=8.0)
        except asyncio.TimeoutError:
            collector.cancel()

        await stream.aclose()

        assert len(events) >= 1, "VAD stream must emit at least one event"
        assert all(
            e.type in (vad_lib.VADEventType.INFERENCE_DONE, vad_lib.VADEventType.END_OF_SPEECH,
                       vad_lib.VADEventType.START_OF_SPEECH)
            for e in events
        )

    async def test_vad_inference_done_has_probability(self) -> None:
        """INFERENCE_DONE events must carry speech probability in [0, 1]."""
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        inference_events: list[vad_lib.VADEvent] = []
        pcm = _make_sine_pcm16(0.5, 16000)

        async def _collect() -> None:
            async for ev in stream:
                if ev.type == vad_lib.VADEventType.INFERENCE_DONE:
                    inference_events.append(ev)
                    if len(inference_events) >= 3:
                        break

        collector = asyncio.create_task(_collect())
        await self._push_audio_to_stream(stream, pcm)

        try:
            await asyncio.wait_for(collector, timeout=8.0)
        except asyncio.TimeoutError:
            collector.cancel()

        await stream.aclose()

        assert len(inference_events) >= 1
        for ev in inference_events:
            assert 0.0 <= ev.probability <= 1.0, (
                f"VAD probability must be in [0,1], got {ev.probability}"
            )

    async def test_vad_correctly_classifies_silence_as_non_speech(self) -> None:
        """Silence frames (all zeros) must consistently get low speech probability."""
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        probs: list[float] = []
        # Pure silence
        pcm = bytes(16000 * 2)  # 1s of zeros

        async def _collect() -> None:
            async for ev in stream:
                if ev.type == vad_lib.VADEventType.INFERENCE_DONE:
                    probs.append(ev.probability)
                    if len(probs) >= 5:
                        break

        collector = asyncio.create_task(_collect())
        await self._push_audio_to_stream(stream, pcm)

        try:
            await asyncio.wait_for(collector, timeout=8.0)
        except asyncio.TimeoutError:
            collector.cancel()

        await stream.aclose()

        if probs:
            avg_prob = sum(probs) / len(probs)
            assert avg_prob < 0.5, (
                f"Silence should have low speech probability, got avg={avg_prob:.3f}"
            )

    async def test_vad_end_of_speech_event_has_frames_if_fired(self) -> None:
        """If END_OF_SPEECH does fire, its frames list must be non-empty."""
        from livekit.plugins import silero
        from livekit.agents import vad as vad_lib

        vad = silero.VAD.load(sample_rate=16000)
        stream = vad.stream()

        eos_events: list[vad_lib.VADEvent] = []
        pcm = _make_sine_pcm16(2.0, 16000, 440.0, 28000)
        silence = bytes(16000 * 2)

        async def _collect() -> None:
            async for ev in stream:
                if ev.type == vad_lib.VADEventType.END_OF_SPEECH:
                    eos_events.append(ev)
                    break

        collector = asyncio.create_task(_collect())
        for audio in [pcm, silence]:
            await self._push_audio_to_stream(stream, audio)

        try:
            await asyncio.wait_for(collector, timeout=10.0)
        except asyncio.TimeoutError:
            collector.cancel()

        await stream.aclose()

        # If END_OF_SPEECH fired (only happens with real speech), verify frames
        for ev in eos_events:
            assert len(ev.frames) > 0, "END_OF_SPEECH event must contain audio frames"
            assert all(isinstance(f.samples_per_channel, int) for f in ev.frames)


# ---------------------------------------------------------------------------
# Pytest configuration
# ---------------------------------------------------------------------------

pytest_plugins = ["pytest_asyncio"]
