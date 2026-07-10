"""
LiveKit agent worker for the web interview flow (Phase 36-livekit).

This module implements the backend agent participant that joins a LiveKit room
and drives the interview conversation using the existing LangGraph app.

Architecture:
    Frontend respondent publishes mic audio → LiveKit room
    ↓
    Agent subscribes to respondent audio → VAD endpointing → STT transcription
    ↓
    LangGraph interviewer_node generates next utterance
    ↓
    TTS synthesizes audio → Agent publishes TTS track to room
    ↓
    Frontend respondent subscribes to agent audio → plays TTS
    ↓
    StateBroadcaster pushes state snapshots to researcher WebSocket

The agent runs as a background asyncio.Task when an interview is started
via the LiveKit-enabled endpoint (POST /api/interviews/livekit).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
import os
import tempfile
import wave
from typing import AsyncGenerator

import numpy as np
from livekit import rtc
from livekit.agents import vad as vad_lib
from livekit.plugins import silero

from src import logger
from src.api.websocket import broadcaster


# ---------------------------------------------------------------------------
# LiveKit room audio subscriber
# ---------------------------------------------------------------------------

class InterviewAudioSubscriber:
    """Subscribes to a participant's audio track in a LiveKit room and
    yields complete utterances based on Silero VAD endpointing.

    Uses the LiveKit VAD streaming API:
      vad = silero.VAD.load()
      stream = vad.stream()
      stream.push_frame(frame)
      async for event in stream:
          if event.type == vad_lib.VADEventType.END_OF_SPEECH:
              # event.frames contains the complete utterance
    """

    def __init__(
        self,
        room: rtc.Room,
        participant_identity: str,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> None:
        self._room = room
        self._participant_identity = participant_identity
        self._sample_rate = sample_rate
        self._channels = channels
        # min_silence_duration: how long a pause must last before END_OF_SPEECH fires.
        # Default (0.55s) is too aggressive for interview use — natural speech has
        # 1-2s pauses between sentences. 1.5s allows mid-sentence breathing without
        # cutting off the respondent.
        self._vad = silero.VAD.load(
            sample_rate=sample_rate,
            min_silence_duration=float(os.environ.get("VAD_SILENCE_DURATION", "1.5")),
            min_speech_duration=float(os.environ.get("VAD_MIN_SPEECH", "0.2")),
        )
        self._stream = self._vad.stream()
        # Set to True while agent TTS is playing to suppress acoustic-echo utterances
        self._suppressed: bool = False
        # Exposed so _run_interview can drain echo-accumulated items after TTS
        self._utterance_queue: asyncio.Queue[bytes] = asyncio.Queue()

    def request_stop(self) -> None:
        """Wake the listen() generator immediately by injecting a sentinel.

        Used by LiveKitInterviewAgent.stop_gracefully() so the main loop exits
        without waiting 60s for the next utterance to arrive.
        """
        try:
            self._utterance_queue.put_nowait(b"")  # b"" is the sentinel → generator returns
        except Exception:
            pass

    def suppress(self) -> None:
        """Call before TTS plays — new END_OF_SPEECH events are discarded."""
        self._suppressed = True

    def resume(self) -> None:
        """Call after TTS finishes — drain any echo utterances, then resume."""
        self._suppressed = False
        drained = 0
        while not self._utterance_queue.empty():
            try:
                self._utterance_queue.get_nowait()
                drained += 1
            except asyncio.QueueEmpty:
                break
        if drained:
            logger.debug("[subscriber] Drained %d echo utterance(s) after TTS", drained)

    async def listen(self) -> AsyncGenerator[bytes, None]:
        """Subscribe to the respondent's audio track and yield complete
        utterance audio buffers (int16 PCM, 16kHz mono) as they are
        endpoint-ed by VAD.
        """
        # Wait for the respondent's mic track to be subscribed.
        # Retry for up to 30 seconds (60 × 0.5s).
        track = None
        for attempt in range(60):
            for participant in self._room.remote_participants.values():
                if participant.identity != self._participant_identity:
                    continue
                for pub in participant.track_publications.values():
                    if pub.source == rtc.TrackSource.SOURCE_MICROPHONE:
                        if not pub.subscribed:
                            pub.set_subscribed(True)
                        if pub.track:
                            track = pub.track
                            break
            if track:
                logger.info(
                    "[subscriber] Found mic track for %s after %.1fs",
                    self._participant_identity,
                    attempt * 0.5,
                )
                break
            if attempt % 10 == 0:
                pids = [p.identity for p in self._room.remote_participants.values()]
                logger.info("[subscriber] attempt=%d looking for %s, room has: %s",
                            attempt, self._participant_identity, pids or "nobody")
            await asyncio.sleep(0.5)

        if not track:
            logger.warning(
                "[subscriber] No mic track for %s after 30s",
                self._participant_identity,
            )
            return

        logger.info("Streaming audio from %s", self._participant_identity)
        audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)

        async def _push_frames() -> None:
            async for event in audio_stream:
                frame: rtc.AudioFrame = event.frame
                if frame.sample_rate != 16000:
                    frame = self._resample_frame(frame, 16000)
                self._stream.push_frame(frame)

        async def _consume_vad() -> None:
            async for vad_event in self._stream:
                if vad_event.type == vad_lib.VADEventType.END_OF_SPEECH:
                    if self._suppressed:
                        logger.debug("[subscriber] Suppressed echo utterance (TTS playing)")
                        continue
                    all_data = b"".join(f.data for f in vad_event.frames)
                    audio_np = np.frombuffer(all_data, dtype=np.int16)
                    utterance_bytes = audio_np.tobytes()
                    logger.debug(
                        "VAD END_OF_SPEECH: %d samples, %.2fs",
                        len(audio_np),
                        vad_event.speech_duration,
                    )
                    await self._utterance_queue.put(utterance_bytes)
            await self._utterance_queue.put(b"")  # sentinel on stream end

        push_task = asyncio.create_task(_push_frames())
        vad_task = asyncio.create_task(_consume_vad())

        try:
            while True:
                utterance = await self._utterance_queue.get()
                if not utterance:
                    break
                yield utterance
        finally:
            push_task.cancel()
            vad_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await push_task
            with contextlib.suppress(asyncio.CancelledError):
                await vad_task

    @staticmethod
    def _resample_frame(frame: rtc.AudioFrame, target_sr: int) -> rtc.AudioFrame:
        """Resample an AudioFrame to the target sample rate."""
        if frame.sample_rate == target_sr:
            return frame
        audio_np = np.frombuffer(frame.data, dtype=np.int16)
        resampled = np.interp(
            np.arange(len(audio_np) * target_sr / frame.sample_rate),
            np.arange(len(audio_np)),
            audio_np,
        ).astype(np.int16)
        samples_per_channel = len(resampled)
        return rtc.AudioFrame(
            data=resampled.tobytes(),
            sample_rate=target_sr,
            num_channels=frame.num_channels,
            samples_per_channel=samples_per_channel,
        )


# ---------------------------------------------------------------------------
# STT transcription using whisper-cli
# ---------------------------------------------------------------------------

async def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe int16 PCM (16kHz mono) bytes using whisper-cli subprocess."""
    # Require at least 0.5s of audio (16000 samples/s × 2 bytes = 16000 bytes)
    if len(audio_bytes) < 16000:
        logger.debug("STT: audio too short (%d bytes), skipping", len(audio_bytes))
        return ""

    try:
        import re
        import soundfile as sf

        audio_np = np.frombuffer(audio_bytes, dtype=np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
            wav_path = wav_tmp.name

        # Write int16 directly — soundfile normalises float32 to [-1,1] which would
        # clip all samples > 1.0 (i.e. every sample) into a square wave.
        sf.write(wav_path, audio_np, 16000)

        # Use WHISPER_BIN if set (matches the .env path), fall back to WHISPER_CMD
        whisper_cmd = os.environ.get("WHISPER_BIN") or os.environ.get("WHISPER_CMD", "whisper-cli")
        whisper_model = os.environ.get("WHISPER_MODEL", "")
        cmd = [whisper_cmd, "-f", wav_path]
        if whisper_model:
            cmd += ["-m", whisper_model]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=60.0)

        try:
            os.unlink(wav_path)
        except OSError:
            pass

        raw = stdout.decode("utf-8", errors="ignore")

        # whisper-cli stdout format: "[HH:MM:SS.mmm --> HH:MM:SS.mmm]   text"
        # Strip the full [time --> time] prefix from each line, then drop metadata lines.
        lines = []
        for line in raw.splitlines():
            line = re.sub(r"\[[\d:.,\s]+-->\s*[\d:.,\s]+\]\s*", "", line).strip()
            if line and not line.startswith("whisper_"):
                lines.append(line)
        transcript = " ".join(lines).strip()

        if not transcript:
            logger.debug("STT empty result for %.2fs of audio",
                         len(audio_bytes) / 32000)
        else:
            logger.info("STT: '%s'", transcript[:120])

        return transcript

    except Exception as e:
        logger.error("STT transcription failed: %s", e)
        return ""


# ---------------------------------------------------------------------------
# TTS synthesis
# ---------------------------------------------------------------------------

def _pcm16_to_wav(pcm16_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw int16 PCM bytes (no header) in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def _pcm_f32_to_wav(audio_f32: np.ndarray, sample_rate: int) -> bytes:
    """Wrap a float32 audio array in a WAV container as int16."""
    audio_i16 = np.clip(audio_f32 * 32767, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_i16.tobytes())
    return buf.getvalue()


def _wav_duration_secs(wav_bytes: bytes) -> float:
    """Return the playback duration of a WAV file in seconds."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            return wf.getnframes() / wf.getframerate()
    except Exception:
        return max(1.0, len(wav_bytes) / 48000)


async def synthesize_tts(text: str) -> bytes:
    """Synthesize TTS audio for the given text.

    Priority:
      1. tts_helper.py via TTS_VENV_PYTHON — KokoroTTS (high quality, 24kHz float32)
      2. macOS `say` + ffmpeg — fallback (lower quality)

    Returns WAV bytes (RIFF header + int16 PCM) so capture_pcm16() can read
    the sample rate from the header and resample correctly.
    """
    tts_python = os.environ.get("TTS_VENV_PYTHON", "")
    tts_helper_path = os.environ.get("TTS_HELPER", "")

    # --- Primary: KokoroTTS via tts_venv ---
    if tts_python and tts_helper_path:
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                tts_python, tts_helper_path, "--text", text,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)

            if stdout and len(stdout) > 0:
                audio_f32 = np.frombuffer(stdout, dtype=np.float32)
                wav_bytes = _pcm_f32_to_wav(audio_f32, sample_rate=24000)
                logger.debug("TTS via KokoroTTS: %d bytes (%.1fs)",
                             len(wav_bytes), _wav_duration_secs(wav_bytes))
                return wav_bytes
            else:
                logger.warning("tts_helper returned empty output: %s",
                               stderr.decode("utf-8", errors="ignore")[:200])
        except (asyncio.TimeoutError, asyncio.CancelledError) as e:
            # Kill the subprocess so it doesn't orphan and block subsequent calls
            if proc is not None:
                with contextlib.suppress(Exception):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
            if isinstance(e, asyncio.CancelledError):
                raise
            logger.warning("TTS tts_helper timed out after 30s — falling back to say")
        except Exception as e:
            logger.warning("TTS via tts_helper failed: %s", e)

    # --- Fallback: macOS say → AIFF → ffmpeg → WAV ---
    try:
        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as aiff_tmp:
            aiff_path = aiff_tmp.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
            wav_path = wav_tmp.name

        tts_voice = os.environ.get("TTS_VOICE", "Samantha")
        proc = await asyncio.create_subprocess_exec(
            "say", "-o", aiff_path, "-v", tts_voice, text,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", aiff_path,
            "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", wav_path,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

        wav_bytes = open(wav_path, "rb").read()
        for p in [aiff_path, wav_path]:
            try:
                os.unlink(p)
            except OSError:
                pass

        logger.debug("TTS via macOS say: %d bytes (%.1fs)",
                     len(wav_bytes), _wav_duration_secs(wav_bytes))
        return wav_bytes

    except Exception as e:
        logger.error("TTS fallback (say) failed: %s", e)
        return b""


# ---------------------------------------------------------------------------
# LiveKit track publisher
# ---------------------------------------------------------------------------

class InterviewAudioPublisher:
    """Publishes TTS audio as a track in the LiveKit room.

    Uses AudioSource + LocalAudioTrack API:
      source = AudioSource(24000, 1)
      track = LocalAudioTrack.create_audio_track("tts-audio", source)
      participant.publish_track(track)
      source.capture_frame(AudioFrame(...))
    """

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self._source: rtc.AudioSource | None = None
        self._track: rtc.LocalAudioTrack | None = None

    async def start(self) -> None:
        """Create and publish the TTS audio track."""
        # 24kHz is the standard for LiveKit audio tracks
        self._source = rtc.AudioSource(sample_rate=24000, num_channels=1)
        self._track = rtc.LocalAudioTrack.create_audio_track("tts-audio", self._source)
        await self._room.local_participant.publish_track(self._track)
        logger.info("Published TTS audio track to room")

    async def capture_pcm16(self, audio_bytes: bytes, from_sample_rate: int = 16000) -> None:
        """Capture audio bytes to the TTS track.

        Accepts either raw int16 PCM or WAV-wrapped audio (RIFF header auto-detected
        and stripped). Resamples to 24kHz if needed. Sends in 10ms chunks so the
        LiveKit server receives properly-sized audio frames.

        AudioSource.capture_frame() is async in livekit-rtc — must be awaited.
        """
        if self._source is None or not audio_bytes:
            return

        # Strip WAV header if present, and read the actual sample rate from it
        if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                    from_sample_rate = wf.getframerate()
                    audio_np = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            except Exception as e:
                logger.warning("Failed to parse WAV header: %s — using raw bytes", e)
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        else:
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)

        if len(audio_np) == 0:
            return

        # Resample to 24kHz (LiveKit standard)
        if from_sample_rate != 24000:
            audio_np = self._resample(audio_np, from_sample_rate, 24000)

        # Send in 10ms chunks (240 samples at 24kHz) — proper frame sizing for LiveKit
        CHUNK_SAMPLES = 240  # 10ms × 24000 samples/s
        for i in range(0, len(audio_np), CHUNK_SAMPLES):
            chunk = audio_np[i : i + CHUNK_SAMPLES]
            if len(chunk) == 0:
                break
            frame = rtc.AudioFrame(
                data=chunk.tobytes(),
                sample_rate=24000,
                num_channels=1,
                samples_per_channel=len(chunk),
            )
            try:
                await self._source.capture_frame(frame)
            except Exception as e:
                logger.error("Failed to capture audio frame: %s", e)
                break

    @staticmethod
    def _resample(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """Linear resampling."""
        if from_sr == to_sr:
            return audio
        ratio = to_sr / from_sr
        length = int(len(audio) * ratio)
        indices = np.arange(length) / ratio
        indices = np.clip(indices, 0, len(audio) - 1)
        left = indices.astype(int)
        right = np.minimum(left + 1, len(audio) - 1)
        frac = indices - left
        return (audio[left] * (1 - frac) + audio[right] * frac).astype(np.int16)


# ---------------------------------------------------------------------------
# Main LiveKit Interview Agent
# ---------------------------------------------------------------------------

class LiveKitInterviewAgent:
    """End-to-end interview agent that joins a LiveKit room and drives
    the conversation using the LangGraph interview graph.

    This is the core bridge between LiveKit WebRTC audio and the existing
    LangGraph interview logic (nodes.py, graph.py, schema.py).
    """

    def __init__(
        self,
        interview_id: str,
        topics: list[str],
        time_mins: float = 60.0,
        url: str = "",
        token: str = "",
        room_name: str = "",
        raw_id: str = "",
    ) -> None:
        self._interview_id = interview_id
        self._raw_id = raw_id or interview_id.removeprefix("interview_")
        self._topics = topics
        self._time_mins = time_mins
        self._url = url
        self._token = token
        self._room_name = room_name or f"interview-{self._raw_id}"
        self._running = False
        self._task: asyncio.Task | None = None
        # Graceful stop: set to True to exit the loop cleanly and generate a report
        self._stop_graceful: bool = False
        # Kept in sync with _run_interview so stop_gracefully() can write a report
        self._conversation_history: list[dict] = []
        self._topic_coverage: dict[str, str] = {}
        self._report_path: str | None = None
        # Subscriber reference so stop_gracefully() can wake the blocked listen loop
        self._subscriber: "InterviewAudioSubscriber | None" = None
        # Write-behind queue: turn dicts are put here and drained by _db_writer_task
        # so DB writes never block the TTS hot path.
        self._db_queue: asyncio.Queue = asyncio.Queue()
        self._db_writer_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the agent — join the LiveKit room and begin the interview loop."""
        if self._running:
            return

        self._running = True
        # Start write-behind DB writer before the interview loop
        self._db_writer_task = asyncio.create_task(self._db_writer(), name=f"db-writer-{self._interview_id}")
        self._task = asyncio.create_task(self._run_interview())
        # Surface silent exceptions — asyncio tasks swallow errors unless awaited
        self._task.add_done_callback(self._on_task_done)
        logger.info("LiveKit interview agent starting: room=%s, interview=%s", self._room_name, self._interview_id)
        # Register interview in the unified registry (best-effort; never raises)
        await self._db_register_interview()

    def _on_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            logger.info("LiveKit agent task cancelled: interview=%s", self._interview_id)
        elif task.exception():
            logger.error(
                "LiveKit agent task raised unhandled exception: interview=%s",
                self._interview_id,
                exc_info=task.exception(),
            )

    async def stop(self) -> None:
        """Stop the agent immediately (hard cancel)."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def stop_gracefully(self) -> str | None:
        """Stop the interview immediately, write a report, return the path.

        Does NOT wait for the closing TTS — the researcher clicked Stop and
        expects instant feedback. The background task is cancelled after the
        report is written from whatever history is available.
        """
        self._stop_graceful = True
        self._running = False

        # Wake the blocked listen() generator so it exits without waiting
        # for the next utterance (which might never come).
        if self._subscriber is not None:
            self._subscriber.request_stop()

        # Write report immediately from the state we have right now
        if not self._report_path:
            self._report_path = self._write_report()

        # Broadcast a final "stopped" state to the researcher dashboard
        try:
            await broadcaster.broadcast_agent_status(self._interview_id, "idle")
        except Exception:
            pass

        # Cancel the background task — don't wait for closing TTS
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

        turn_count = len([m for m in self._conversation_history if m.get("type") == "human"])
        elapsed = 0.0  # unknown at stop time — best effort
        await self._db_complete_interview(self._report_path, elapsed, turn_count)

        logger.info("Interview stopped by researcher: id=%s report=%s",
                    self._interview_id, self._report_path)
        return self._report_path

    # ------------------------------------------------------------------
    # Persistence helpers (Phase 41b)
    # ------------------------------------------------------------------

    async def _db_register_interview(self) -> None:
        """Insert/update the interviews row for this session (best-effort)."""
        try:
            from src.persistence.interviews import InterviewRepository
            async with await InterviewRepository.open() as repo:
                await repo.upsert_interview(
                    interview_id=self._interview_id,
                    channel="voice",
                    target_topics=self._topics,
                    status="running",
                    time_allocated_mins=self._time_mins,
                )
        except Exception as e:
            logger.debug("DB register interview failed (non-fatal): %s", e)

    def _db_enqueue_turn(
        self,
        turn_number: int,
        role: str,
        content: str,
        topic: str | None,
    ) -> None:
        """Put a turn record on the write-behind queue. Never blocks."""
        try:
            from datetime import datetime, timezone
            self._db_queue.put_nowait({
                "interview_id": self._interview_id,
                "turn_number": turn_number,
                "role": role,
                "content": content,
                "topic": topic,
                "modality": "voice",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })
        except Exception:
            pass  # queue full is non-fatal

    async def _db_writer(self) -> None:
        """Background task: drain the write-behind queue to SQLite."""
        try:
            from src.persistence.interviews import InterviewRepository
            async with await InterviewRepository.open() as repo:
                while True:
                    item = await self._db_queue.get()
                    if item is None:  # sentinel — stop writer
                        break
                    try:
                        if item.get("__voice_meta__"):
                            # Phase 45: resolve turn_id by turn_number then write metadata
                            turn_number = item["turn_number"]
                            meta = item["meta"]
                            async with repo._conn.execute(
                                "SELECT id FROM interview_turns WHERE interview_id=? AND turn_number=? AND role='respondent'",
                                (self._interview_id, turn_number),
                            ) as cur:
                                row = await cur.fetchone()
                            if row:
                                await repo.update_turn_voice_metadata(row[0], meta)
                        else:
                            await repo.record_turn(**item)
                    except Exception as e:
                        logger.debug("DB write failed (non-fatal): %s", e)
                    self._db_queue.task_done()
        except Exception as e:
            logger.debug("DB writer task error (non-fatal): %s", e)

    async def _db_complete_interview(self, report_path: str | None, elapsed_mins: float, turn_count: int) -> None:
        """Mark the interview as completed in the registry."""
        try:
            from src.persistence.interviews import InterviewRepository
            # Flush queue first
            self._db_queue.put_nowait(None)  # sentinel
            if self._db_writer_task:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._db_writer_task, timeout=5.0)
            async with await InterviewRepository.open() as repo:
                await repo.complete_interview(
                    interview_id=self._interview_id,
                    report_path=report_path,
                    time_elapsed_mins=elapsed_mins,
                    turn_count=turn_count,
                    status="completed",
                )
        except Exception as e:
            logger.debug("DB complete interview failed (non-fatal): %s", e)

    def _write_report(self) -> str | None:
        """Write a Markdown report to data/reports/."""
        import datetime
        import os
        if not self._conversation_history:
            return None
        try:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            reports_dir = os.environ.get("REPORTS_DIR", "data/reports")
            os.makedirs(reports_dir, exist_ok=True)
            report_path = os.path.join(reports_dir, f"interview_report_{ts}.md")
            lines = [
                f"# Interview Report — {ts}",
                f"\n**Interview ID:** {self._interview_id}",
                f"**Topics:** {', '.join(self._topics) or 'N/A'}",
                "\n## Topic Coverage",
            ]
            for topic, status in self._topic_coverage.items():
                icon = "✓" if status == "fully_covered" else "~" if status == "partially_covered" else "○"
                lines.append(f"- {icon} **{topic}**: {status.replace('_', ' ')}")
            lines.append("\n## Transcript\n")
            for msg in self._conversation_history:
                role = "**Interviewer**" if msg.get("type") == "ai" else "**Respondent**"
                content = msg.get("content", "").strip()
                if content:
                    lines.append(f"{role}: {content}\n")
            with open(report_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            logger.info("Interview report written: %s", report_path)
            return report_path
        except Exception as e:
            logger.error("Failed to write interview report: %s", e)
            return None

    async def _run_interview(self) -> None:
        """Main interview loop: join room → listen → LangGraph → TTS → repeat."""
        room = rtc.Room()

        # Track state across turns
        turn_count = 0
        max_turns = int(os.environ.get("MAX_INTERVIEW_TURNS", "100"))
        min_turns_before_end = int(os.environ.get("MIN_TURNS_BEFORE_END", "3"))
        conversation_history: list[dict] = []
        topic_coverage: dict[str, str] = {t: "unaddressed" for t in self._topics}
        topic_turn_counts: dict[str, int] = {t: 0 for t in self._topics}
        topic_confidence: dict[str, float] = {t: 0.0 for t in self._topics}
        current_topic: str | None = None
        urgency_level: str = "normal"
        completeness_score: float = 0.0
        start_time = asyncio.get_running_loop().time()

        # Publisher for TTS audio
        publisher = InterviewAudioPublisher(room)

        # Connect to LiveKit room
        try:
            await room.connect(
                self._url or os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880"),
                self._token,
            )
            logger.info("Connected to LiveKit room: %s", self._room_name)
        except Exception as e:
            logger.error("Failed to connect to LiveKit: %s", e)
            return

        # Create and publish TTS track
        await publisher.start()

        # Set up audio subscriber for respondent
        subscriber = InterviewAudioSubscriber(
            room,
            participant_identity=f"respondent-{self._raw_id}",
        )
        # Expose so stop_gracefully() can inject a sentinel to wake the listen loop
        self._subscriber = subscriber

        # --- Wait for respondent to join AND publish their mic before greeting ---
        respondent_identity = f"respondent-{self._raw_id}"
        logger.info("Waiting for respondent with mic: %s", respondent_identity)

        respondent_ready = False
        for attempt in range(120):  # 60s (120 × 0.5s)
            # Log room state every 5s so it's visible in the terminal
            if attempt % 10 == 0:
                pids = [f"{p.identity}(tracks={len(p.track_publications)})"
                        for p in room.remote_participants.values()]
                logger.info("[agent] waiting attempt=%d remote_participants=%s", attempt, pids or "none")

            for participant in room.remote_participants.values():
                if participant.identity != respondent_identity:
                    continue
                for pub in participant.track_publications.values():
                    # Explicitly subscribe in case auto-subscribe hasn't fired yet
                    if pub.source == rtc.TrackSource.SOURCE_MICROPHONE:
                        if not pub.subscribed:
                            logger.info("[agent] Calling set_subscribed(True) for mic track")
                            pub.set_subscribed(True)
                        if pub.track:
                            respondent_ready = True
                            logger.info(
                                "[agent] Respondent ready — mic track subscribed after %.1fs",
                                attempt * 0.5,
                            )
                            break
            if respondent_ready:
                break
            await asyncio.sleep(0.5)

        if not respondent_ready:
            logger.warning("Respondent with mic not found within 60s, starting anyway")

        # --- Initial greeting ---
        greeting = "Hello! Thank you for participating in this research interview. " \
                   "I'll be asking you a series of questions about your experiences " \
                   "and opinions. There are no right or wrong answers — I'm just " \
                   "interested in your honest perspective. " \
                   "Let's begin."

        tts_audio = await synthesize_tts(greeting)
        if tts_audio:
            await broadcaster.broadcast_agent_status(self._interview_id, "speaking")
            subscriber.suppress()
            await publisher.capture_pcm16(tts_audio)
            # capture_pcm16 paces frames at real-time (10ms per frame via capture_frame).
            # The additional sleep would double the wait — keep only a short tail buffer.
            await asyncio.sleep(0.5)
            subscriber.resume()  # drains echo accumulated during playback
        # Tell respondent to speak NOW — this is the missing status after the greeting.
        await broadcaster.broadcast_agent_status(self._interview_id, "listening")

        conversation_history.append({"type": "ai", "content": greeting})

        # --- Broadcast greeting state so frontend knows agent is ready ---
        snapshot = {
            "topic_coverage": topic_coverage,
            "urgency_level": "normal",
            "time_elapsed_mins": 0.0,
            "turn_count": 0,
            "current_topic": None,
            "conversation_summary": "",
            "completeness_score": 0.0,
            "last_user_response": None,
            "last_interviewer_utterance": greeting[:200],
            "previous_topic": None,
            "topic_transition_text": None,
            "topic_confidence": dict(topic_confidence),
            "topic_turn_counts": dict(topic_turn_counts),
            "conversation_history": [
                {"type": "ai", "content": greeting[:500]}
            ],
            "time_allocated_mins": self._time_mins,
            "agent_status": "listening",  # greeting done, now waiting for respondent
            "timestamp": asyncio.get_running_loop().time(),
        }
        await broadcaster.broadcast_state(self._interview_id, snapshot)
        logger.info("Agent ready — greeting broadcast for interview %s", self._interview_id)

        # Keep instance vars in sync so stop_gracefully() can write a report
        self._conversation_history = conversation_history
        self._topic_coverage = topic_coverage

        # --- Main interview loop ---
        async for utterance_audio in subscriber.listen():
            if not self._running or self._stop_graceful:
                break

            # Sync history for report generation on graceful stop
            self._conversation_history = conversation_history
            self._topic_coverage = topic_coverage

            turn_count += 1
            elapsed_mins = (asyncio.get_running_loop().time() - start_time) / 60.0

            # Only enforce time/turn limits when NOT in open-ended mode
            if turn_count > max_turns:
                logger.info("Max turns (%d) reached", max_turns)
                break
            if elapsed_mins > self._time_mins:
                logger.info("Time budget reached (%.1f min)", elapsed_mins)
                break

            # Speech detected → tell the respondent we're processing
            await broadcaster.broadcast_agent_status(self._interview_id, "thinking")

            # Transcribe
            transcript = await transcribe_audio(utterance_audio)
            if not transcript or not transcript.strip():
                logger.debug("Empty transcript, skipping turn")
                await broadcaster.broadcast_agent_status(self._interview_id, "listening")
                continue

            logger.info("[Respondent] Turn %d: '%s'", turn_count, transcript[:200])

            # --- Phase 45: paralinguistic + emotion analysis ---
            # utterance_audio is raw int16 PCM from the VAD — must be wrapped in
            # a WAV container before passing to analyse_voice (which calls wave.open).
            voice_signal = ""
            voice_meta = None
            try:
                from src.analysis.voice_features import analyse_voice, build_voice_signal_text
                wav_for_analysis = _pcm16_to_wav(utterance_audio, sample_rate=16000)
                voice_meta = await asyncio.to_thread(
                    analyse_voice,
                    wav_for_analysis,
                    transcript,
                    None,   # pause_before_ms: VAD gap tracking is a future improvement
                )
                voice_signal = build_voice_signal_text(voice_meta)
                if voice_signal:
                    logger.info("[voice-signal] %s", voice_signal[:200])
            except Exception as _vex:
                logger.warning("Voice analysis failed (non-fatal): %s", _vex)

            # Build human_entry NOW (with voice_meta) so it's ready for all exit paths
            human_entry: dict = {"type": "human", "content": transcript}
            if voice_meta is not None:
                human_entry["voice_meta"] = {
                    "acoustic_valence":         voice_meta.acoustic_valence,
                    "acoustic_arousal":         voice_meta.acoustic_arousal,
                    "text_valence":             voice_meta.text_valence,
                    "text_acoustic_divergence": voice_meta.text_acoustic_divergence,
                    "sme_review_flag":          voice_meta.sme_review_flag,
                    "sme_flag_reason":          voice_meta.sme_flag_reason,
                    "hesitation_count":         voice_meta.hesitation_count,
                    "message_word_count":       voice_meta.message_word_count,
                    "speaking_rate_wpm":        voice_meta.speaking_rate_wpm,
                    "pause_before_ms":          voice_meta.pause_before_ms,
                    "response_latency_ms":      voice_meta.response_latency_ms,
                    "energy_rms":               voice_meta.energy_rms,
                }

            # --- Phase 44 fix: evaluate BEFORE generating the next question ---
            # current_topic is the topic we were asking about in the previous turn.
            # On turn 1, current_topic is None (greeting had no topic) — skip evaluation.
            if current_topic is not None:
                coverage_update, completeness_score, last_confidence = await self._evaluate_response(
                    topic=current_topic,
                    response=transcript,
                    coverage=topic_coverage,
                    completeness_score=completeness_score,
                )
                topic_coverage.update(coverage_update)

                # Track per-topic turn counts and confidence
                topic_turn_counts[current_topic] = topic_turn_counts.get(current_topic, 0) + 1
                if last_confidence > 0:
                    topic_confidence[current_topic] = last_confidence

                # End interview when coverage is sufficient (mirrors route_graph thresholds)
                all_covered = all(s == "fully_covered" for s in topic_coverage.values())
                addressed = sum(1 for s in topic_coverage.values() if s != "unaddressed")
                threshold = math.ceil(len(topic_coverage) * 3 / 4)
                has_minimum = len(topic_coverage) > 0 and addressed >= threshold
                if (all_covered or has_minimum) and turn_count >= min_turns_before_end:
                    logger.info(
                        "Coverage complete (all_covered=%s, has_minimum=%s) after %d turns — ending interview",
                        all_covered, has_minimum, turn_count,
                    )
                    conversation_history.append(human_entry)
                    self._db_enqueue_turn(turn_count * 2 - 1, "respondent", transcript, current_topic)
                    break

            # Add respondent turn to history and DB (voice_meta already in human_entry)
            conversation_history.append(human_entry)
            respondent_turn_number = turn_count * 2 - 1
            self._db_enqueue_turn(respondent_turn_number, "respondent", transcript, current_topic)
            # Enqueue voice metadata write (best-effort; non-blocking)
            if voice_meta is not None:
                self._db_queue.put_nowait({
                    "__voice_meta__": True,
                    "turn_number": respondent_turn_number,
                    "meta": voice_meta,
                })

            # --- Select next topic (now uses freshly updated coverage) ---
            current_topic = self._select_topic(topic_coverage, current_topic)

            # --- Generate interviewer utterance ---
            utterance = await self._generate_utterance(
                topic=current_topic,
                topics=self._topics,
                topic_coverage=topic_coverage,
                conversation_history=conversation_history,
                turn_count=turn_count,
                elapsed_mins=elapsed_mins,
                urgency_level=urgency_level,
                completeness_score=completeness_score,
                voice_signal=voice_signal,
            )

            if not utterance:
                await broadcaster.broadcast_agent_status(self._interview_id, "listening")
                continue

            # Speak TTS — suppress VAD during playback to avoid echo re-queuing.
            # capture_pcm16 already paces at real-time via capture_frame(10ms frames),
            # so we only need a short tail buffer — NOT an extra full-duration sleep.
            tts_audio = await synthesize_tts(utterance)
            if tts_audio:
                await broadcaster.broadcast_agent_status(self._interview_id, "speaking")
                subscriber.suppress()
                await publisher.capture_pcm16(tts_audio)
                await asyncio.sleep(0.5)   # tail buffer for last frames to reach browser
                subscriber.resume()        # drains any echo that slipped through

            await broadcaster.broadcast_agent_status(self._interview_id, "listening")
            conversation_history.append({"type": "ai", "content": utterance})
            self._db_enqueue_turn(turn_count * 2, "interviewer", utterance, current_topic)

            # --- Update urgency ---
            urgency_level = self._compute_urgency(elapsed_mins, self._time_mins, topic_coverage)

            # --- Push state to researcher WebSocket (Bug 3 fix: live dicts) ---
            snapshot = {
                "topic_coverage": topic_coverage,
                "urgency_level": urgency_level,
                "time_elapsed_mins": round(elapsed_mins, 1),
                "turn_count": turn_count,
                "current_topic": current_topic,
                "conversation_summary": self._build_summary(conversation_history),
                "completeness_score": round(completeness_score, 1),
                "last_user_response": transcript[:200],
                "last_interviewer_utterance": utterance[:200],
                "previous_topic": None,
                "topic_transition_text": "",
                "topic_confidence": dict(topic_confidence),
                "topic_turn_counts": dict(topic_turn_counts),
                "conversation_history": [
                    {
                        "type": msg["type"],
                        "content": msg["content"][:500],
                        **({"voice_meta": msg["voice_meta"]} if msg.get("voice_meta") else {}),
                    }
                    for msg in conversation_history[-50:]
                ],
                "time_allocated_mins": self._time_mins,
                "timestamp": asyncio.get_running_loop().time(),
            }
            await broadcaster.broadcast_state(self._interview_id, snapshot)

        # --- Closing ---
        await self._play_closing(publisher, topic_coverage, conversation_history)

        # Write report (always — normal end or graceful stop)
        self._conversation_history = conversation_history
        self._topic_coverage = topic_coverage
        self._report_path = self._write_report()

        elapsed = (asyncio.get_running_loop().time() - start_time) / 60.0
        await self._db_complete_interview(self._report_path, elapsed, turn_count)

        # Leave room
        await room.disconnect()
        self._running = False
        logger.info("LiveKit interview agent finished: interview=%s, turns=%d, report=%s",
                    self._interview_id, turn_count, self._report_path)

    def _select_topic(self, coverage: dict[str, str], current: str | None) -> str:
        """Select the next topic to cover using strategic selection."""
        unaddressed = [t for t in self._topics if coverage.get(t) == "unaddressed"]
        if unaddressed:
            return unaddressed[0]

        partially = [t for t in self._topics if coverage.get(t) == "partially_covered"]
        if partially:
            return partially[0]

        return current or self._topics[0]

    async def _generate_utterance(
        self,
        topic: str,
        topics: list[str],
        topic_coverage: dict[str, str],
        conversation_history: list[dict],
        turn_count: int,
        elapsed_mins: float,
        urgency_level: str,
        completeness_score: float,
        voice_signal: str = "",
    ) -> str:
        """Generate the next interviewer utterance using the LangGraph prompt system."""
        from src.prompts import get_interviewer_prompt

        window_size = 6
        recent_history = conversation_history[-(window_size * 2):]
        history_text = ""
        for i, msg in enumerate(recent_history):
            role = "Interviewer" if msg["type"] == "ai" else "Interviewee"
            history_text += f"Turn {turn_count - len(recent_history) + i * 2 + 1}: {role}: {msg['content']}\n"

        urgency_instruction = ""
        if urgency_level == "urgent":
            urgency_instruction = ("\n\nTIME CONSTRAINT: You are running very low on time. "
                                   "Focus on the most important remaining topics. Be concise.")
        elif urgency_level == "caution":
            urgency_instruction = ("\n\nYou are approaching your time limit. "
                                   "Prioritize topics that are not yet covered.")

        if voice_signal:
            urgency_instruction += f"\n\n{voice_signal}"

        prompt = get_interviewer_prompt(
            topics=topics,
            topic_coverage=topic_coverage,
            conversation_history=history_text,
            current_topic=topic,
            urgency_instruction=urgency_instruction,
        )

        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=os.environ.get("LM_STUDIO_MODEL", os.environ.get("LLM_MODEL", "gpt-4o-mini")),
                openai_api_base=os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234/v1"),
                openai_api_key=os.environ.get("LM_STUDIO_API_KEY", "not-needed"),
                temperature=0.7,
                max_tokens=300,
            )

            result = await asyncio.to_thread(llm.invoke, prompt)
            utterance = result.content if isinstance(result.content, str) else str(result.content)
            return utterance.strip().strip('"').strip()

        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            return f"Let's move on to the next topic: {topic}"

    async def _evaluate_response(
        self,
        topic: str,
        response: str,
        coverage: dict[str, str],
        completeness_score: float,
    ) -> tuple[dict[str, str], float, float]:
        """Evaluate the respondent's answer and update topic coverage.

        Returns (coverage_updates, completeness_score, confidence_0_to_100).
        confidence is 0.0 when the LLM is unavailable or parsing fails.
        """
        coverage_updates: dict[str, str] = {}
        last_confidence: float = 0.0

        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.output_parsers import JsonOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from pydantic import BaseModel, Field

            class CoverageUpdate(BaseModel):
                topic: str = Field(description="The topic being evaluated")
                coverage_status: str = Field(description="fully_covered, partially_covered, or unaddressed")
                confidence: float = Field(description="Confidence score 0-100")

            parser = JsonOutputParser(pydantic_object=CoverageUpdate)

            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are an evaluator for a market research interview.
Given the topic and the respondent's answer, determine if the topic has been covered.

Scoring:
- fully_covered: The respondent provided substantive, detailed information about the topic
- partially_covered: The respondent gave a brief or indirect answer about the topic
- unaddressed: The respondent did not address the topic at all

Respond in JSON with keys: topic, coverage_status, confidence.

Topic: {topic}
Response: {response}

{format_instructions}"""),
            ]).partial(format_instructions=parser.get_format_instructions())

            llm = ChatOpenAI(
                model=os.environ.get("LM_STUDIO_MODEL", os.environ.get("LLM_MODEL", "gpt-4o-mini")),
                openai_api_base=os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234/v1"),
                openai_api_key=os.environ.get("LM_STUDIO_API_KEY", "not-needed"),
                temperature=0.3,
            )

            result = await asyncio.to_thread(
                llm.invoke,
                prompt.format_messages(topic=topic, response=response),
            )
            parsed = parser.parse(result.content)

            coverage_updates[parsed["topic"]] = parsed["coverage_status"]
            last_confidence = float(min(100.0, max(0.0, parsed.get("confidence", 0.0))))
            completeness_score = last_confidence

        except Exception as e:
            logger.debug("LLM evaluation failed, falling back: %s", e)

        return coverage_updates, completeness_score, last_confidence

    def _compute_urgency(self, elapsed: float, allocated: float, coverage: dict[str, str]) -> str:
        """Compute urgency level based on time remaining and coverage."""
        ratio = elapsed / allocated if allocated > 0 else 0
        coverage_rate = sum(1 for s in coverage.values() if s in ("fully_covered", "partially_covered")) / max(len(coverage), 1)

        if ratio > 0.95 or coverage_rate >= 0.75:
            return "wrap-up"
        elif ratio > 0.80:
            return "urgent"
        elif ratio > 0.60:
            return "caution"
        return "normal"

    def _build_summary(self, history: list[dict]) -> str:
        """Build a brief summary of the conversation so far."""
        recent = history[-10:]
        human_turns = [m["content"] for m in recent if m["type"] == "human"]
        if not human_turns:
            return ""
        return " ".join(human_turns[-3:])[:300]

    async def _play_closing(
        self,
        publisher: InterviewAudioPublisher,
        coverage: dict[str, str],
        history: list[dict],
    ) -> None:
        """Play a closing statement and signal interview completion."""
        covered = [t for t, s in coverage.items() if s == "fully_covered"]
        partially = [t for t, s in coverage.items() if s == "partially_covered"]
        uncovered = [t for t, s in coverage.items() if s == "unaddressed"]

        closing = "Thank you for your time and valuable insights today. "
        if covered:
            closing += f"We covered {', '.join(covered)}. "
        if partially:
            closing += f"We had some discussion of {', '.join(partially)}. "
        if uncovered:
            closing += f"We didn't have time to explore {', '.join(uncovered)}, but that's okay. "
        closing += "Your perspective was incredibly helpful. Have a great day."

        tts_audio = await synthesize_tts(closing)
        if tts_audio:
            await publisher.capture_pcm16(tts_audio)
            await asyncio.sleep(0.5)  # tail buffer — capture_pcm16 already real-time paced

        # Push final state
        snapshot = {
            "topic_coverage": coverage,
            "urgency_level": "wrap-up",
            "time_elapsed_mins": 0.0,
            "turn_count": 0,
            "current_topic": None,
            "conversation_summary": "",
            "completeness_score": 0.0,
            "last_user_response": None,
            "last_interviewer_utterance": closing[:200],
            "previous_topic": None,
            "topic_transition_text": None,
            "topic_confidence": {},
            "topic_turn_counts": {},
            "conversation_history": [
                {
                    "type": msg["type"],
                    "content": msg["content"][:500],
                    **({"voice_meta": msg["voice_meta"]} if msg.get("voice_meta") else {}),
                }
                for msg in history[-50:]
            ],
            "time_allocated_mins": self._time_mins,
            "timestamp": asyncio.get_running_loop().time(),
        }
        await broadcaster.broadcast_state(self._interview_id, snapshot)


# ---------------------------------------------------------------------------
# Helper: start a LiveKit interview from the API layer
# ---------------------------------------------------------------------------

_running_livekit_agents: dict[str, LiveKitInterviewAgent] = {}


async def start_livekit_interview(
    interview_id: str,
    topics: list[str],
    time_mins: float = 10.0,
    url: str = "",
    token: str = "",
    room_name: str = "",
    raw_id: str = "",
) -> LiveKitInterviewAgent:
    """Start a LiveKit-based interview as a background task."""
    agent = LiveKitInterviewAgent(
        interview_id=interview_id,
        topics=topics,
        time_mins=time_mins,
        url=url,
        token=token,
        room_name=room_name,
        raw_id=raw_id,
    )
    _running_livekit_agents[interview_id] = agent
    await agent.start()
    return agent


async def stop_livekit_interview(interview_id: str) -> bool:
    """Stop a running LiveKit interview agent."""
    agent = _running_livekit_agents.pop(interview_id, None)
    if agent:
        await agent.stop()
        return True
    return False
