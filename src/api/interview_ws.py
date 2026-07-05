"""
Interview WebSocket endpoint for the web respondent flow (Phase 36).

Provides a single WebSocket connection per interview that handles:
- TTS audio streaming to the browser (AI speaks)
- Mic audio capture from the browser (respondent answers)
- Interview state updates via the state callback

Message protocol:
    Server → Client:
        {"type": "tts_audio", "data": "<base64>"}  — TTS audio chunk
        {"type": "state", "data": <snapshot>}        — Interview state update
        {"type": "ready"}                            — Ready to receive audio
        {"type": "error", "message": "..."}          — Error

    Client → Server:
        {"type": "audio_frame", "data": "<base64>"}  — Mic audio chunk
        {"type": "tts_playback_done"}                — TTS playback finished
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import struct
import tempfile
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src import logger
from src.schema import InterviewState

router = APIRouter()


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, num_channels: int = 1, sample_width: int = 2) -> bytes:
    """Wrap raw PCM bytes in a WAV container the browser can decode.

    Kokoro TTS returns raw int16 PCM. The browser's AudioContext.decodeAudioData
    requires a container format (WAV/MP3). This function produces a minimal
    valid WAV file with no compression (PCM / PCM16).
    """
    buf = io.BytesIO()

    num_samples = len(pcm_bytes) // sample_width
    data_size = len(pcm_bytes)
    byte_rate = sample_rate * num_channels * sample_width
    block_align = num_channels * sample_width
    chunk_size = 36 + data_size
    bits_per_sample = sample_width * 8

    # RIFF header
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", chunk_size))
    # Format
    buf.write(b"WAVE")
    # fmt sub-chunk
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))  # fmt chunk size
    buf.write(struct.pack("<H", 1))  # PCM (uncompressed)
    buf.write(struct.pack("<H", num_channels))
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", byte_rate))
    buf.write(struct.pack("<H", block_align))
    buf.write(struct.pack("<H", bits_per_sample))
    # data sub-chunk
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm_bytes)

    return buf.getvalue()


def _resample_48k_to_16k(raw_bytes: bytes) -> bytes:
    """Downsample 48kHz stereo/mono float32 audio to 16kHz mono 16-bit PCM.

    Whisper expects 16kHz mono 16-bit signed little-endian PCM.
    The browser captures at 48kHz (float32 in [-1, 1]).
    """
    floats = np.frombuffer(raw_bytes, dtype=np.float32)
    if len(floats) == 0:
        return b""
    int16_data = np.clip(floats, -1.0, 1.0) * 32767
    int16_data = int16_data.astype(np.int16)
    int16_data = int16_data[::3]
    return int16_data.tobytes("C")


async def _get_stt_function():
    """Create an STT function compatible with WebVoiceInterface.

    The browser sends 48kHz mono float32 PCM via WebSocket.
    whisper-cli needs a proper audio file with headers. We convert
    via ffmpeg to WAV (16kHz mono int16) and pipe the WAV bytes
    to whisper-cli via a temp file.
    """
    whisper_bin = os.environ.get("WHISPER_BIN", "whisper")
    whisper_model = os.environ.get("WHISPER_MODEL", "base")

    if not whisper_bin:
        logger.warning("No STT backend available — web interview will not transcribe audio")
        return None

    async def stt_fn(audio_bytes: bytes) -> str:
        if not audio_bytes:
            return ""
        tmp_wav = None
        try:
            # Step 1: Convert 48kHz float32 → 16kHz mono WAV via ffmpeg
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_f:
                tmp_wav = wav_f.name

            proc_conv = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y",
                # Input: 48kHz mono float32 (from browser ScriptProcessorNode)
                "-f", "f32le", "-ar", "48000", "-ac", "1",
                "-i", "pipe:0",
                # Output: 16kHz mono WAV (whisper-cli native format)
                "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
                tmp_wav,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            conv_stdout, conv_stderr = await asyncio.wait_for(proc_conv.communicate(audio_bytes), timeout=30.0)
            if proc_conv.returncode != 0:
                err = conv_stderr.decode("utf-8", errors="replace").strip() if conv_stderr else "(no stderr)"
                logger.warning("ffmpeg resample failed (rc=%d): %s", proc_conv.returncode, err[:300])
                return ""

            wav_size = os.path.getsize(tmp_wav)
            logger.info("[STT] WAV converted: %d bytes", wav_size)

            # Step 2: Pipe WAV file to whisper-cli
            # whisper-cli 1.9.1: -otxt writes transcript to stdout, -of writes to file
            # -ofmt is NOT a valid flag — causes error and help text output
            proc_whisper = await asyncio.create_subprocess_exec(
                whisper_bin,
                "-m", whisper_model,
                "-f", tmp_wav,
                "-otxt",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc_whisper.communicate(), timeout=60.0)
            except asyncio.TimeoutError:
                proc_whisper.terminate()
                logger.warning("STT subprocess timed out")
                return ""

            text = stdout.decode("utf-8").strip()
            # Strip timestamps from output (whisper-cli outputs "[HH:MM:SS.mmm --> HH:MM:SS.mmm]" format)
            text = re.sub(r'\[\d+:\d+:\d+\.\d+\s*-->\s*\d+:\d+:\d+\.\d+\]\s*', '', text).strip()
            if not text:
                err = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
                if err:
                    logger.info("whisper-cli stderr: %s", err[:500])
                else:
                    logger.info("[STT] whisper-cli returned empty text for %d-byte WAV", wav_size)
            return text
        except Exception as e:
            logger.warning("STT conversion/transcription failed: %s", e, exc_info=True)
            return ""
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass

    return stt_fn


def _get_tts_function():
    """Create a TTS function compatible with WebVoiceInterface.

    Returns WAV bytes so the browser's AudioContext.decodeAudioData can
    decode them directly. Tries aivoice_engine first, then falls back
    to macOS ``say`` + ``ffmpeg``.
    """
    tts_helper = None
    tts_venv_python = None
    try:
        from aivoice_engine.config import TTS_HELPER, TTS_VENV_PYTHON
        tts_helper = TTS_HELPER
        tts_venv_python = TTS_VENV_PYTHON
    except ImportError:
        pass

    if tts_helper:
        # aivoice_engine path — runs tts_helper subprocess
        # Resolve to absolute path in case tts_helper is relative
        tts_helper_abs = os.path.abspath(tts_helper)
        venv_python_abs = os.path.abspath(tts_venv_python) if tts_venv_python else None
        logger.info("[TTS] aivoice_engine path: helper=%s python=%s", tts_helper_abs, venv_python_abs)

        async def _run_tts_helper(text: str) -> bytes:
            cmd = [venv_python_abs or "python3", tts_helper_abs, "--text", text]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
            except asyncio.TimeoutError:
                proc.terminate()
                logger.warning("TTS subprocess timed out for text: %s", text[:80])
                return b""
            if proc.returncode != 0:
                err = stderr.decode("utf-8", errors="replace").strip() if stderr else "(no stderr)"
                logger.warning("TTS helper exited code=%d stderr=%s", proc.returncode, err[:500])
                return b""
            return stdout

        async def tts_fn(text: str) -> bytes:
            try:
                raw = await _run_tts_helper(text)
                if not raw:
                    logger.warning("TTS helper returned empty output for: %s", text[:80])
                    return b""
                # tts_helper already returns WAV — detect and pass through
                if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
                    return raw
                # tts_helper returns float32 PCM — convert to int16 for WAV wrapper
                float_samples = np.frombuffer(raw, dtype=np.float32)
                int16_samples = np.clip(float_samples, -1.0, 1.0) * 32767
                int16_samples = int16_samples.astype(np.int16)
                return _pcm_to_wav(int16_samples.tobytes())
            except Exception as e:
                logger.warning("TTS subprocess failed: %s", e, exc_info=True)
                return b""

        return tts_fn

    # Fallback: macOS ``say`` → AIFF → ``ffmpeg`` → WAV
    logger.info("aivoice_engine not available — using macOS say + ffmpeg for TTS")

    async def tts_fn(text: str) -> bytes:
        try:
            # Generate AIFF via macOS say
            with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as aiff_f:
                aiff_path = aiff_f.name
            proc = await asyncio.create_subprocess_exec(
                "say", "-o", aiff_path, "-v", "Samantha", text,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, say_stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)

            if proc.returncode != 0:
                err = say_stderr.decode("utf-8", errors="replace").strip() if say_stderr else "(no stderr)"
                logger.warning("macOS say failed (rc=%d): %s | text=%s", proc.returncode, err[:300], text[:80])
                return b""

            # Convert AIFF → WAV via ffmpeg
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_f:
                wav_path = wav_f.name
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-i", aiff_path, "-ac", "1", "-ar", "24000",
                "-f", "wav", wav_path, "-y",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, ffmpeg_stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)

            if proc.returncode != 0:
                err = ffmpeg_stderr.decode("utf-8", errors="replace").strip() if ffmpeg_stderr else "(no stderr)"
                logger.warning("ffmpeg conversion failed (rc=%d): %s | text=%s", proc.returncode, err[:300], text[:80])
                return b""

            with open(wav_path, "rb") as f:
                wav_bytes = f.read()

            os.unlink(aiff_path)
            os.unlink(wav_path)
            return wav_bytes
        except Exception as e:
            logger.warning("TTS fallback failed: %s", e, exc_info=True)
            return b""

    return tts_fn


@router.websocket("/ws/interview/{interview_id}")
async def interview_ws(interview_id: str, ws: WebSocket) -> None:
    """Interview WebSocket endpoint for the web respondent flow.

    Runs the interview loop with a queue-based voice interface, bridging
    audio between the browser and the backend STT/TTS pipeline.
    """
    await ws.accept()
    logger.info("[WS] connected: %s", interview_id)

    # Notify client that the connection is ready; wait for explicit "start"
    msg_connected = json.dumps({"type": "connected"})
    await ws.send_text(msg_connected)
    logger.info("[WS] SENT connected to: %s", interview_id)

    # Wait for the client to signal it's ready to begin (audio devices selected, etc.)
    try:
        while True:
            logger.info("[WS] WAITING for message from: %s", interview_id)
            message = await asyncio.wait_for(ws.receive(), timeout=300.0)
            # ASGI event: {"type": "websocket.receive", "text": "..."} or {"type": "websocket.disconnect"}
            if message.get("type") == "websocket.disconnect":
                logger.info("[WS] Client disconnected before start: %s", interview_id)
                return
            if "text" not in message:
                logger.info("[WS] Skipping non-text message from: %s", interview_id)
                continue
            try:
                data = json.loads(message["text"])
            except json.JSONDecodeError as e:
                logger.warning("[WS] JSON parse error: %s | raw=%s from: %s", e, message.get("text", "")[:200], interview_id)
                continue
            logger.info("[WS] PARSED data=%s from: %s", data.get("type"), interview_id)
            if data.get("type") == "start":
                logger.info("[WS] Interview start signal received: %s", interview_id)
                break
            elif data.get("type") in ("tts_playback_done", "audio_frame"):
                # Ignore stray messages before start
                logger.info("[WS] Ignoring pre-start %s from: %s", data.get("type"), interview_id)
                continue
            else:
                logger.warning("[WS] Unexpected message before start: %s from: %s", data.get("type"), interview_id)
    except asyncio.TimeoutError:
        logger.warning("No start signal within 300s, closing: %s", interview_id)
        return

    # Create queues for audio exchange
    audio_input_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=10)  # Bounded to prevent flooding
    audio_output_queue: asyncio.Queue[bytes] = asyncio.Queue()
    tts_playback_done = asyncio.Event()

    from src.voice_interface import WebVoiceInterface, set_voice_interface

    # Create STT and TTS functions
    stt_func = await _get_stt_function()
    tts_func = _get_tts_function()

    # Create and register the web voice interface
    async def on_tts_played() -> None:
        tts_playback_done.set()

    web_voice = WebVoiceInterface(
        audio_input_queue=audio_input_queue,
        audio_output_queue=audio_output_queue,
        on_tts_played=on_tts_played,
    )
    if stt_func:
        web_voice.set_stt(stt_func)
    if tts_func:
        web_voice.set_tts(tts_func)

    set_voice_interface(web_voice)

    # State callback for broadcasting state updates over this WebSocket
    from src.api.websocket import _state_to_snapshot

    async def state_callback(node: str, state: InterviewState) -> None:
        snapshot = _state_to_snapshot(state)
        try:
            await ws.send_text(json.dumps({"type": "state", "data": snapshot}))
        except Exception:
            pass

    # Interview configuration
    topics = os.environ.get("DEFAULT_TOPICS", "market entry strategy,pricing sensitivity,brand perception")
    topics_list = [t.strip() for t in topics.split(",") if t.strip()]
    time_mins = float(os.environ.get("DEFAULT_TIME_MINS", "10"))
    thread_id = f"web_interview_{interview_id}_{int(time.time())}"

    # Run the interview in a background task (now that client is ready)
    from src.graph import run_interview_async

    logger.info("[WS] Creating interview task: topics=%s time_mins=%s thread_id=%s", topics_list, time_mins, thread_id)
    try:
        interview_task = asyncio.create_task(
            run_interview_async(
                topics=topics_list,
                time_mins=time_mins,
                thread_id=thread_id,
                state_callback=state_callback,
            )
        )
        logger.info("[WS] Interview task created: %s", interview_id)
    except Exception as e:
        logger.error("[WS] Failed to create interview task: %s", e, exc_info=True)
        await ws.send_text(json.dumps({"type": "error", "message": f"Failed to start interview: {e}"}))
        return

    try:
        # Signal the client that the interview is ready to receive audio
        msg_ready = json.dumps({"type": "ready"})
        await ws.send_text(msg_ready)
        logger.info("[WS] SENT ready to: %s", interview_id)

        # Main message loop — bridges WebSocket ↔ interview audio
        # The frontend sends ALL messages as JSON text:
        #   {"type": "audio_frame", "data": "<base64>"}  — mic audio
        #   {"type": "tts_playback_done"}                 — TTS playback finished
        #
        # The interview loop alternates: speak_async() → listen_and_transcribe_async()
        #
        # Flow per turn:
        #   1. AI speaks → TTS audio appears in output_queue
        #   2. Handler sends TTS audio → browser plays → sends "tts_playback_done"
        #   3. AI listens → waits for audio in input_queue
        #   4. Handler receives mic audio → puts in input_queue
        #   5. Repeat

        expect_tts = True  # Start expecting TTS (AI speaks first)

        while True:
            logger.info("[WS] loop expect_tts=%d queue_empty=%d task_done=%d | %s",
                        expect_tts, audio_output_queue.empty(), interview_task.done(), interview_id)

            # --- TTS phase: AI is speaking, we send TTS audio to browser ---
            if expect_tts:
                if interview_task.done():
                    logger.info("[WS] interview_task done, breaking | %s", interview_id)
                    break

                # Directly wait for TTS audio from the output queue.
                # asyncio.Queue.get() properly yields to the event loop,
                # allowing the websockets protocol task to process ping/pong.
                # 10s timeout catches stuck interview tasks (e.g. LLM hanging).
                try:
                    tts_audio = await asyncio.wait_for(audio_output_queue.get(), timeout=10.0)
                except asyncio.TimeoutError:
                    logger.warning("[WS] TTS timeout after 10s — interview may be stuck | %s", interview_id)
                    if interview_task.done():
                        logger.info("[WS] interview_task done after TTS timeout, breaking | %s", interview_id)
                        break
                    continue
                logger.info("[WS] GOT tts_audio %d bytes, sending | %s", len(tts_audio), interview_id)
                b64 = base64.b64encode(tts_audio).decode("ascii")
                await ws.send_text(json.dumps({"type": "tts_audio", "data": b64}))
                logger.info("[WS] SENT tts_audio to | %s", interview_id)

                # Wait for browser to confirm playback done
                tts_playback_done.clear()
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=60.0)
                    if message.get("type") == "websocket.disconnect":
                        break
                    if "text" in message:
                        data = json.loads(message["text"])
                        logger.info("[WS] PARSED during tts_wait type=%s | %s", data.get("type"), interview_id)
                        if data.get("type") == "tts_playback_done":
                            logger.info("[WS] tts_playback_done received | %s", interview_id)
                            tts_playback_done.set()
                        # Ignore audio_frame messages during this phase
                except asyncio.TimeoutError:
                    logger.info("[WS] timeout waiting for tts_playback_done | %s", interview_id)
                    pass

                # Now interview loop will call listen_and_transcribe_async()
                # which blocks on audio_input_queue
                expect_tts = False

            else:
                # --- Listen phase: AI is waiting for respondent's answer ---
                # Buffer audio frames with practical endpointing.
                #
                # The browser sends audio frames continuously (~80ms apart).
                # Each frame: 4096 samples at 48kHz = 16384 bytes (float32).
                # Whisper expects 16kHz mono, so 48kHz audio is 3x oversampled.
                # 200KB cap = ~1.1s of audio — too short for Whisper.
                #
                # Strategy:
                #   - Buffer frames instead of sending each one individually
                #   - Flush when 1.5s of silence detected (natural speech pause)
                #   - Hard cap at 600KB (~3.3s at 48kHz) to prevent runaway buffers
                #   - 15s hard timeout as ultimate safety net
                audio_buffer = bytearray()
                last_frame_time = 0.0
                FLUSH_SILENCE_SECS = 1.5    # silence gap → flush utterance
                MAX_BUFFER_BYTES = 600 * 1024  # ~600KB hard cap (~3.3s at 48kHz)

                listen_start = time.monotonic()
                logger.info("[WS] WAITING for mic audio | %s", interview_id)

                while True:
                    # Safety checks
                    elapsed_total = time.monotonic() - listen_start
                    if elapsed_total >= 10.0:
                        logger.info("[WS] listen phase hard timeout (%.0fs) | %s",
                                    10.0, interview_id)
                        if len(audio_buffer) > 0:
                            logger.info("[WS] FLUSH on hard timeout %d bytes | %s",
                                        len(audio_buffer), interview_id)
                            await audio_input_queue.put(bytes(audio_buffer))
                        break
                    if len(audio_buffer) >= MAX_BUFFER_BYTES:
                        logger.info("[WS] FLUSH on buffer cap %d bytes | %s",
                                    len(audio_buffer), interview_id)
                        await audio_input_queue.put(bytes(audio_buffer))
                        audio_buffer.clear()
                        break

                    # Wait for next WebSocket message (0.15s for responsive silence detection)
                    try:
                        message = await asyncio.wait_for(ws.receive(), timeout=0.15)
                    except asyncio.TimeoutError:
                        # No message — check if silence gap detected
                        if last_frame_time > 0:
                            silence_secs = time.monotonic() - last_frame_time
                            if silence_secs >= FLUSH_SILENCE_SECS:
                                if len(audio_buffer) > 0:
                                    logger.info("[WS] FLUSH buffer %d bytes after %.1fs silence | %s",
                                                len(audio_buffer), silence_secs, interview_id)
                                    await audio_input_queue.put(bytes(audio_buffer))
                                audio_buffer.clear()
                                last_frame_time = 0.0
                                expect_tts = True  # Signal outer loop: utterance ready, switch to TTS
                                break
                        continue

                    if message.get("type") == "websocket.disconnect":
                        break
                    if "text" in message:
                        data = json.loads(message["text"])
                        frame_type = data.get("type")
                        logger.info("[WS] PARSED mic phase type=%s data_len=%d | %s",
                                    frame_type, len(data.get("data", "")), interview_id)
                        if frame_type == "audio_frame":
                            audio_bytes = base64.b64decode(data["data"])
                            audio_buffer.extend(audio_bytes)
                            last_frame_time = time.monotonic()
                            logger.info("[WS] buffered audio_frame %d bytes (total: %d) | %s",
                                        len(audio_bytes), len(audio_buffer), interview_id)
                        elif frame_type == "tts_playback_done":
                            logger.info("[WS] stray tts_playback_done in listen phase | %s", interview_id)
                    elif "bytes" in message:
                        audio_buffer.extend(message["bytes"])
                        last_frame_time = time.monotonic()
                        logger.info("[WS] buffered binary audio %d bytes (total: %d) | %s",
                                    len(message["bytes"]), len(audio_buffer), interview_id)

                    # Check if interview ended while buffering
                    if interview_task.done():
                        break

    finally:
        # Clean up
        interview_task.cancel()
        try:
            await interview_task
        except asyncio.CancelledError:
            pass
        try:
            await web_voice.aclose()
        except Exception:
            pass
        logger.info("Interview WebSocket disconnected: %s", interview_id)
