"""
Voice interface abstraction: mock (terminal), real (aivoice_engine), or LiveKit.

Switch between modes via the VOICE_MODE environment variable:
    VOICE_MODE=mock   (default — uses print/input for testing)
    VOICE_MODE=real   (uses aivoice_engine with Whisper + Kokoro, local audio)
    VOICE_MODE=livekit (uses LiveKit Agent with Silero VAD, requires LiveKit server)

Install aivoice_engine:  pip install /Users/federicobaguear/AIVoice
Assets:   models/, tts_venv/, tts_helper.py copied to project root.
Config:   .env file with WHISPER_BIN, WHISPER_MODEL, TTS_VENV_PYTHON, TTS_HELPER.
LiveKit:  .env file with LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET.
"""

from __future__ import annotations

import abc
import asyncio
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

from src import logger

import numpy as np
import sounddevice as sd


# ---------------------------------------------------------------------------
# VAD Configuration (Phase 16a)
# ---------------------------------------------------------------------------

@dataclass
class VADConfig:
    """Centralized VAD parameters for AIVoiceInterface.

    All values resolve from environment variables with sensible defaults.
    Use :func:`load_vad_config` to create an instance from the current env.
    """

    noise_margin: float = 2.0
    """Legacy: speech detection threshold = noise_floor × noise_margin.
    Deprecated — speech_threshold is used instead. Kept for backward compat."""
    speech_threshold: float = 0.01
    """Fixed absolute speech detection threshold (RMS).
    Normal speech RMS is ~0.05-0.3, room noise is typically < 0.01.
    0.01 reliably catches speech while staying above typical ambient noise floors.
    Increase in noisy environments; decrease for very soft speakers."""
    silence_timeout: float = 3.0
    """Seconds of silence before recording stops."""
    max_recording_secs: float = 60.0
    """Maximum recording duration in seconds."""
    max_speech_segment_secs: float = 45.0
    """Maximum duration of a single speech segment before forcing stop.

    Prevents infinite recording when background noise keeps RMS above the
    speech threshold and the silence counter never reaches silence_timeout.
    Default 45s covers ~600 words at normal speaking pace.
    """
    pre_roll: float = 0.5
    """Seconds of audio buffered before speech starts."""
    post_roll: float = 0.5
    """Seconds of audio buffered after silence before stopping."""
    adaptive_window: float = 5.0
    """Seconds between adaptive noise floor re-estimation (legacy)."""
    hysteresis_multiplier: float = 1.5
    """Multiplier above speech_threshold required to reset silence counter."""
    noise_window: float = 2.0
    """Seconds for initial noise floor estimation (legacy)."""
    chunk_size: int = 1024
    """Audio chunk size in samples (used for silence_threshold calculation)."""
    calibrated: bool = False
    """True if this threshold was derived from per-user calibration (Phase 27)."""


_ENV_MAP: dict[str, tuple[str, str]] = {
    "noise_margin": ("VOICE_NOISE_MARGIN", "2.0"),
    "speech_threshold": ("VOICE_SPEECH_THRESHOLD", "0.01"),
    "silence_timeout": ("VOICE_SILENCE_TIMEOUT", "3.0"),
    "max_recording_secs": ("VOICE_MAX_RECORDING_SECS", "60"),
    "pre_roll": ("VOICE_VAD_PRE_ROLL", "0.5"),
    "post_roll": ("VOICE_VAD_POST_ROLL", "0.5"),
    "adaptive_window": ("VOICE_VAD_ADAPTIVE_WINDOW", "5.0"),
    "hysteresis_multiplier": ("VOICE_VAD_HYSTERESIS_MULTIPLIER", "1.5"),
    "noise_window": ("VOICE_VAD_NOISE_WINDOW", "2.0"),
}


def load_vad_config() -> VADConfig:
    """Resolve VADConfig from environment variables.

    Each field is read from a ``VOICE_VAD_*`` or legacy ``VOICE_*`` env var.
    Falls back to the defaults defined in :class:`VADConfig`.
    """
    kwargs: dict[str, float] = {}
    for attr, (env_var, default) in _ENV_MAP.items():
        raw = os.environ.get(env_var, default)
        try:
            kwargs[attr] = float(raw)
        except ValueError:
            kwargs[attr] = float(default)
    return VADConfig(**kwargs)


class VoiceInterface(abc.ABC):
    """Abstract base class for voice I/O operations."""

    # Phase 25: voice-first stop commands
    _STOP_COMMANDS = frozenset({
        "stop interview",
        "end interview",
        "end session",
        "that's all",
        "that is all",
        "done",
        "stop",
        "finish",
        "end",
    })
    _CONFIRMATION_RESPONSES = frozenset({
        "yes", "yeah", "yep", "sure", "confirm", "ok", "okay",
    })
    _CONTINUE_RESPONSES = frozenset({
        "continue", "no", "nah", "nope", "keep going", "not yet",
    })

    def _is_stop_command(self, text: str) -> bool:
        """Check if the transcript matches a voice stop command (Phase 25)."""
        normalized = text.strip().lower()
        # Direct match
        if normalized in self._STOP_COMMANDS:
            return True
        # Substring match only for multi-word commands (e.g. "stop interview")
        # Single-word commands like "stop" and "done" require exact match
        # to avoid false positives (e.g. "depends" matching "stop").
        for cmd in self._STOP_COMMANDS:
            if " " in cmd and cmd in normalized:
                return True
        return False

    def _is_confirmation_response(self, text: str) -> bool:
        """Check if the transcript confirms ending the interview."""
        normalized = text.strip().lower()
        return normalized in self._CONFIRMATION_RESPONSES

    def _is_continue_response(self, text: str) -> bool:
        """Check if the transcript means to continue the interview."""
        normalized = text.strip().lower()
        return normalized in self._CONTINUE_RESPONSES

    @abc.abstractmethod
    def speak(self, text: str) -> None:
        """Synthesize and play audio for the given text."""

    @abc.abstractmethod
    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        """Record microphone input and return the transcribed text.

        Blocks until speech is captured or timeout is reached.
        Returns an empty string if no speech was captured.
        """

    async def speak_async(self, text: str) -> None:
        """Async version of speak(). Default delegates to sync version."""

        async def _run() -> None:
            await asyncio.to_thread(self.speak, text)

        await _run()

    async def listen_and_transcribe_async(self, timeout_secs: int = 30) -> str:

        async def _run() -> str:
            return await asyncio.to_thread(self.listen_and_transcribe, timeout_secs)

        return await _run()

    async def stop(self) -> None:
        """Interrupt and stop any ongoing speech or recording.

        Used by the stop/quit flow to immediately halt TTS playback
        and abort an active recording session.
        """
        pass

    async def aclose(self) -> None:
        """Clean up resources. Default is a no-op."""
        pass

    def calibrate(self) -> float | None:
        """Calibrate speech detection threshold for the current user (Phase 27).

        Default is a no-op (mock and LiveKit do not need calibration).
        Returns the calibrated threshold on success, or None if skipped.
        """
        pass


class MockVoiceInterface(VoiceInterface):
    """Terminal-based mock: speaks via print, listens via input().

    For testing, set ``_mock_response`` to a string or list of strings
    to bypass the interactive ``input()`` call.
    """

    # Class-level override for non-interactive testing
    _mock_response: str | list[str] | None = None

    def speak(self, text: str) -> None:
        print("\n" + "=" * 60)
        print(f"[AI] {text}")
        print("=" * 60 + "\n")
        sys.stdout.flush()

    async def speak_async(self, text: str) -> None:
        """Async mock: just print (no actual audio I/O)."""
        self.speak(text)

    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        # Non-interactive mode: return pre-programmed response(s)
        if type(self)._mock_response is not None:
            resp = type(self)._mock_response
            if isinstance(resp, list):
                if not hasattr(self, "_mock_idx"):
                    self._mock_idx = 0
                if self._mock_idx < len(resp):
                    result = resp[self._mock_idx]
                    self._mock_idx += 1
                    return result
                return ""
            return resp
        print(f"\n[🎤 Listening — type 'quit' to exit]")
        try:
            response = input("[STT] Your response: ")
        except EOFError:
            response = ""
        return response.strip()

    async def listen_and_transcribe_async(self, timeout_secs: int = 30) -> str:
        """Async mock: just calls the sync version."""
        return self.listen_and_transcribe(timeout_secs)

    async def stop(self) -> None:
        """Mock: no-op, nothing to stop."""
        print("[Stop] No active speech or recording to stop.")

    # Phase 11: mock has no audio duration
    _last_response_duration_secs: float = 0.0

    async def aclose(self) -> None:
        """Mock has no resources to clean up."""
        pass

    def calibrate(self) -> float | None:
        """Mock: no-op, calibration only applies to real audio."""
        return None


class AIVoiceInterface(VoiceInterface):
    """Real voice interface using aivoice_engine.

    Uses aivoice_engine components:
    - KokoroMLXTTS for TTS (async synthesis via _synthesize_to_pcm)
    - WhisperCppSTT for STT (VAD-segmented audio, language-aware voice switching)
    - sounddevice for microphone recording and audio playback

    Auto-detects audio input/output devices (earpods, built-in mic, etc.).
    Prints visual indicators: [▶ Playing], [🎤 Recording], [STT] transcribed text.
    VAD parameters are tuned for 24 kHz mono audio.
    Paths are resolved via aivoice_engine.config which checks env vars first,
    then falls back to defaults relative to the package directory.
    """

    # ── Audio constants ───────────────────────────────────────────────
    _SAMPLE_RATE = 24000
    _CHANNELS = 1

    # ── Audio device keywords ─────────────────────────────────────────
    _OUTPUT_KEYWORDS = ("airpod", "earpod", "iphone", "headphone", "earbud", "airpods")
    _INPUT_KEYWORDS = ("airpod", "earpod", "iphone", "macbook", "microphone", "integrated", "built-in")

    def __init__(self) -> None:
        try:
            from aivoice_engine.config import (
                TTS_HELPER,
                TTS_VENV_PYTHON,
                VOICE_MAP,
                WHISPER_BIN,
                WHISPER_MODEL,
            )
            from aivoice_engine.tts import KokoroMLXTTS

            self._tts = KokoroMLXTTS()
            self._tts_venv_python = TTS_VENV_PYTHON
            self._tts_helper = TTS_HELPER
            self._voice_map = VOICE_MAP
            self._whisper_bin = WHISPER_BIN
            self._whisper_model = WHISPER_MODEL
            self._current_voice = "af_heart"
            self._use_subprocess_stt = False
        except ImportError:
            print(
                "\n[Warning] aivoice_engine not fully available (missing livekit/soundfile). "
                "Falling back to whisper-cli subprocess for STT, mock for TTS. "
                "For full features, run with: .venv/bin/python3 -m src.main --voice real\n"
            )
            self._tts = None
            self._tts_venv_python = None
            self._tts_helper = None
            self._voice_map = {}
            self._whisper_bin = "/opt/homebrew/bin/whisper-cli"
            self._whisper_model = "models/small.bin"
            self._current_voice = "af_heart"
            self._use_subprocess_stt = True

        # ── VAD configuration (Phase 16a — consolidated) ──
        self._vad_config = load_vad_config()

        # Backward-compat aliases (legacy code may reference these)
        self._VAD_NOISE_MARGIN = self._vad_config.noise_margin
        self._VAD_SILENCE_TIMEOUT = self._vad_config.silence_timeout
        self._VAD_MAX_RECORDING_SECS = self._vad_config.max_recording_secs
        self._VAD_PRE_ROLL = self._vad_config.pre_roll
        self._VAD_POST_ROLL = self._vad_config.post_roll
        self._VAD_ADAPTIVE_WINDOW = self._vad_config.adaptive_window
        self._VAD_CHUNK = self._vad_config.chunk_size
        self._VAD_NOISE_WINDOW = self._vad_config.noise_window

        # ── Stop/cancellation support (Phase 10) ──
        self._recording_cancelled = threading.Event()
        self._playback_stream: sd.OutputStream | None = None

        # Phase 11: last recorded audio duration (exposed for evaluator)
        self._last_response_duration_secs: float = 0.0

        # Phase 27: per-user speech threshold (overrides vad_config.speech_threshold when calibrated)
        self._speech_threshold: float | None = None  # None = use vad_config.speech_threshold

        # Let user select audio input/output devices
        self._output_device, self._input_device = self._select_devices()
        print(f"[Audio] Output → {self._device_name(self._output_device)}")
        print(f"[Audio] Input  → {self._device_name(self._input_device)}")
        self._print_vad_config()

    @classmethod
    def _list_available_devices(cls) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
        """Query sounddevice and return (output_devices, input_devices) as [(index, name), ...]."""
        devices = sd.query_devices()
        output_devices = []
        input_devices = []
        for i, dev in enumerate(devices):
            if dev["max_output_channels"] > 0:
                output_devices.append((i, dev["name"]))
            if dev["max_input_channels"] > 0:
                input_devices.append((i, dev["name"]))
        return output_devices, input_devices

    @classmethod
    def _select_devices(cls) -> tuple[int | None, int | None]:
        """Display available devices and prompt user to select output and input devices.

        If stdin is not a TTY (e.g. piped input, non-interactive), skip prompting
        and go straight to auto-detection.
        """
        if sys.stdin.isatty():
            return cls._select_devices_interactive()

        # Non-interactive: auto-detect
        print("[Audio] Non-interactive mode — auto-detecting devices")
        output_device = cls._find_working_device(cls._OUTPUT_KEYWORDS, output=True)
        input_device = cls._find_working_device(cls._INPUT_KEYWORDS, output=False)
        return output_device, input_device

    @classmethod
    def _select_devices_interactive(cls) -> tuple[int | None, int | None]:
        """Interactive device selection with user prompts."""
        output_devices, input_devices = cls._list_available_devices()

        print("\n" + "=" * 60)
        print("  AUDIO DEVICE SELECTION")
        print("=" * 60)

        # Output devices
        print("\nAvailable output devices:")
        print("  [default] — system default")
        for idx, name in output_devices:
            print(f"  [{idx}] {name}")
        output_choice = input("\nSelect output device (index or 'default'): ").strip().lower()
        if output_choice == "default":
            output_device: int | None = None
        else:
            try:
                output_device = int(output_choice)
            except ValueError:
                print(f"[Audio] Invalid output choice '{output_choice}', using default")
                output_device = None

        # Validate output device works; fall back to auto-detect if not
        if output_device is not None and not cls._test_device(output_device, output=True):
            print(f"[Audio] Device {output_device} failed test, running auto-detection...")
            output_device = None

        # Input devices
        print("\nAvailable input devices:")
        print("  [default] — system default")
        for idx, name in input_devices:
            print(f"  [{idx}] {name}")
        input_choice = input("\nSelect input device (index or 'default'): ").strip().lower()
        if input_choice == "default":
            input_device: int | None = None
        else:
            try:
                input_device = int(input_choice)
            except ValueError:
                print(f"[Audio] Invalid input choice '{input_choice}', using default")
                input_device = None

        # Validate input device works; fall back to auto-detect if not
        if input_device is not None and not cls._test_device(input_device, output=False):
            print(f"[Audio] Device {input_device} failed test, running auto-detection...")
            input_device = None

        # Final fallback: auto-detect any working device
        if output_device is None:
            output_device = cls._find_working_device(cls._OUTPUT_KEYWORDS, output=True)
        if input_device is None:
            input_device = cls._find_working_device(cls._INPUT_KEYWORDS, output=False)

        return output_device, input_device

    @classmethod
    def _find_working_device(cls, keywords: tuple, output: bool) -> int | None:
        """Find a working audio device by keyword, testing each candidate."""
        devices = sd.query_devices()
        # Build candidate list: keyword matches first, then all available
        candidates = []
        for i, dev in enumerate(devices):
            has_capability = (dev["max_output_channels"] > 0) if output else (dev["max_input_channels"] > 0)
            if not has_capability:
                continue
            name_lower = dev["name"].lower()
            is_keyword_match = any(kw in name_lower for kw in keywords)
            candidates.append((is_keyword_match, i, dev["name"]))
        # Sort: keyword matches first, then by index
        candidates.sort(key=lambda x: (not x[0], x[1]))

        for is_kw, idx, name in candidates:
            if cls._test_device(idx, output):
                return idx
            if is_kw:
                print(f"[Audio] Skipping {name} (not compatible)")

        # Final fallback to default
        return None

    @classmethod
    def _test_device(cls, device_idx: int, output: bool) -> bool:
        """Test if a device can actually be opened for recording/playback."""
        try:
            if output:
                # Test playback with a short silent buffer
                test_audio = np.zeros(100, dtype="float32")
                stream = sd.OutputStream(
                    samplerate=cls._SAMPLE_RATE,
                    channels=cls._CHANNELS,
                    dtype="float32",
                    device=device_idx,
                    blocksize=cls._VAD_CHUNK,
                )
            else:
                stream = sd.InputStream(
                    samplerate=cls._SAMPLE_RATE,
                    channels=cls._CHANNELS,
                    dtype="float32",
                    device=device_idx,
                    blocksize=cls._VAD_CHUNK,
                )
            stream.start()
            stream.stop()
            stream.close()
            return True
        except Exception:
            return False

    def _device_name(self, device: int | None) -> str:
        if device is None:
            return "(default)"
        try:
            return sd.query_devices(device)["name"]
        except Exception:
            return f"(device {device})"

    # ── VAD config diagnostic (Phase 16a) ─────────────────────────────

    def _print_vad_config(self) -> None:
        """Print the active VAD configuration for diagnostics."""
        cfg = self._vad_config
        threshold = self._effective_threshold()
        cal_marker = " (calibrated)" if cfg.calibrated else ""
        print(
            f"[VAD] speech_threshold={threshold:.4f}{cal_marker} "
            f"silence_timeout={cfg.silence_timeout}s "
            f"max_recording={cfg.max_recording_secs}s "
            f"pre_roll={cfg.pre_roll}s "
            f"post_roll={cfg.post_roll}s "
            f"adaptive_window={cfg.adaptive_window}s "
            f"hysteresis={cfg.hysteresis_multiplier}×"
        )

    def _effective_threshold(self) -> float:
        """Return the current speech detection threshold.

        Phase 27: If per-user calibration has been performed, returns the
        calibrated value. Otherwise falls back to the configured threshold.
        """
        if self._speech_threshold is not None:
            return self._speech_threshold
        return self._vad_config.speech_threshold

    def _calibrate_speech_threshold(self) -> float | None:
        """Calibrate speech detection threshold for the current user's voice.

        Phase 27: Records 5 seconds of the user speaking at normal volume,
        computes the RMS, and sets speech_threshold = user_rms * 0.3.
        The calibrated value is clamped to [0.005, 0.05].

        Returns the calibrated threshold on success, or None if calibration
        was skipped or failed (e.g., no speech detected).
        """
        # Skip if explicitly requested or env var override is set
        if os.environ.get("VOICE_SKIP_CALIBRATION") == "1":
            print("[VAD Calibration] Skipped — VOICE_SKIP_CALIBRATION=1")
            return None

        env_threshold = os.environ.get("VOICE_SPEECH_THRESHOLD")
        if env_threshold is not None:
            try:
                val = float(env_threshold)
                print(f"[VAD Calibration] Skipping — VOICE_SPEECH_THRESHOLD={val} (env override)")
                self._vad_config.speech_threshold = val
                self._vad_config.calibrated = False
                return val
            except ValueError:
                pass

        from src.prompts import CALIBRATION_PROMPT

        print("\n" + "=" * 60)
        print("  VAD CALIBRATION")
        print("=" * 60)
        print("\nPlease speak at your normal volume for 5 seconds.")
        print("You can read this aloud:", CALIBRATION_PROMPT)
        sys.stdout.flush()

        # Speak the calibration prompt via TTS
        try:
            self.speak(CALIBRATION_PROMPT)
        except Exception:
            pass  # Non-critical — calibration continues without TTS

        # Brief pause so the user can start speaking after TTS finishes
        time.sleep(1.0)

        # Record 5 seconds of audio
        print("[🎤 Recording your voice... speak now]")
        sys.stdout.flush()

        try:
            audio = self._record_audio_with_vad(timeout_secs=8)
        except Exception as e:
            print(f"[VAD Calibration] Recording failed: {e}")
            return None

        if audio is None or len(audio) < self._SAMPLE_RATE * 0.3:
            print("[VAD Calibration] No speech detected — using default threshold")
            return None

        # Compute RMS of the calibration recording
        rms = float(np.sqrt(np.mean(audio ** 2)))
        print(f"[VAD Calibration] Measured RMS: {rms:.6f}")

        # Set threshold = 30% of user's average speech level
        calibrated = rms * 0.3

        # Clamp to safe range
        calibrated = max(0.005, min(0.05, calibrated))

        self._speech_threshold = calibrated
        self._vad_config.speech_threshold = calibrated
        self._vad_config.calibrated = True

        print(f"[VAD Calibration] Calibrated threshold: {calibrated:.4f} (clamped to [0.005, 0.05])")
        print(f"[VAD] Your voice level ({rms:.4f} RMS) is {'above' if rms > 0.03 else 'below'} average — threshold adjusted.")

        return calibrated

    def set_voice(self, voice: str) -> None:
        """Forward voice change from WhisperCppSTT language detection."""
        self._current_voice = voice

    # ── Stop (Phase 10) ──────────────────────────────────────────────

    async def stop(self) -> None:
        """Interrupt playback and abort any active recording.

        Stops the sounddevice playback stream and sets a threading event
        that causes _do_record() to break out of its recording loop.
        """
        # Stop any active playback
        try:
            sd.stop()
        except Exception:
            pass
        # Signal the recording loop to abort
        self._recording_cancelled.set()
        print("\n[Stop] Interrupted playback and recording.")

    # ── Async TTS ─────────────────────────────────────────────────────

    async def speak_async(self, text: str) -> None:
        """Async version of speak() — synthesizes and plays audio via KokoroMLXTTS."""
        if self._tts is None:
            self._fallback_speak(text)
            return

        print(f"\n[AI] {text}")
        print("[▶ Playing audio...]")
        sys.stdout.flush()

        try:
            await self._speak_async(text)
            print("[✓ Audio done]")
        except Exception as e:
            print(f"\n[TTS Error: {e}]\n")

    # ── Async STT ─────────────────────────────────────────────────────

    async def listen_and_transcribe_async(self, timeout_secs: int = 30) -> str:
        """Async version of listen_and_transcribe() — records with VAD and transcribes.

        Phase 25: If the transcript matches a stop command, plays a confirmation
        prompt and listens for a response. Confirmed stops trigger ``stop_interview()``.
        """
        try:
            # Brief pause after AI finishes speaking so the user has time to start
            # responding before the noise-estimation phase begins (which would miss
            # their first words).
            await asyncio.sleep(0.5)

            audio = self._record_audio_with_vad(timeout_secs)
            if audio is None or len(audio) < self._SAMPLE_RATE * 0.2:
                print("[STT] (no speech detected)")
                return ""

            response_duration_secs = len(audio) / self._SAMPLE_RATE
            text, lang = await self._transcribe_async(audio)

            # Update voice for detected language
            if lang:
                voice = self._voice_map.get(lang, self._current_voice)
                if voice != self._current_voice:
                    self._current_voice = voice
                    print(f"[STT] Language detected: '{lang}' -> Voice: '{voice}'")

            if text:
                print(f"[STT] \"{text}\" (duration: {response_duration_secs:.1f}s)")
            else:
                print("[STT] (no text recognized)")

            self._last_response_duration_secs = response_duration_secs

            # Phase 25: check for voice-first stop command
            if text and self._is_stop_command(text):
                return await self._handle_voice_stop_confirmation()

            return text
        except Exception as e:
            print(f"\n[STT Error: {e}]\n")
            return ""

    async def _handle_voice_stop_confirmation(self) -> str:
        """Handle voice-first stop command with confirmation flow (Phase 25).

        Plays a confirmation prompt, listens for a response, and either
        triggers ``stop_interview()`` (if confirmed) or continues the interview.
        """
        from src.prompts import CONFIRMATION_PROMPT
        from src.nodes import stop_interview

        print("\n[Voice Stop Command Detected]")
        try:
            await self.speak_async(CONFIRMATION_PROMPT)
        except Exception:
            pass  # Non-critical — continue with confirmation

        # Listen for confirmation response
        confirm_text = await self.listen_and_transcribe_async(timeout_secs=15)

        if self._is_confirmation_response(confirm_text):
            print("[Voice] Interview end confirmed via voice command.")
            stop_interview()
            return ""
        elif self._is_continue_response(confirm_text):
            print("[Voice] Interview continuation confirmed.")
        else:
            # Ambiguous response — default to continuing
            print("[Voice] Unrecognized response — continuing interview.")

        return ""

    # ── TTS ───────────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """Synthesize text to audio and play it via aivoice_engine KokoroMLXTTS."""
        asyncio.run(self.speak_async(text))

    def _fallback_speak(self, text: str) -> None:
        print("\n" + "=" * 60)
        print(f"[AI] {text}")
        print("=" * 60 + "\n")

    # ── Subprocess STT fallback (whisper-cli) ──────────────────────────

    def _transcribe_subprocess(self, audio: np.ndarray) -> tuple[str, str | None]:
        """Transcribe audio using whisper-cli subprocess as fallback."""
        import subprocess
        import tempfile

        import soundfile as sf

        # Save audio to a temporary WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            sf.write(tmp_path, audio, self._SAMPLE_RATE)

        try:
            cmd = [
                self._whisper_bin,
                "-m", self._whisper_model,
                "-f", tmp_path,
                "-ng",  # use all CPU threads
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            text = result.stdout.strip()

            # Try to detect language from stderr (whisper-cli sometimes outputs it)
            lang = None
            if "language:" in result.stderr:
                for line in result.stderr.split("\n"):
                    if line.startswith("language:"):
                        lang = line.split(":")[1].strip()
                        break

            return text if text else "", lang
        finally:
            os.unlink(tmp_path)

    # ── Async STT using aivoice_engine WhisperCppSTT ────────────────────

    async def _transcribe_async(self, audio: np.ndarray) -> tuple[str, str | None]:
        """Transcribe audio using WhisperCppSTT from aivoice_engine, or subprocess whisper-cli fallback."""
        if getattr(self, "_use_subprocess_stt", False):
            return self._transcribe_subprocess(audio)

        try:
            from livekit.rtc import AudioFrame
            from aivoice_engine.stt import WhisperCppSTT
        except ImportError as e:
            print(f"[STT] aivoice_engine STT unavailable ({e}), falling back to whisper-cli subprocess")
            return self._transcribe_subprocess(audio)

        # Convert float32 [-1,1] to int16 PCM for LiveKit AudioFrame
        pcm_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        frame = AudioFrame(
            data=pcm_int16.tobytes(),
            sample_rate=self._SAMPLE_RATE,
            num_channels=self._CHANNELS,
            samples_per_channel=len(pcm_int16),
        )

        stt = WhisperCppSTT(tts=self)
        event = await stt._recognize_impl(frame)

        text = ""
        lang = None
        if event.alternatives:
            alt = event.alternatives[0]
            text = alt.text
            lang = alt.language

        return text, lang

    # ── Async TTS using aivoice_engine KokoroMLXTTS ─────────────────────

    async def _speak_async(self, text: str) -> None:
        """Synthesize and play audio using KokoroMLXTTS from aivoice_engine."""
        pcm_bytes, sr = await self._tts._synthesize_to_pcm(text)

        # Convert raw int16 PCM to float32 [-1,1] for sounddevice
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32767.0
        sd.play(audio, sr, device=self._output_device)
        sd.wait()

    # ── STT (VAD recording + aivoice_engine WhisperCppSTT) ──────────────

    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        """Record mic input with VAD, transcribe with aivoice_engine WhisperCppSTT."""
        return asyncio.run(self.listen_and_transcribe_async(timeout_secs))

    def _record_audio_with_vad(self, timeout_secs: int = 30) -> np.ndarray | None:
        """Record from mic until VAD detects speech + silence, returning audio clip."""
        return self._do_record(timeout_secs, device=self._input_device)

    def _do_record(self, timeout_secs: int, device: int | None) -> np.ndarray | None:
        """Internal recording with a specific device. Falls back to default on error."""
        print("[🎤 Recording — speak now]")
        sys.stdout.flush()

        if device is not None:
            dev_name = self._device_name(device)
            print(f"[🎤 Device: {dev_name}]")
        else:
            print("[🎤 Device: (default)]")

        vad = self._vad_config
        noise_samples = int(vad.noise_window * self._SAMPLE_RATE)
        pre_roll_samples = int(vad.pre_roll * self._SAMPLE_RATE)
        post_roll_samples = int(vad.post_roll * self._SAMPLE_RATE)
        silence_threshold_samples = int(
            vad.silence_timeout * self._SAMPLE_RATE / vad.chunk_size
        )

        # Phase 1: noise floor estimation
        noise_buffer = np.zeros(noise_samples, dtype="float32")
        idx = 0
        with sd.InputStream(
            samplerate=self._SAMPLE_RATE,
            channels=self._CHANNELS,
            blocksize=self._VAD_CHUNK,
            dtype="float32",
            device=device,
        ) as stream:
            while idx < noise_samples:
                chunk, _ = stream.read(self._VAD_CHUNK)
                chunk = chunk.ravel()
                end = min(idx + len(chunk), noise_samples)
                noise_buffer[idx:end] = chunk[:end - idx]
                idx += len(chunk)

        noise_rms = np.sqrt(np.mean(noise_buffer ** 2))
        # Phase 27: use calibrated threshold if available, otherwise fall back
        # to the configured absolute threshold. Calibrated thresholds are
        # personalized to the interviewee's voice level (30% of their RMS).
        speech_threshold = self._effective_threshold()
        # Speech activity hysteresis (Phase 11): require a stronger signal to
        # reset the silence counter, preventing brief filler sounds from
        # prematurely extending the recording window.
        hysteresis_threshold = speech_threshold * vad.hysteresis_multiplier

        cal_marker = " (calibrated)" if vad.calibrated else " (default)"
        print(
            f"[🎤 Noise floor: {noise_rms:.6f}, "
            f"Speech threshold: {speech_threshold:.6f}{cal_marker}"
        )
        if noise_rms >= speech_threshold:
            print(
                f"[⚠ Noise floor ({noise_rms:.4f}) ≥ speech threshold ({speech_threshold:.4f}). "
                f"Background noise may cause unstable recording. "
                f"Try a quieter room or set VOICE_SPEECH_THRESHOLD=0.05."
            )

        # Phase 2: record with VAD
        queue: list[np.ndarray] = []
        waiting_for_speech = True
        silence_counter = 0
        start_time = time.monotonic()
        chunk_count = 0
        max_rms = 0.0
        last_indicator_time = start_time

        # Phase 11/29: speech activity hysteresis state
        speech_active = False
        speech_above_hysteresis = False  # true while RMS > hysteresis_threshold
        speech_start_time: float | None = None  # monotonic time when speech was first detected (Phase 29)

        with sd.InputStream(
            samplerate=self._SAMPLE_RATE,
            channels=self._CHANNELS,
            blocksize=self._VAD_CHUNK,
            dtype="float32",
            device=device,
        ) as stream:
            while True:
                # Phase 10: check for stop signal
                if self._recording_cancelled.is_set():
                    print("\n[Stop] Recording cancelled by user.")
                    self._recording_cancelled.clear()
                    return None
                elapsed = time.monotonic() - start_time
                if elapsed > timeout_secs:
                    print("\n[⏱ Recording timeout]")
                    # Diagnostic — was speech ever detected?
                    if max_rms < speech_threshold:
                        print(
                            f"[⚠ Speech never detected — max RMS ({max_rms:.6f}) "
                            f"was below threshold ({speech_threshold:.6f}). "
                            f"Try speaking closer to the mic. "
                            f"You can also lower the threshold with: VOICE_SPEECH_THRESHOLD=0.02"
                        )
                    return None
                if elapsed > vad.max_recording_secs:
                    print(f"\n[⏱ Max recording duration ({vad.max_recording_secs:.0f}s) reached]")
                    return None

                chunk, _ = stream.read(self._VAD_CHUNK)
                chunk = chunk.ravel()
                rms = np.sqrt(np.mean(chunk ** 2))
                chunk_count += 1
                if rms > max_rms:
                    max_rms = rms

                # Live level indicator (update every ~10 chunks ≈ 430ms)
                if chunk_count % 10 == 0 and waiting_for_speech:
                    level = min(int(rms / speech_threshold * 20), 20) if speech_threshold > 0 else 0
                    bar = "█" * max(level, 1) + "░" * max(20 - level, 0)
                    print(f"\r[🎤 Level] [{bar}] ", end="", flush=True)

                if waiting_for_speech:
                    queue.append(chunk)
                    if rms > speech_threshold:
                        waiting_for_speech = False
                        speech_active = True
                        speech_start_time = time.monotonic()
                        print("\n[⏸ Speech detected — listening...]")
                        trim = pre_roll_samples
                        if len(queue) * self._VAD_CHUNK > trim:
                            skip = 0
                            accumulated = 0
                            while accumulated < trim and skip < len(queue):
                                accumulated += len(queue[skip])
                                skip += 1
                            queue = queue[skip:]
                else:
                    # Phase 11: hysteresis-aware silence detection
                    if rms > hysteresis_threshold:
                        # Strong signal: definitely speech, reset silence counter
                        speech_active = True
                        speech_above_hysteresis = True
                        silence_counter = 0
                        last_indicator_time = time.monotonic()
                    elif rms > speech_threshold:
                        # Weak signal (filler/breath): only reset if we were already above hysteresis
                        # and the weak signal persisted — prevents brief spikes from resetting
                        if speech_above_hysteresis:
                            silence_counter = 0
                            last_indicator_time = time.monotonic()
                    else:
                        # Below speech threshold: silence
                        speech_above_hysteresis = False
                        silence_counter += 1

                        # Pulsing indicator during silence window — shows mic is still listening
                        now = time.monotonic()
                        if now - last_indicator_time >= 0.8:
                            remaining = max(0, vad.silence_timeout - silence_counter * vad.chunk_size / self._SAMPLE_RATE)
                            dots = min(int(remaining / 0.8) % 4, 3)
                            print(f"\r[🎤 Still listening{'.' * dots}] ", end="", flush=True)
                            last_indicator_time = now

                    queue.append(chunk)

                    # Phase 29: force stop if speech segment exceeds max duration.
                    # This prevents infinite recording when background noise keeps
                    # RMS above the speech threshold and silence_counter never
                    # reaches silence_threshold_samples.
                    if speech_start_time is not None:
                        segment_elapsed = time.monotonic() - speech_start_time
                        if segment_elapsed > vad.max_speech_segment_secs:
                            print("\n[⏱ Speech segment max duration reached]")
                            break

                    if silence_counter >= silence_threshold_samples:
                        print("\n[✓ Recording complete]")
                        break

        audio = np.concatenate(queue)
        trim_end = post_roll_samples
        if len(audio) > trim_end:
            audio = audio[:-trim_end]

        duration_secs = len(audio) / self._SAMPLE_RATE
        print(
            f"[🎤 Recording stats: {duration_secs:.1f}s, "
            f"max_rms={max_rms:.6f}, threshold={speech_threshold:.6f}]"
        )

        return audio

    async def aclose(self) -> None:
        """AIVoiceInterface has no persistent resources to clean up."""
        pass


# ---------------------------------------------------------------------------
# LiveKit Voice Interface
# ---------------------------------------------------------------------------

class LiveKitVoiceInterface(VoiceInterface):
    """LiveKit Agent-based voice interface with Silero VAD and streaming STT/TTS.

    Requires a LiveKit server (URL, API key, secret configured via env vars).
    Uses AgentSession with manual turn detection for controlled interview turn-taking.
    """

    def __init__(self) -> None:
        self._livekit_url = os.environ.get("LIVEKIT_URL", "")
        self._livekit_api_key = os.environ.get("LIVEKIT_API_KEY", "")
        self._livekit_api_secret = os.environ.get("LIVEKIT_API_SECRET", "")
        self._allow_interruptions = os.environ.get("VOICE_ALLOW_INTERRUPTIONS", "1") == "1"
        self._min_endpointing_delay = float(
            os.environ.get("VOICE_MIN_ENDPOINTING_DELAY", "0.5")
        )
        self._max_recording_secs = float(
            os.environ.get("VOICE_MAX_RECORDING_SECS", "60")
        )

        if not self._livekit_url or not self._livekit_api_key or not self._livekit_api_secret:
            raise ValueError(
                "LiveKitVoiceInterface requires LIVEKIT_URL, LIVEKIT_API_KEY, "
                "and LIVEKIT_API_SECRET environment variables."
            )

        self._session: Any = None
        self._room: Any = None
        self._room_io: Any = None
        self._started = False
        self._agent: Any = None

        # Phase 11: last recorded audio duration
        self._last_response_duration_secs: float = 0.0

        # Lazy-init components
        self._stt: Any = None
        self._tts: Any = None
        self._vad: Any = None

    def _get_stt(self) -> Any:
        if self._stt is None:
            from aivoice_engine.stt import WhisperCppSTT

            # Create a minimal stub object that satisfies WhisperCppSTT's tts interface.
            # We only need _current_voice and _voice_map attributes — no full AIVoiceInterface.
            class _VoiceStub:
                _current_voice = "af_heart"
                _voice_map = {"en": "af_heart"}

            self._stt = WhisperCppSTT(tts=_VoiceStub())
        return self._stt

    def _get_tts(self) -> Any:
        if self._tts is None:
            from aivoice_engine.tts import KokoroMLXTTS

            self._tts = KokoroMLXTTS()
        return self._tts

    def _get_vad(self) -> Any:
        if self._vad is None:
            from livekit.plugins import silero

            self._vad = silero.VAD.load()
        return self._vad

    def _build_agent(self) -> Any:
        """Build the LiveKit Agent with manual turn detection."""
        from livekit.agents.voice.agent import Agent

        return Agent(
            instructions="You are a market research interviewer. Ask one question at a time and wait for responses.",
            stt=self._get_stt(),
            tts=self._get_tts(),
            vad=self._get_vad(),
            turn_handling={"turn_detection": "manual"},
        )

    async def _ensure_started(self) -> None:
        """Lazy-start the LiveKit session."""
        if self._started:
            return

        import asyncio

        from livekit import rtc
        from livekit.api import AccessToken, RoomConfiguration, VideoGrants

        loop = asyncio.get_event_loop()

        # Generate JWT token
        def _generate_token() -> str:
            token = (
                AccessToken(self._livekit_api_key, self._livekit_api_secret)
                .with_identity("interviewer-agent")
                .with_room_config(RoomConfiguration(name="interview-room"))
                .with_grants(
                    VideoGrants(room_join=True, room="interview-room")
                )
            )
            return token.to_jwt()

        jwt_token = await asyncio.get_event_loop().run_in_executor(None, _generate_token)

        # Create room and connect
        self._room = rtc.Room()
        await self._room.connect(
            self._livekit_url,
            jwt_token,
            options=rtc.RoomOptions(auto_subscribe=True),
        )

        # Build agent
        self._agent = self._build_agent()

        # Create session
        from livekit.agents.voice.agent_session import AgentSession
        from livekit.agents.voice.room_io import RoomIO, RoomOptions, AudioInputOptions, AudioOutputOptions

        self._session = AgentSession()
        await self._session.start(
            self._agent,
            room=self._room,
        )

        # Start RoomIO for mic capture and speaker playback
        self._room_io = RoomIO(
            self._session,
            self._room,
            options=RoomOptions(
                audio_input=AudioInputOptions(pre_connect_audio=False),
                audio_output=AudioOutputOptions(),
            ),
        )
        await self._room_io.start()
        # wait_for_ready() blocks until a remote participant connects.
        # In a local interview scenario (agent + user in same process) there
        # is no remote participant, so we add a timeout and proceed anyway.
        try:
            await asyncio.wait_for(self._room_io.wait_for_ready(), timeout=5.0)
        except asyncio.TimeoutError:
            print("[LiveKit] No remote participant detected — proceeding anyway (local mode)")

        self._started = True
        print("[LiveKit] Session started")

    async def speak_async(self, text: str) -> None:
        """Speak text via the LiveKit Agent's TTS pipeline."""
        await self._ensure_started()

        print(f"\n[AI] {text}")
        print("[▶ Playing audio...]")
        sys.stdout.flush()

        try:
            speech = self._session.say(
                text,
                allow_interruptions=self._allow_interruptions,
                add_to_chat_ctx=False,
            )
            # Estimate playout duration: ~3 chars/sec average speaking rate
            estimated_secs = max(5.0, len(text) / 3.0 * 1.5)
            await asyncio.wait_for(speech.wait_for_playout(), timeout=estimated_secs)
            print("[✓ Audio done]")
        except asyncio.TimeoutError:
            print("[⚠ Audio playout timed out — TTS was sent, proceeding]")
        except Exception as e:
            print(f"\n[TTS Error: {e}]\n")

    async def listen_and_transcribe_async(self, timeout_secs: int = 30) -> str:
        """Listen for user response using LiveKit Agent's STT pipeline.

        RoomIO captures mic audio and sends it to the LiveKit room where the
        agent's STT pipeline processes it. We use the agent's internal VAD
        (via AudioRecognition) for silence detection, then commit the turn.
        """
        await self._ensure_started()

        # 1. Clear any pending user turn
        self._session.clear_user_turn()

        # 2. Wait for agent to finish speaking (or be interrupted)
        print("[🎤 Recording — speak now]")
        sys.stdout.flush()
        try:
            await asyncio.wait_for(
                self._session.wait_for_idle(),
                timeout=15.0,
            )
        except asyncio.TimeoutError:
            pass  # Agent might already be idle

        # Brief pause after agent finishes speaking so the user has time to start
        # responding before we begin listening for their silence.
        await asyncio.sleep(0.5)

        # 3. Commit the user turn and let the agent's built-in VAD/turn-detection
        #    handle endpointing.  In manual turn-detection mode,
        #    commit_user_turn() waits for the user to speak and the VAD to
        #    detect a natural pause before returning the STT transcript.
        #
        #    Previously this code accessed private attributes
        #    (_session._activity._audio_recognition._wait_for_user_silence)
        #    which is fragile across LiveKit SDK updates.  The public
        #    commit_user_turn() API already incorporates VAD-based
        #    endpointing, so no separate wait is needed.
        #
        #    TODO: If the LiveKit SDK adds a public "wait for user silence"
        #    method, prefer that over the implicit wait inside
        #    commit_user_turn().  Track progress at:
        #    https://github.com/livekit/agents/issues

        # 4. Commit the user turn to get the STT transcript
        try:
            transcript = await asyncio.wait_for(
                self._session.commit_user_turn(
                    skip_reply=True,
                    transcript_timeout=5.0,
                    stt_flush_duration=2.0,
                ),
                timeout=15.0,
            )
        except (asyncio.TimeoutError, Exception) as e:
            print(f"\n[STT Error: {e}]")
            transcript = ""

        if transcript:
            print(f"[STT] \"{transcript}\"")
        else:
            print("[STT] (no text recognized)")

        # Phase 25: check for voice-first stop command
        if transcript and self._is_stop_command(transcript):
            return await self._handle_voice_stop_confirmation()

        # LiveKit VAD doesn't expose exact recording duration; attribute stays at 0.0 (unknown)
        return transcript

    # ── Sync wrappers ───────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """Sync version of speak()."""
        asyncio.run(self.speak_async(text))

    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        """Sync version of listen_and_transcribe()."""
        return asyncio.run(self.listen_and_transcribe_async(timeout_secs))

    async def aclose(self) -> None:
        """Close the LiveKit session and room connection."""
        if self._started:
            try:
                if self._room_io is not None:
                    await self._room_io.aclose()
            except Exception:
                pass
            try:
                if self._session is not None:
                    await self._session.aclose()
            except Exception:
                pass
            try:
                if self._room is not None:
                    await self._room.close()
            except Exception:
                pass
            self._started = False
            print("[LiveKit] Session closed")

    async def stop(self) -> None:
        """Interrupt and stop any active speech or recording."""
        if self._started and self._session is not None:
            try:
                # Clear any pending user turn and interrupt active speech
                self._session.clear_user_turn()
            except Exception:
                pass
            try:
                # Cancel any active speech handle
                if hasattr(self._session, "_current_speech") and self._session._current_speech is not None:
                    self._session._current_speech.cancel()
            except Exception:
                pass
            print("[LiveKit] Interrupted active speech.")
        else:
            print("[LiveKit] No active session to stop.")

    def calibrate(self) -> float | None:
        """LiveKit: no-op — uses Silero VAD (neural), not RMS-based."""
        print("[VAD Calibration] Skipped — LiveKit uses neural Silero VAD (no calibration needed)")
        return None

    # ── Phase 25: Voice-first stop confirmation ───────────────────────

    async def _handle_voice_stop_confirmation(self) -> str:
        """Handle voice-first stop command with confirmation flow (Phase 25)."""
        from src.prompts import CONFIRMATION_PROMPT
        from src.nodes import stop_interview

        print("\n[Voice Stop Command Detected]")
        try:
            await self.speak_async(CONFIRMATION_PROMPT)
        except Exception:
            pass

        confirm_text = await self.listen_and_transcribe_async(timeout_secs=15)

        if self._is_confirmation_response(confirm_text):
            print("[Voice] Interview end confirmed via voice command.")
            stop_interview()
            return ""
        elif self._is_continue_response(confirm_text):
            print("[Voice] Interview continuation confirmed.")
        else:
            print("[Voice] Unrecognized response — continuing interview.")

        return ""


# ---------------------------------------------------------------------------
# Local LiveKit server auto-start
# ---------------------------------------------------------------------------

_LOCAL_LIVEKIT_STARTED = False
_livekit_server_proc: Any = None  # keep reference to prevent GC from killing the server

# Defaults — overwritten by get_voice_interface_info() after dotenv load
_DEFAULT_LIVEKIT_URL = "ws://127.0.0.1:7880"
_DEFAULT_LIVEKIT_API_KEY = "kWXH9SaJuQ1AF0NgOZmOSXNPDx61XQ7J67rFjl52yg8"
_DEFAULT_LIVEKIT_API_SECRET = "kJ94GktZa9JQCxEC0WLYawMgQpirWwyUelAeK9d5Cw6LfBJcIgljGbyFuGTHQODH"
_DEFAULT_LIVEKIT_BIN = "/opt/homebrew/bin/livekit-server"


async def ensure_local_livekit_server() -> bool:
    """Start the local LiveKit server if credentials are not already configured.

    Checks whether LIVEKIT_URL/API_KEY/SECRET are set in the environment.
    If not, attempts to start ``livekit-server`` using CLI flags and
    sets the env vars so subsequent code connects to the local instance.

    If credentials ARE set, validates that the server is actually reachable.
    If unreachable, falls back to starting a local server.

    Returns True if a local server is reachable, False otherwise.
    """
    global _LOCAL_LIVEKIT_STARTED

    # Helper: TCP-connect to host:port and return True if reachable
    import socket as _socket
    import subprocess as _sub

    def _is_reachable(url: str) -> bool:
        """Check if a LiveKit server is reachable at the given URL."""
        try:
            # Parse host and port from URL (ws:// or wss://)
            parsed = url.replace("ws://", "").replace("wss://", "")
            if ":" in parsed:
                host, port = parsed.rsplit(":", 1)
                port = int(port)
            else:
                host = parsed
                port = 7880  # default LiveKit port
            sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            sock.settimeout(1.0)
            result = sock.connect_ex((host, port))
            sock.close()
            return result == 0
        except Exception:
            return False

    lk_url = os.environ.get("LIVEKIT_URL", "").strip()
    lk_key = os.environ.get("LIVEKIT_API_KEY", "").strip()
    lk_secret = os.environ.get("LIVEKIT_API_SECRET", "").strip()

    # If credentials are set, validate reachability first
    if lk_url and lk_key and lk_secret:
        if _is_reachable(lk_url):
            print(f"[LiveKit] Configured server at {lk_url} is reachable")
            return True
        print(f"[LiveKit] Configured server at {lk_url} is NOT reachable — attempting local server")
        # Fall through to start local server below
    else:
        # No credentials set — check if a server is already running on the default port
        try:
            result = _sub.run(
                ["lsof", "-i", ":7880", "-t"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                os.environ["LIVEKIT_URL"] = _DEFAULT_LIVEKIT_URL
                os.environ["LIVEKIT_API_KEY"] = _DEFAULT_LIVEKIT_API_KEY
                os.environ["LIVEKIT_API_SECRET"] = _DEFAULT_LIVEKIT_API_SECRET
                print("[LiveKit] Detected already-running local server on port 7880")
                return True
        except (FileNotFoundError, _sub.TimeoutExpired):
            pass

    # Give OS time to release ports from any recently-killed server
    await asyncio.sleep(1.0)

    # Try to start the local server using CLI flags (not config file —
    # the config file format changed between LiveKit versions and is fragile)
    bin_path = os.environ.get("LIVEKIT_SERVER_BIN", _DEFAULT_LIVEKIT_BIN)

    if not os.path.isfile(bin_path):
        print(f"[LiveKit] Server binary not found at {bin_path} — skipping local server")
        return False

    api_key = _DEFAULT_LIVEKIT_API_KEY
    api_secret = _DEFAULT_LIVEKIT_API_SECRET
    print(f"[LiveKit] Starting local server: {bin_path} --bind 0.0.0.0 --keys '{api_key}: {api_secret}' --dev")
    try:
        global _livekit_server_proc, _livekit_server_log
        # Write to a log file instead of DEVNULL — some servers crash
        # with SIGPIPE when stdout/stderr are closed.
        _log_path = "/tmp/livekit-server.log"
        _livekit_server_log = open(_log_path, "a")
        _livekit_server_proc = _sub.Popen(
            [bin_path, "--bind", "0.0.0.0", "--keys", f"{api_key}: {api_secret}", "--dev"],
            stdout=_livekit_server_log,
            stderr=_sub.STDOUT,
        )
    except Exception as e:
        print(f"[LiveKit] Failed to start server: {e}")
        return False

    _LOCAL_LIVEKIT_STARTED = True

    # Wait for the server to become reachable (TCP + HTTP health check)
    for _ in range(60):  # up to 6 seconds
        try:
            # TCP check on port 7880
            sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
            sock.settimeout(0.1)
            result = sock.connect_ex(("127.0.0.1", 7880))
            if result == 0:
                sock.close()
                # HTTP health check — the server exposes /healthz
                import urllib.request as _urllib

                try:
                    resp = _urllib.urlopen("http://127.0.0.1:7880/", timeout=1)
                    if resp.status == 200:
                        # Verify server stays alive for 2 seconds (prevents crash-on-start)
                        await asyncio.sleep(2.0)
                        import psutil as _psutil

                        try:
                            if _livekit_server_proc is not None and _livekit_server_proc.poll() is not None:
                                print("[LiveKit] Server crashed shortly after start")
                                if _livekit_server_log is not None:
                                    _livekit_server_log.close()
                                    _livekit_server_log = None
                                return False
                        except Exception:
                            pass  # process might have been reparented

                        os.environ["LIVEKIT_URL"] = _DEFAULT_LIVEKIT_URL
                        os.environ["LIVEKIT_API_KEY"] = _DEFAULT_LIVEKIT_API_KEY
                        os.environ["LIVEKIT_API_SECRET"] = _DEFAULT_LIVEKIT_API_SECRET
                        print("[LiveKit] Local server ready")
                        return True
                except Exception:
                    pass  # TCP open but HTTP not ready yet
            else:
                sock.close()
        except Exception:
            pass
        await asyncio.sleep(0.1)

    print("[LiveKit] Server did not become ready in time")
    return False


# Keep reference to the log file so we can close it on cleanup
_livekit_server_log: Any = None


def _cleanup_local_livekit_server() -> None:
    """Stop the local LiveKit server if we started it."""
    global _LOCAL_LIVEKIT_STARTED, _livekit_server_proc, _livekit_server_log
    if not _LOCAL_LIVEKIT_STARTED:
        return
    _LOCAL_LIVEKIT_STARTED = False
    try:
        if _livekit_server_proc is not None and _livekit_server_proc.poll() is None:
            _livekit_server_proc.terminate()
            _livekit_server_proc.wait(timeout=5)
            print("[LiveKit] Local server stopped")
        else:
            # Fallback: kill by name (in case the process was reparented)
            import subprocess as _sub
            _sub.run(["pkill", "-f", "livekit-server"], capture_output=True)
    except Exception:
        pass
    finally:
        _livekit_server_proc = None
        if _livekit_server_log is not None:
            _livekit_server_log.close()
            _livekit_server_log = None


_voice_interface_cache: VoiceInterface | None = None


def get_voice_interface_info() -> dict:
    """Return diagnostic info about which voice interface would be used, without instantiating it."""
    mode = os.environ.get("VOICE_MODE", "mock").lower()
    lk_url = os.environ.get("LIVEKIT_URL", "")
    lk_key = os.environ.get("LIVEKIT_API_KEY", "")
    lk_secret = os.environ.get("LIVEKIT_API_SECRET", "")
    lk_configured = bool(lk_url and lk_key and lk_secret)

    if mode == "livekit":
        primary = "LiveKitVoiceInterface"
        fallback = None
        if not lk_configured:
            fallback = "AIVoiceInterface (LIVEKIT credentials missing)"
    elif mode == "real":
        # VOICE_MODE=real uses AIVoiceInterface (local mic/speaker via sounddevice)
        primary = "AIVoiceInterface"
        fallback = None
    else:
        primary = "MockVoiceInterface"
        fallback = None

    return {
        "VOICE_MODE": mode,
        "primary_interface": primary,
        "fallback_interface": fallback,
        "LIVEKIT_URL_set": bool(lk_url),
        "LIVEKIT_API_KEY_set": bool(lk_key),
        "LIVEKIT_API_SECRET_set": bool(lk_secret),
        "LIVEKIT_configured": lk_configured,
    }


def get_voice_interface() -> VoiceInterface:
    """Factory: return the configured voice interface (singleton).

    If VOICE_MODE=livekit, uses LiveKitVoiceInterface (requires LiveKit server).
    If VOICE_MODE=real, uses AIVoiceInterface (local mic/speaker via sounddevice).
    If VOICE_MODE=mock, uses MockVoiceInterface.
    The instance is cached so device selection only happens once.
    """
    global _voice_interface_cache
    if _voice_interface_cache is None:
        mode = os.environ.get("VOICE_MODE", "mock").lower()
        if mode == "livekit":
            _voice_interface_cache = LiveKitVoiceInterface()
            print(f"[Voice] Using {type(_voice_interface_cache).__name__}")
        elif mode == "real":
            _voice_interface_cache = AIVoiceInterface()
            print(f"[Voice] Using {type(_voice_interface_cache).__name__}")
        else:
            _voice_interface_cache = MockVoiceInterface()
            print(f"[Voice] Using {type(_voice_interface_cache).__name__}")
    return _voice_interface_cache


def set_voice_interface(voice: VoiceInterface) -> None:
    """Swap the voice interface singleton (used by the web respondent flow).

    Call this before starting an interview that runs over WebSocket,
    so that all graph nodes use the queue-based interface instead of
    the default hardware-backed one.
    """
    global _voice_interface_cache
    _voice_interface_cache = voice


class WebVoiceInterface(VoiceInterface):
    """Queue-based voice interface for the web respondent flow.

    Audio is exchanged via asyncio queues:
    - ``audio_input_queue``: raw PCM bytes from the browser (for STT)
    - ``audio_output_queue``: TTS audio bytes to send to the browser

    ``on_tts_played`` is called when the browser finishes playing TTS audio.
    """

    def __init__(
        self,
        audio_input_queue: asyncio.Queue | None = None,
        audio_output_queue: asyncio.Queue | None = None,
        on_tts_played: callable | None = None,
    ) -> None:
        self._audio_input_queue = audio_input_queue or asyncio.Queue()
        self._audio_output_queue = audio_output_queue or asyncio.Queue()
        self._on_tts_played = on_tts_played
        self._stt_func: callable | None = None
        self._tts_func: callable | None = None

    def set_stt(self, func: callable) -> None:
        """Set the STT function (called with raw PCM bytes, returns text)."""
        self._stt_func = func

    def set_tts(self, func: callable) -> None:
        """Set the TTS function (called with text, returns audio bytes)."""
        self._tts_func = func

    async def speak_async(self, text: str) -> None:
        """Generate TTS audio and send to browser via output queue.

        NOTE: Does NOT call on_tts_played — the main WS loop handles
        signaling after sending audio to the browser and receiving
        playback confirmation.
        """
        if self._tts_func is None:
            return
        audio_bytes = self._tts_func(text)
        if asyncio.iscoroutine(audio_bytes):
            audio_bytes = await audio_bytes
        if audio_bytes:
            await self._audio_output_queue.put(audio_bytes)

    async def listen_and_transcribe_async(self) -> str:
        """Wait for audio from the browser and transcribe it.

        Receives complete utterances (flushed by the WS handler after
        a silence gap), not individual frames.
        """
        logger.info("[VOICE] Waiting for utterance from input queue...")
        audio_bytes = await self._audio_input_queue.get()
        logger.info("[VOICE] Received utterance: %d bytes", len(audio_bytes) if audio_bytes else 0)
        if self._stt_func is None or not audio_bytes:
            return ""
        result = self._stt_func(audio_bytes)
        if asyncio.iscoroutine(result):
            result = await result
        text = result or ""
        logger.info("[VOICE] STT returned: %s", repr(text[:100]))
        return text

    def speak(self, text: str) -> None:
        raise NotImplementedError("WebVoiceInterface only supports async speak_async")

    def listen_and_transcribe(self, timeout_secs: int = 30) -> str:
        raise NotImplementedError("WebVoiceInterface only supports async listen_and_transcribe_async")

    async def stop(self) -> None:
        pass

    async def aclose(self) -> None:
        pass

    def calibrate(self) -> None:
        pass
