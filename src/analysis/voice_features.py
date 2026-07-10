"""
Paralinguistic feature extraction and acoustic emotion analysis (Phase 45).

Extracts per-turn metadata from audio (LiveKit voice and WhatsApp voice notes)
and text (WhatsApp text messages):

  Acoustic:
    - Pitch (F0 mean/std) via librosa YIN
    - RMS energy
    - Speaking rate (words-per-minute from word count + duration)
    - Voice quality (HNR) via parselmouth
    - Dimensional emotion (valence, arousal, dominance) via audEERING wav2vec2 model

  Text:
    - Hesitation markers ("um", "uh", "er", "hmm", "you know", etc.)
    - Word count
    - Sentiment valence via VADER

  Divergence:
    - text_acoustic_divergence: |text_valence - acoustic_valence| / 2 ∈ [0, 1]
    - sme_review_flag: True when acoustic/text signals disagree past thresholds
    - sme_flag_reason: human-readable explanation of the divergence

All extraction runs in asyncio.to_thread() — never blocks the event loop.
Graceful degradation: any model failure sets fields to None and skips injection.

Lazy model loading:
  - audEERING wav2vec2: ~1.2 GB, downloaded once from HuggingFace on first run
  - VADER: ~250 KB, no download required
"""

from __future__ import annotations

import io
import logging
import re
import struct
import wave
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hesitation pattern
# ---------------------------------------------------------------------------

_HESITATION_RE = re.compile(
    r"\b(um+|uh+|er+|hmm+|mhm+|ah+|you know|like|well|I mean|I guess|"
    r"sort of|kind of|basically|actually|literally)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Divergence thresholds
# ---------------------------------------------------------------------------

_DIVERGENCE_FLAG_THRESHOLD = 0.35   # minimum divergence to consider flagging
_DIVERGENCE_HIGH_THRESHOLD = 0.50   # always flag above this
_POSITIVE_TEXT_THRESHOLD   = 0.20   # VADER compound considered "positive"
_NEGATIVE_ACOUSTIC_THRESHOLD = -0.10  # model valence considered "negative tone"
_HIGH_AROUSAL_THRESHOLD    = 0.35   # model arousal considered "high stress"

# ---------------------------------------------------------------------------
# Lazy model singletons
# ---------------------------------------------------------------------------

_emotion_processor = None
_emotion_model = None
_vader_analyzer = None


def _load_emotion_model():
    """Load audEERING wav2vec2 dimensional emotion model (lazy, cached).

    Checkpoint head keys: classifier.dense.{weight,bias} + classifier.out_proj.{weight,bias}
    Architecture: Wav2Vec2Model → mean-pool → dense (1024→1024, tanh) → out_proj (1024→3)
    Output: 3 regression values [valence, arousal, dominance]; no activation → can be any float,
    but training distribution centres around [-1, 1].
    """
    global _emotion_processor, _emotion_model
    if _emotion_model is None:
        try:
            import torch
            import torch.nn as nn
            from transformers import Wav2Vec2Model, Wav2Vec2Processor
            from huggingface_hub import hf_hub_download

            model_id = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
            logger.info("Loading audEERING emotion model (cached after first download)…")

            # Load checkpoint weights to extract head
            ckpt_path = hf_hub_download(model_id, filename="pytorch_model.bin")
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            hidden = sd["classifier.dense.weight"].shape[1]  # 1024

            class _EmotionHead(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.dense    = nn.Linear(hidden, hidden)
                    self.out_proj = nn.Linear(hidden, 3)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.out_proj(torch.tanh(self.dense(x)))

            head = _EmotionHead()
            head.load_state_dict({
                "dense.weight":    sd["classifier.dense.weight"],
                "dense.bias":      sd["classifier.dense.bias"],
                "out_proj.weight": sd["classifier.out_proj.weight"],
                "out_proj.bias":   sd["classifier.out_proj.bias"],
            }, strict=True)
            head.eval()

            # Load backbone — only wav2vec2.* keys
            backbone_sd = {k[len("wav2vec2."):]: v for k, v in sd.items() if k.startswith("wav2vec2.")}
            backbone = Wav2Vec2Model.from_pretrained(model_id)
            backbone.load_state_dict(backbone_sd, strict=False)
            backbone.eval()

            processor = Wav2Vec2Processor.from_pretrained(model_id)

            class _BundledModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.backbone = backbone
                    self.head = head

                def forward(self, input_values: torch.Tensor) -> torch.Tensor:
                    pooled = self.backbone(input_values).last_hidden_state.mean(dim=1)
                    return self.head(pooled)

            _emotion_processor = processor
            _emotion_model = _BundledModel()
            _emotion_model.eval()
            logger.info("audEERING emotion model loaded.")
        except Exception as exc:
            logger.warning("audEERING emotion model unavailable (%s) — acoustic emotion skipped.", exc)
            _emotion_model = None
    return _emotion_processor, _emotion_model


def _load_vader():
    """Load VADER sentiment analyser (lazy, cached)."""
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
            logger.debug("VADER sentiment analyser loaded.")
        except ImportError:
            logger.warning("vaderSentiment not installed — text sentiment unavailable.")
            _vader_analyzer = None
    return _vader_analyzer


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EmotionScore:
    """Dimensional emotion scores in [-1, +1] (normalised from model output)."""
    valence: float = 0.0     # -1 very negative → +1 very positive
    arousal: float = 0.0     # -1 very calm → +1 very excited/stressed
    dominance: float = 0.0   # -1 submissive → +1 dominant


@dataclass
class VoiceMetadata:
    """All paralinguistic metadata for one respondent turn."""

    # Acoustic features (audio channels only — None for WhatsApp text)
    pitch_mean_hz: Optional[float] = None
    pitch_std_hz: Optional[float] = None
    speaking_rate_wpm: Optional[float] = None
    energy_rms: Optional[float] = None
    voice_quality_hnr: Optional[float] = None
    duration_ms: Optional[int] = None

    # Timing
    pause_before_ms: Optional[int] = None       # LiveKit / WA voice note
    response_latency_ms: Optional[int] = None   # WhatsApp text only

    # Text features (all modalities)
    hesitation_count: int = 0
    message_word_count: int = 0

    # Dimensional emotion (audio channels only — None for WhatsApp text)
    acoustic_valence: Optional[float] = None
    acoustic_arousal: Optional[float] = None
    acoustic_dominance: Optional[float] = None

    # Text sentiment (all modalities)
    text_valence: Optional[float] = None

    # Divergence analysis
    text_acoustic_divergence: Optional[float] = None
    sme_review_flag: bool = False
    sme_flag_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Core audio analysis
# ---------------------------------------------------------------------------

def _wav_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Read a WAV blob → float32 array normalised to [-1, 1] + sample rate."""
    with io.BytesIO(wav_bytes) as buf:
        with wave.open(buf, "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            raw = wf.readframes(n_frames)

    if sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2**31
    else:
        audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    return audio, sample_rate


def _extract_acoustic_features(
    audio: np.ndarray,
    sr: int,
    transcript: str,
) -> dict:
    """Extract pitch, energy, speaking rate, HNR from audio array."""
    features: dict = {}

    duration_secs = len(audio) / sr
    features["duration_ms"] = int(duration_secs * 1000)

    # --- Pitch via librosa YIN ---
    try:
        import librosa
        f0 = librosa.yin(
            audio,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        voiced = f0[f0 > 0]
        if len(voiced) > 0:
            features["pitch_mean_hz"] = float(np.mean(voiced))
            features["pitch_std_hz"] = float(np.std(voiced))
    except Exception as exc:
        logger.debug("Pitch extraction failed: %s", exc)

    # --- RMS energy ---
    try:
        import librosa
        rms = librosa.feature.rms(y=audio)[0]
        features["energy_rms"] = float(np.mean(rms))
    except Exception as exc:
        logger.debug("RMS extraction failed: %s", exc)

    # --- Speaking rate ---
    try:
        words = len(transcript.split()) if transcript else 0
        features["message_word_count"] = words
        if duration_secs > 0 and words > 0:
            features["speaking_rate_wpm"] = round(words / duration_secs * 60.0, 1)
    except Exception as exc:
        logger.debug("Speaking rate calculation failed: %s", exc)

    # --- Voice quality (HNR) via parselmouth ---
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=float(sr))
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)
        if hnr is not None and not np.isnan(hnr):
            features["voice_quality_hnr"] = float(hnr)
    except Exception as exc:
        logger.debug("HNR extraction failed: %s", exc)

    return features


def _extract_emotion(audio: np.ndarray, sr: int) -> Optional[EmotionScore]:
    """Run audEERING wav2vec2 dimensional emotion model on audio."""
    try:
        import torch

        processor, model = _load_emotion_model()
        if processor is None or model is None:
            return None

        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            # _BundledModel.forward() returns a raw tensor (batch, 3) — not a HF output object
            output = model(inputs["input_values"])
            raw = output[0].cpu().numpy()   # shape (3,): [valence, arousal, dominance]

        # Training labels were in [-1, +1] range; clip for safety
        valence   = float(np.clip(raw[0], -1.0, 1.0))
        arousal   = float(np.clip(raw[1], -1.0, 1.0))
        dominance = float(np.clip(raw[2], -1.0, 1.0))

        return EmotionScore(valence=round(valence, 3), arousal=round(arousal, 3), dominance=round(dominance, 3))

    except Exception as exc:
        logger.debug("Emotion extraction failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Text analysis
# ---------------------------------------------------------------------------

def count_hesitations(text: str) -> int:
    """Count hesitation markers in a transcript or text message."""
    if not text:
        return 0
    return len(_HESITATION_RE.findall(text))


def analyse_text_sentiment(text: str) -> Optional[float]:
    """Return VADER compound sentiment in [-1, +1]; None if VADER unavailable."""
    if not text:
        return None
    vader = _load_vader()
    if vader is None:
        return None
    try:
        scores = vader.polarity_scores(text)
        return round(float(scores["compound"]), 3)
    except Exception as exc:
        logger.debug("VADER sentiment failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Divergence and SME flagging
# ---------------------------------------------------------------------------

def compute_divergence(acoustic_valence: float, text_valence: float) -> float:
    """Normalised absolute difference between acoustic and text valence ∈ [0, 1]."""
    return round(abs(acoustic_valence - text_valence) / 2.0, 3)


def should_flag_for_sme(
    acoustic_valence: float,
    acoustic_arousal: float,
    text_valence: float,
    divergence: float,
) -> tuple[bool, Optional[str]]:
    """Determine if the turn warrants SME review due to signal divergence.

    The logic follows the "don't trust one signal in isolation" principle:
    we only flag when both the magnitude of divergence AND the direction of
    mismatch suggest a specific interpretable pattern (masking, suppression,
    stress while speaking positively).
    """
    if divergence < _DIVERGENCE_FLAG_THRESHOLD:
        return False, None

    # Pattern A — positive words, negative/stressed tone (possible masking)
    if text_valence > _POSITIVE_TEXT_THRESHOLD and acoustic_valence < _NEGATIVE_ACOUSTIC_THRESHOLD:
        reason = (
            f"positive text (text_v={text_valence:+.2f}), "
            f"negative acoustic tone (acou_v={acoustic_valence:+.2f}) — possible social-desirability masking"
        )
        return True, reason

    # Pattern B — positive words, high arousal (may indicate anxiety or forced positivity)
    if text_valence > _POSITIVE_TEXT_THRESHOLD and acoustic_arousal > _HIGH_AROUSAL_THRESHOLD:
        reason = (
            f"positive text (text_v={text_valence:+.2f}), "
            f"high vocal arousal ({acoustic_arousal:+.2f}) — possible stress behind positive framing"
        )
        return True, reason

    # Pattern C — large divergence, direction ambiguous → flag anyway
    if divergence > _DIVERGENCE_HIGH_THRESHOLD:
        reason = f"high text–acoustic divergence ({divergence:.2f})"
        return True, reason

    return False, None


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

def analyse_voice(
    wav_bytes: bytes,
    transcript: str,
    pause_before_ms: Optional[int] = None,
) -> VoiceMetadata:
    """Extract all paralinguistic metadata from audio + transcript.

    Intended to run in asyncio.to_thread(). Returns VoiceMetadata with
    whatever could be extracted; individual fields are None on failure.
    """
    meta = VoiceMetadata(
        pause_before_ms=pause_before_ms,
        hesitation_count=count_hesitations(transcript),
        message_word_count=len(transcript.split()) if transcript else 0,
    )

    # Always compute text-derived fields regardless of audio availability
    meta.text_valence = analyse_text_sentiment(transcript)

    if not wav_bytes:
        return meta

    try:
        audio, sr = _wav_to_float32(wav_bytes)
    except Exception as exc:
        logger.debug("WAV decode failed: %s", exc)
        return meta

    # --- Acoustic features ---
    acoustic = _extract_acoustic_features(audio, sr, transcript)
    meta.duration_ms = acoustic.get("duration_ms")
    meta.pitch_mean_hz = acoustic.get("pitch_mean_hz")
    meta.pitch_std_hz = acoustic.get("pitch_std_hz")
    meta.energy_rms = acoustic.get("energy_rms")
    meta.speaking_rate_wpm = acoustic.get("speaking_rate_wpm")
    meta.voice_quality_hnr = acoustic.get("voice_quality_hnr")
    if acoustic.get("message_word_count") is not None:
        meta.message_word_count = acoustic["message_word_count"]

    # --- Dimensional emotion ---
    emotion = _extract_emotion(audio, sr)
    if emotion is not None:
        meta.acoustic_valence  = emotion.valence
        meta.acoustic_arousal  = emotion.arousal
        meta.acoustic_dominance = emotion.dominance

    # --- Text sentiment (already computed before WAV decode) ---

    # --- Divergence + SME flag ---
    if meta.acoustic_valence is not None and meta.text_valence is not None:
        div = compute_divergence(meta.acoustic_valence, meta.text_valence)
        meta.text_acoustic_divergence = div
        flagged, reason = should_flag_for_sme(
            meta.acoustic_valence, meta.acoustic_arousal or 0.0,
            meta.text_valence, div,
        )
        meta.sme_review_flag = flagged
        meta.sme_flag_reason = reason

    return meta


def analyse_text_only(
    text: str,
    response_latency_ms: Optional[int] = None,
) -> VoiceMetadata:
    """Extract text-only signals for WhatsApp text messages (no audio available)."""
    meta = VoiceMetadata(
        response_latency_ms=response_latency_ms,
        hesitation_count=count_hesitations(text),
        message_word_count=len(text.split()) if text else 0,
        text_valence=analyse_text_sentiment(text),
    )
    return meta


# ---------------------------------------------------------------------------
# Voice signal text (injected into LLM prompts)
# ---------------------------------------------------------------------------

def build_voice_signal_text(meta: VoiceMetadata) -> str:
    """Build a concise natural-language string for LLM prompt injection.

    Returns an empty string when no signals exceed their thresholds (common
    case — ordinary answers produce no signal text).
    """
    parts: list[str] = []

    # Timing
    if meta.pause_before_ms is not None and meta.pause_before_ms > 2000:
        parts.append(f"took {meta.pause_before_ms/1000:.1f}s to start speaking")
    if meta.response_latency_ms is not None and meta.response_latency_ms > 7_200_000:
        hours = meta.response_latency_ms / 3_600_000
        parts.append(f"replied {hours:.1f}h after the last question")

    # Speaking style
    if meta.speaking_rate_wpm is not None:
        if meta.speaking_rate_wpm < 80:
            parts.append(f"spoke slowly ({meta.speaking_rate_wpm:.0f} wpm vs ~130 avg)")
        elif meta.speaking_rate_wpm > 200:
            parts.append(f"spoke very quickly ({meta.speaking_rate_wpm:.0f} wpm)")
    if meta.energy_rms is not None and meta.energy_rms < 0.05:
        parts.append("spoke quietly (may indicate discomfort)")

    # Hesitation and brevity
    if meta.hesitation_count >= 3:
        parts.append(f"{meta.hesitation_count} hesitations detected")
    if meta.message_word_count > 0 and meta.message_word_count < 10:
        parts.append(f"very short reply ({meta.message_word_count} words)")

    # Pitch variability
    if meta.pitch_std_hz is not None and meta.pitch_std_hz > 40:
        parts.append("high pitch variability")

    # Text sentiment (VADER) — always available, primary signal for WhatsApp text
    if meta.text_valence is not None:
        if meta.text_valence < -0.3:
            parts.append(f"expressed negative sentiment (text valence={meta.text_valence:+.2f})")
        elif meta.text_valence > 0.5:
            parts.append(f"expressed strongly positive sentiment (text valence={meta.text_valence:+.2f})")

    # Acoustic emotion (voice channels only)
    if meta.acoustic_valence is not None:
        if meta.acoustic_valence < -0.3:
            parts.append(f"negative acoustic tone (valence={meta.acoustic_valence:+.2f})")
    if meta.acoustic_arousal is not None and meta.acoustic_arousal > 0.4:
        parts.append(f"elevated vocal arousal ({meta.acoustic_arousal:+.2f})")

    # SME divergence flag
    if meta.sme_review_flag and meta.sme_flag_reason:
        parts.append(f"⚠ text–acoustic divergence: {meta.sme_flag_reason}")

    if not parts:
        return ""

    return "Engagement signal: " + "; ".join(parts) + ". Consider this when deciding whether to probe deeper or move to the next topic."
