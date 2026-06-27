"""TTS helper — runs in Python 3.12 venv, called via subprocess."""
import sys
import numpy as np
import soundfile as sf

from kokoro_mlx import KokoroTTS


def synthesize(text: str, voice: str = "af_heart", speed: float = 1.0,
               sample_rate: int = 24000, out_path: str | None = None) -> bytes:
    with KokoroTTS.from_pretrained() as tts:
        result = tts.generate(text, voice=voice, speed=speed, sample_rate=sample_rate)
    audio: np.ndarray = result.audio  # float32 numpy array
    if out_path:
        sf.write(out_path, audio, sample_rate)
    return audio.tobytes()


if __name__ == "__main__":
    # CLI: tts_helper.py <text> [voice] [speed] [output.wav]
    text = sys.argv[1]
    voice = sys.argv[2] if len(sys.argv) > 2 else "af_heart"
    speed = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    out_path = sys.argv[4] if len(sys.argv) > 4 else None

    audio_bytes = synthesize(text, voice=voice, speed=speed, out_path=out_path)
    sys.stdout.buffer.write(audio_bytes)
