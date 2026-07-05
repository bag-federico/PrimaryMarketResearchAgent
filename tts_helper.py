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
    # CLI: tts_helper.py [--text TEXT] [voice] [speed] [output.wav]
    args = sys.argv[1:]
    text = None
    idx = 0
    if args and args[0] == "--text":
        text = args[1]
        idx = 2
    else:
        text = args[0] if args else ""
        idx = 1
    voice = args[idx] if idx < len(args) and not args[idx].startswith("-") else "af_heart"
    speed = float(args[idx + 1]) if idx + 1 < len(args) and not args[idx + 1].startswith("-") else 1.0
    out_path = args[idx + 2] if idx + 2 < len(args) else None

    audio_bytes = synthesize(text, voice=voice, speed=speed, out_path=out_path)
    sys.stdout.buffer.write(audio_bytes)
