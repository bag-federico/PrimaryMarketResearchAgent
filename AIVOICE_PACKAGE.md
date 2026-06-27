# aivoice — Local Voice Assistant Pipeline

A reusable Python package that provides a complete speech-to-speech pipeline: microphone input → transcription → LLM response → voice output, all running locally.

## Architecture

```
User speaks → Whisper.cpp (STT) → LLM (Qwen via LM Studio) → Kokoro MLX (TTS) → User hears response
                                                ↑
                                    Language detected auto-selects voice
```

## Installation

### 1. Install the Python package

```bash
pip install /Users/federicobaguear/AIVoice
```

### 2. Copy assets to project root

```bash
cp -r /Users/federicobaguear/AIVoice/models/ .
cp /Users/federicobaguear/AIVoice/tts_helper.py .
cp -r /Users/federicobaguear/AIVoice/tts_venv/ .
```

### 3. Install whisper.cpp CLI

```bash
brew install whisper.cpp
```

### 4. Configure paths in `.env`

The aivoice_engine config checks env vars first, then falls back to defaults relative to the package directory.
Since the package is pip-installed (in site-packages), the defaults won't find project-local assets.

Set these in your `.env` (see `.env.example`):

```env
WHISPER_BIN=/opt/homebrew/Cellar/whisper-cpp/1.9.1/bin/whisper-cli
WHISPER_MODEL=/Users/federicobaguear/PrimaryMarketResearchAgent/models/small.bin
TTS_VENV_PYTHON=/Users/federicobaguear/PrimaryMarketResearchAgent/tts_venv/bin/python3
TTS_HELPER=/Users/federicobaguear/PrimaryMarketResearchAgent/tts_helper.py
```

## Dependencies

| Asset | Description |
|-------|-------------|
| `tts_helper.py` | Kokoro MLX subprocess runner (CLI: `tts_helper.py <text> [voice] [speed] [output.wav]`) |
| `tts_venv/` | Python 3.12 virtualenv with `kokoro_mlx` installed |
| `models/small.bin` | Multilingual Whisper.cpp model (not `.en.bin`) |
| LM Studio | Running on `localhost:1234` serving an OpenAI-compatible LLM |
| whisper.cpp | CLI binary (`whisper-cli`) installed via Homebrew |

## Package API Reference

### `WhisperCppSTT(tts=None)`

Custom STT backed by whisper.cpp. Non-streaming, processes VAD-segmented audio chunks.

- `tts` — Optional KokoroMLXTTS instance. When linked, detected language auto-switches the TTS voice.

### `KokoroMLXTTS()`

Custom TTS backed by Kokoro MLX via subprocess. Streaming-capable.

- `set_voice(voice: str)` — Change voice name (e.g., `"ef_dora"` for Spanish).
- `synthesize(text)` — Synthesize full text, returns ChunkedStream.
- `stream()` — Returns SynthesizeStream for token-by-token input.

### `create_agent(stt, tts, *, instructions=None, llm=None, vad=None) → Agent`

Factory that builds a LiveKit Agent.

- `stt` — WhisperCppSTT instance (required).
- `tts` — KokoroMLXTTS instance (required).
- `instructions` — System prompt. Defaults to `config.DEFAULT_INSTRUCTIONS`.
- `llm` — Custom LLM. Defaults to OpenAI LLM pointing to LM Studio.
- `vad` — VAD. Defaults to Silero VAD.

### Config constants (from `aivoice_engine.config`)

All values listed in the Environment Variables table above are also accessible as module-level constants:

```python
from aivoice_engine.config import VOICE_MAP, DEFAULT_VOICE, TTS_SAMPLE_RATE
```

### `AIVoiceInterface` — Sync voice I/O (used by `VOICE_MODE=real`)

The synchronous voice interface used by LangGraph-based apps. Does NOT use LiveKit.

- **TTS**: Runs `tts_helper.py` as a subprocess → writes WAV → plays via `sounddevice`
- **STT**: Records mic with VAD via `sounddevice` → writes WAV → runs `whisper-cli`
- **Voice switching**: Auto-detects language from whisper.cpp stderr, updates Kokoro voice

```python
from src.voice_interface import get_voice_interface

voice = get_voice_interface()  # VOICE_MODE=real → AIVoiceInterface
voice.speak("Hello, how can I help?")
response = voice.listen_and_transcribe()
```

**Note**: Do NOT use `KokoroMLXTTS.stream()` or `WhisperCppSTT` from sync code — they are LiveKit async classes requiring an event loop.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LM_STUDIO_URL` | `http://localhost:1234/v1` | LLM server endpoint |
| `LLM_MODEL` | `qwen` | Model name to request |
| `LLM_API_KEY` | `lm-studio` | API key for LLM server |
| `WHISPER_BIN` | `/opt/homebrew/.../whisper-cli` | Path to whisper.cpp binary |
| `WHISPER_MODEL` | `../models/small.bin` | Path to multilingual Whisper model |
| `TTS_VENV_PYTHON` | `../tts_venv/bin/python3` | Path to Kokoro venv Python |
| `TTS_HELPER` | `../tts_helper.py` | Path to TTS helper script |
| `AGENT_INSTRUCTIONS` | (default prompt) | System prompt for the agent |
| `DEFAULT_VOICE` | `af_heart` | Default Kokoro voice |

## Supported Languages

The STT auto-detects language and switches the TTS voice accordingly:

| Language Code | Voice |
|---------------|-------|
| en | af_heart |
| es | ef_dora |
| fr | ff_siwis |
| de | aw_jodie |
| it | if_sara |
| ja | cn_xiaoxiao |
| zh | cn_yunjian |

## Troubleshooting

**"There is no current event loop in thread 'MainThread'"** — The `AIVoiceInterface` in `src/voice_interface.py` was previously using LiveKit's async `KokoroMLXTTS.stream()` from sync code. This has been fixed to use direct subprocess calls. If you see this error, ensure you have the latest `src/voice_interface.py`.

**"tts_helper.py failed"** — Ensure `tts_venv` has `kokoro_mlx` installed and Python 3.12.

**"whisper.cpp failed"** — Ensure the model file is multilingual (`small.bin`, not `small.en.bin`).

**"LLM Error"** — Verify LM Studio is running on the configured URL (`localhost:1234` by default).

**Import errors** — Ensure `livekit-agents`, `livekit-plugins-openai`, `livekit-plugins-silero`, `numpy`, `soundfile`, `sounddevice` are installed.

**No microphone input** — Check macOS Privacy > Microphone permissions for the Python interpreter.

**No audio/text shown after starting** — Ensure `VOICE_MODE=real` in `.env` (or pass `--voice real`). In real mode, TTS plays audio to speakers and the `[AI]` prefix shows the spoken text in the terminal. If the first TTS call is slow (~4s), the model downloads from HuggingFace on first use.

**"module 'sounddevice' has no attribute 'ticks_per_second'"** — Older sounddevice versions don't have `ticks_per_second()`. Ensure you have a recent version: `pip install --upgrade sounddevice`.
