# Primary Market Research Agent

An AI interview platform that conducts qualitative research — by voice in the browser or asynchronously over WhatsApp — and synthesizes the conversations into decision-grade findings without a human moderator.

---

## Part of a Series

> *"Agentic AI applications are becoming a commodity layer — anyone can spin one up. The differentiator is turning what these agents observe into insight that steers real business decisions. Each project in this series builds an agentic system as an instrument for strategic intelligence, not as a product in itself."*

This project tests one specific claim in that thesis: can an AI agent not just conduct qualitative interviews at scale, but synthesize them into structured findings with enough signal fidelity to replace — not just speed up — a trained human moderator?

---

**Disclaimer:** This is a personal, independent project developed on my own time and equipment. It is not affiliated with, sponsored by, or connected to my current or any previous employer, and does not use or reference any employer data, systems, or confidential information. All views, code, and content here are my own.

---

## Why I Built It

Qualitative research is the most powerful tool in a researcher's kit and the one that scales worst. A trained moderator runs three or four interviews a day. Recruiting, scheduling, briefing, conducting, transcribing, and coding takes weeks per study. Most teams skip it and rely on surveys that tell them what customers chose, never why.

The interesting problem is not automating the collection — LLMs can hold a coherent interview. The interesting problem is what happens after: can the system turn 20 conversations into a finding a business team can actually act on, with enough structure and confidence to replace the coding and synthesis a human researcher would otherwise do? That's what this project is about.

---

## From Signal to Insight

This is the section the project lives or dies by. Collecting interviews at scale is commodity-layer work. The synthesis mechanics are the differentiator.

### Coverage scoring

Each topic is tracked by an LLM **Evaluator** node that updates status per turn: `unaddressed → partially covered → fully covered`, with a 0–100 completeness score. Coverage never downgrades. Probing is graded: thin answers get direct follow-ups, partial answers get gentle probes, adequate answers move the conversation forward. The agent consistently reaches full coverage on the topics that matter and doesn't waste turns on topics already addressed.

### Cross-session consensus and divergence

Completed turns are embedded and clustered across sessions. The clustering layer surfaces:

- **Consensus findings** — responses from different respondents grouping around the same centroid. Shared view; confidence scales with cluster density and size.
- **Divergent views** — two or more tight clusters on the same topic. A real split in perception or preference, not noise.
- **Fringe responses** — low-similarity fragments outside any cluster. Outliers or emerging perspectives flagged for the researcher to inspect.

### Acoustic–text divergence (SME triage)

Every voice turn is scored on two independent channels: acoustic sentiment (valence, arousal via audEERING wav2vec2) and text sentiment (VADER). When these channels disagree significantly (divergence > 0.5), the turn is flagged for SME review.

This catches what text-only analysis misses: a respondent saying positive words in a high-arousal, low-valence tone — the acoustic signature of social-desirability masking. Researchers review the 3–5 flagged turns per session where signals conflict, not 30 minutes of transcript. The flag is a triage prompt, not an emotion label; the researcher's judgment makes the call.

WhatsApp text turns also track **response latency** — time between the agent's question and the respondent's reply. Long delays on specific questions reveal hesitation without any audio.

### Unanswered items and gap detection

At session end, any topic still at `unaddressed` or `partially covered` is listed in the report's gap section. Across sessions, recurring gaps — topics consistently avoided or superficially addressed — are distinguishable from one-off gaps (respondent ran out of time or went off-script).

---

## Two Interview Channels

### Voice — browser-based, real-time

Respondents join via a browser link, no app required. They speak; the agent listens, responds, and probes. The full audio pipeline — Silero VAD, Whisper STT, KokoroTTS — runs locally. Nothing leaves the machine.

### WhatsApp — asynchronous, at scale

The researcher sends an invite to a respondent's WhatsApp number. The respondent answers over minutes, hours, or days — text or voice note. The agent picks up exactly where it left off, regardless of how much time has passed or how many process restarts have occurred.

Both channels share the same LangGraph interview graph. Topic coverage logic, probing behavior, urgency escalation, and report generation are identical.

---

## How It Works

### Architecture

```
Researcher Browser               Respondent Browser
  /researcher/:id                  /interview/:id
       │                                │
  Control Room                   RespondentView
  (topics, start, stop)          (SpeechOrb, device setup)
       │                                │
       └──── WebSocket (/ws/researcher) ◄─────┐
                                              │
                     FastAPI Backend (port 8000)
                     ├── REST: /api/interviews/livekit
                     ├── WS:  /ws/researcher/{id}
                     ├── LiveKit Agent (livekit_agent.py)
                     └── WhatsApp Webhook (/api/webhooks/twilio/whatsapp)
                                   │                    │
                            LiveKit Server       Twilio / WhatsApp
                            (port 7880)          (async turns)
                            ┌──────┴──────┐            │
                       Silero VAD    WebRTC Audio  SQLite checkpoint
                       Whisper STT               (AsyncSqliteSaver)
                       KokoroTTS
                       LangGraph LLM
```

### Interview intelligence

Each turn runs two LLM calls:

1. **Evaluator** — reads the respondent's answer, updates topic coverage status, scores completeness (0–100), and decides whether to probe or advance.
2. **Interviewer** — reads coverage status, time elapsed, probing directives, and conversation history to generate the next question. Urgency escalates automatically as the turn or time budget runs down.

### Researcher dashboard

The control room gives a live view of every voice session:

- **Topic Coverage Map** — per-topic status tiles: grey (not started), amber (partial), green (covered) with completeness score
- **Transcription Feed** — full conversation in real time; each respondent bubble shows text sentiment, acoustic valence (voice turns), word count, speaking rate, and SME divergence flag
- **Signal Strength Gauge** — 0–100 score: response completeness × topic confidence
- **Urgency HUD** — ring + bar timer; color and pulse escalate normal → caution → urgent → wrap-up
- **Topic Override** — force the agent to any topic at any moment
- **Instant Stop** — stops the interview and writes the report in under 1 second

### Key files

| File | Purpose |
|---|---|
| `src/api/server.py` | FastAPI app factory, CORS, routers |
| `src/api/livekit_agent.py` | LiveKit agent: VAD, STT, TTS pipeline |
| `src/graph.py` | LangGraph compiled interview graph |
| `src/nodes.py` | Graph nodes: interviewer, evaluator, router |
| `src/channels/whatsapp/turn_engine.py` | WhatsApp turn-by-turn graph advancement |
| `src/channels/whatsapp/webhook.py` | Twilio webhook: signature validation, dedup, fast-ack |
| `src/persistence/checkpointer.py` | AsyncSqliteSaver singleton (WAL mode) |
| `frontend/src/pages/ControlRoom.tsx` | Researcher dashboard |
| `frontend/src/pages/RespondentView.tsx` | Respondent interview UI |

---

## What I Learned

**The collection layer is not the hard problem.** Getting an LLM to hold an adaptive, topic-tracking interview is tractable once you give it structured state — coverage status, completeness scores, probing directives. The hard problem is synthesis: turning 20 conversations into a finding with enough confidence and structure to be useful to a decision-maker. That required more design thinking than the LLM parts.

**Async conversation state is underrated complexity.** The WhatsApp channel forced precise thinking about what "conversation" means across a 24-hour window with process restarts. LangGraph's checkpoint-based persistence was the right tool, but wiring it to an async webhook pattern — debounce, per-phone locks, graph resumption from stored state — required more care than the model calls.

**Acoustic–text divergence is more useful than acoustic sentiment alone.** Raw emotion labels from speech models are noisy and culturally variable. Using divergence between text and acoustic channels as a triage flag — rather than a label to act on — gave researchers something actionable: a ranked list of turns where the signals don't agree, not a probability that a respondent was "happy."

**What's next:** longitudinal tracking across research waves (same topics, different time periods); confidence scoring at the finding level across sessions (not just individual turns); richer gap detection that distinguishes "topic avoided" from "topic exhausted."

---

## How to Run

```bash
# 1. LiveKit server (voice channel only)
./start-livekit.sh

# 2. FastAPI backend
uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000 --reload

# 3. React frontend
cd frontend && npm run dev

# 4. WhatsApp: send invite to a respondent
python3 scripts/kickoff_whatsapp.py +15550001234

# Tests
python3 -m pytest tests/ --timeout=120 -q
```

### Environment variables (`.env`)

| Variable | Purpose |
|---|---|
| `LM_STUDIO_URL` | OpenAI-compatible LLM endpoint |
| `DEFAULT_TOPICS` | Comma-separated default research topics |
| `WHATSAPP_CHANNEL_ENABLED` | Enable WhatsApp channel (`true`/`false`) |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | Twilio credentials |
| `TWILIO_WHATSAPP_FROM` | Sender number e.g. `whatsapp:+14155238886` |
| `PUBLIC_BASE_URL` | Public HTTPS URL for Twilio webhook |
| `CHECKPOINT_DB_PATH` | SQLite checkpoint path (default: `./data/checkpoints.sqlite`) |
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | LiveKit credentials |
| `WHISPER_BIN` / `WHISPER_MODEL` | Local Whisper STT |
| `TTS_VENV_PYTHON` / `TTS_HELPER` | KokoroTTS subprocess |

---

## Status

**Voice channel:** production-ready for local deployment. Browser-based respondent interface with pre-join device setup, researcher control room with live transcription and per-turn voice signal badges, topic override, and instant report on stop.

**WhatsApp channel:** live-validated. Turn-by-turn async interview with SQLite persistence, text and voice-note input, per-phone serialized concurrency, quiet-hours guard, and acoustic + text sentiment analysis per turn shown in the session detail panel.

**Analysis layer:** paralinguistic features (pitch, energy, speaking rate, VADER sentiment, acoustic valence/arousal via audEERING) stored per turn in `interview_turns`. Cross-session clustering and trend analysis via `/api/analysis/`.

Full technical detail: [plan.md](plan.md) · LangGraph internals: [docs/langgraph-arch-guide.md](docs/langgraph-arch-guide.md)

---

## License

MIT © Federico Baguear 2026. See [LICENSE](LICENSE).
