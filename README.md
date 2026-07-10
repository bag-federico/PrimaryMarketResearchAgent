# Primary Market Research Agent

An AI interviewer that conducts live qualitative research interviews — by voice in the browser, or asynchronously over WhatsApp — without a human moderator. Researchers define the topics; the agent asks, probes, adapts, and delivers a structured report the moment the session ends.

---

## The Business Problem

Qualitative research is the most powerful tool in a researcher's kit — but it doesn't scale. A trained moderator can run three or four interviews a day. Recruiting, scheduling, briefing, conducting, transcribing, and coding takes weeks. Most companies skip it and rely on surveys that tell them *what* customers chose, never *why*.

This platform removes every bottleneck between a research question and a structured insight.

---

## What It Does

A researcher enters their topics — brand perception, pricing sensitivity, purchase drivers, unmet needs — and clicks Start. The agent handles everything else:

- Introduces itself naturally and begins the interview
- Asks follow-up questions when answers are thin
- Switches topics strategically as coverage builds
- Manages time and urgency without the researcher's involvement
- Generates a structured transcript report the moment the session ends

The researcher watches live: topic coverage building, transcripts scrolling, completeness scoring. They can override the active topic at any moment or stop the interview instantly.

Multiple completed interviews aggregate automatically into a cross-interview analysis: consensus findings, divergent views, and recurring themes — ready in minutes.

---

## Two Interview Channels

### Voice — browser-based, real-time

Respondents join via a browser link. No app download, no phone call. They speak; the agent listens, speaks back, and probes. The entire audio pipeline — voice activity detection, transcription, synthesis — runs locally. Nothing leaves the machine.

Ideal for: scheduled research sessions, concept tests, in-depth interviews.

### WhatsApp — asynchronous, at scale

The researcher sends an invite to a respondent's WhatsApp number. The respondent answers whenever they have a moment — a message here, a voice note there. The agent advances the interview one turn per reply, picking up exactly where it left off regardless of how much time has passed. Sessions survive server restarts. A report is generated when the budget is exhausted or the respondent opts out.

Ideal for: diary studies, distributed panels, hard-to-reach respondents, markets where WhatsApp is the primary communication channel.

Both channels share the same LangGraph interview graph. Topic coverage logic, probing behavior, urgency management, and report generation are identical.

---

## Business Value

| Value Driver | Impact |
|---|---|
| **60–80% cost reduction** | No moderators to hire, brief, schedule, or debrief. Every session runs autonomously at consistent quality |
| **Days to minutes** | Structured findings are ready the moment an interview ends — not after days of transcription and coding |
| **Unlimited parallel sessions** | The same agent, the same quality, zero marginal cost per additional interview. Run 50 sessions simultaneously |
| **Zero interviewer bias** | Questions are generated from coverage gaps and conversation history — not personal judgment or leading phrasing |
| **Real-time course correction** | Researchers watch topic coverage build live and can override the agent's focus at any moment |
| **Reach respondents where they are** | WhatsApp channel meets respondents on the channel they already use — no links to click, no apps to install |
| **Async fits real schedules** | WhatsApp interviews complete over hours or days. Respondents answer between meetings, on commutes, at their own pace |
| **Full data privacy (voice channel)** | All STT, TTS, and LLM inference run locally. No audio or transcript leaves the machine |
| **Acoustic emotion + bias detection** | Per-turn valence/arousal scores flag text–acoustic divergence for SME review — catching social-desirability masking that text-only analysis misses |
| **SME time compression** | Researchers review only the 3–5 flagged turns per session where signals conflict, not 30+ minutes of transcript |

---

## Use Cases

### Specialty Consumer Research
Interview 30 pet food buyers about premium brand perception, ingredient trust, and pricing willingness in a single afternoon. The agent probes each respondent differently based on their answers. Aggregated findings identify which quality signals drive purchase and which price points trigger hesitation.

### Post-Purchase Depth
A customer completes an order. Within minutes, a WhatsApp interview invitation arrives — asking not "rate your experience 1–5" but "walk me through what drove you to choose us today." The agent probes switching triggers, comparison criteria, and unmet expectations. The result is a verbatim understanding of the purchase decision.

### Concept and Pricing Tests
Upload a brief and run 20 respondent interviews over 24 hours. The agent asks about willingness to pay, perceived value, and competitor comparisons — adjusting its probing based on each answer. Coverage gaps across the panel are visible in real time.

### Win / Loss at Scale
When a deal closes or is lost, the agent conducts a structured interview with the relevant stakeholder automatically. No rep self-reporting. Aggregated findings reveal which objections kill deals and which value props convert.

### Churn Diagnosis
When a customer goes dormant, a WhatsApp message opens a conversation: what changed, what alternatives they considered, what would have kept them. A dropout pattern — identified across 50 churned accounts — is more actionable than a cancellation dropdown.

### Post-Support Resolution
After a complex ticket is resolved, a 5-minute interview captures: was the resolution satisfactory, what could have been clearer, was there an underlying need the ticket didn't surface. Support teams receive product feedback with specific friction points named.

---

## Acoustic Emotion + Signal Divergence (Phase 45)

The platform now captures **how** respondents say things, not just what they say. Every voice turn and WhatsApp voice note is analysed for paralinguistic signals that text alone cannot carry:

| Signal | Source | What it captures |
|---|---|---|
| Pitch (F0 mean + variance) | Audio | Uncertainty (rising intonation), emphasis, stress |
| Speaking rate (wpm) | Audio + transcript | Deliberate answers (slow) vs. rehearsed/disengaged (fast) |
| RMS energy | Audio | Quiet speech may indicate discomfort; emphasis = louder |
| Pause before response | VAD timing | Long pause after a question → topic is sensitive or unexpected |
| Hesitation markers | Transcript | "um", "uh", "you know", "I guess" — uncertainty signals |
| **Valence** (−1 to +1) | audEERING wav2vec2 | Acoustic positivity/negativity of tone |
| **Arousal** (−1 to +1) | audEERING wav2vec2 | Calm to excited/stressed |
| **Dominance** (−1 to +1) | audEERING wav2vec2 | Submissive to assertive |
| Text sentiment | VADER | Linguistic positivity/negativity of words |
| **Text–acoustic divergence** | Computed | When acoustic and text signals disagree |

### Why divergence matters more than the label

Acoustic emotion labels ("angry", "happy") are unreliable in isolation — the same vocal pattern means different things in different cultural and conversational contexts. The platform uses **acoustic–text divergence** as a **triage flag for SME review** instead:

> If a respondent says positive words but their tone is high-arousal / low-valence, they may be suppressing negative sentiment (social-desirability bias) — a critical signal in brand perception research.

The flag is never used to override the researcher's interpretation — it surfaces turns that warrant a second human look. Flagged turns are retrievable via `GET /api/analysis/sme-review`, ordered by divergence score.

**Typical SME-flagged patterns:**
- Positive words (`text_valence > +0.2`) + negative acoustic tone (`acoustic_valence < −0.1`) → possible masking
- Positive words + high vocal arousal (`arousal > +0.35`) → stress behind positive framing
- Divergence above 0.50 regardless of direction → ambiguous signal, human review required

This approach is consistent with the platform's "don't let one signal source drive conclusions unchecked" design principle — the same principle behind multi-cluster centroid comparison in the trend tracker.

### Business value of acoustic analysis

| Pain point | How acoustic signals address it |
|---|---|
| **Social-desirability bias** | Respondents say what they think the researcher wants to hear. Positive words + stressed tone flags the divergence for review |
| **Silent disengagement** | Low energy, fast pace, few words — detectable before the respondent drops out, enabling a real-time probe pivot |
| **Sensitive topic detection** | Long pre-response pauses (> 2s) after specific questions identify which topics are emotionally loaded — even when the verbal answer is brief |
| **SME time allocation** | Instead of reviewing 30 transcripts, a researcher reviews the 4 flagged turns where signals diverge — 10× faster qualitative QA |
| **Longitudinal signal tracking** | Acoustic features stored per turn enable trend analysis: is arousal increasing across a panel as a pricing topic is introduced? |

WhatsApp text messages also benefit: response latency (time between agent question and respondent reply) is stored per turn. Long delays on specific questions reveal hesitation without any audio.

---

## How It Works

### Voice channel

```
Researcher Control Room          Respondent Browser
  topics, start, stop            joins via link, speaks
        │                               │
        └──── WebSocket ────────────────┤
                                        │
                    FastAPI Backend     │
                    ├── REST API        │
                    └── LiveKit Agent ──┤
                          │
                    Silero VAD (speech detection)
                    Whisper STT (local transcription)
                    LLM (LM Studio, local)
                    KokoroTTS (local synthesis)
```

### WhatsApp channel

```
Researcher
  kickoff_whatsapp.py (phone + topics)
        │
        ▼
  Session created in SQLite
  Freeform invite sent via Twilio
        │
        ▼ respondent replies START
  First AI question generated + sent
        │
        ▼ respondent replies (text or voice note)
  Webhook fires → background task
  Checkpoint loaded from SQLite
  Graph advances one turn
  Next question sent
        │
        ▼ (loop, survives restarts)
  Turn budget exhausted or graph ends
  Report written to disk
```

### Interview intelligence (shared across both channels)

Each turn, the LangGraph graph runs two LLM calls:

1. **Evaluator** — reads the respondent's answer, updates topic coverage status (unaddressed / partially covered / fully covered), scores completeness (0–100), and decides whether to probe or move on.

2. **Interviewer** — reads coverage status, time elapsed, probing directives, and conversation history to generate the next question. Urgency escalates automatically as the time or turn budget runs down.

Coverage never downgrades. Probing is graded — thin answers get direct follow-ups, partial answers get gentle ones, adequate answers move the conversation forward.

---

## Researcher Control Room

The web dashboard gives researchers a live view of every voice session:

| Panel | What it shows |
|---|---|
| **Topic Coverage Map** | Per-topic status tiles: grey (not started), amber (partial), green (covered) with confidence score |
| **Transcription Feed** | Full conversation scrolling in real time, role-labelled. Each respondent bubble shows a **VoiceSignalBadge**: text sentiment emoji + score, acoustic valence (voice/voice-note turns), word count, speaking rate, arousal flag, SME divergence flag |
| **Signal Strength Gauge** | Animated 0–100 score: response completeness × topic confidence |
| **Urgency HUD** | Ring + bar timer; color and pulse escalate normal → caution → urgent → wrap-up |
| **Coverage Digest** | Slide-in summary panel that auto-appears when the agent summarizes covered topics |
| **Speech Orb** | Respondent sees: indigo = agent speaking, dots = thinking, grey pulse = listening |
| **Topic Override** | Force the agent to any topic at any moment |
| **Instant Stop** | Stops interview and writes report in under 1 second |

---

## Architecture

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

### Key Files

| File | Purpose |
|---|---|
| `src/api/server.py` | FastAPI app factory, CORS, routers |
| `src/api/livekit_agent.py` | LiveKit agent: VAD, STT, TTS pipeline |
| `src/graph.py` | LangGraph compiled interview graph |
| `src/nodes.py` | Graph nodes: interviewer, evaluator, router |
| `src/schema.py` | InterviewState TypedDict and Pydantic models |
| `src/channels/whatsapp/turn_engine.py` | WhatsApp turn-by-turn graph advancement |
| `src/channels/whatsapp/webhook.py` | Twilio webhook: signature validation, dedup, fast-ack |
| `src/channels/whatsapp/sender.py` | Outbound: freeform and template messages |
| `src/persistence/checkpointer.py` | AsyncSqliteSaver singleton (WAL mode) |
| `src/persistence/wa_sessions.py` | Session lifecycle registry |
| `scripts/kickoff_whatsapp.py` | CLI: create session + send invite to a phone |
| `frontend/src/pages/ControlRoom.tsx` | Researcher dashboard |
| `frontend/src/pages/RespondentView.tsx` | Respondent interview UI |

---

## How to Run

```bash
# 1. LiveKit server (voice channel only)
./start-livekit.sh

# 2. FastAPI backend
uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000 --reload

# 3. React frontend
cd frontend && npm run dev

# 4. WhatsApp: run kickoff for a respondent
python3 scripts/kickoff_whatsapp.py +15550001234

# Run tests
python3 -m pytest tests/ --timeout=120 -q
```

### Environment Variables (`.env`)

| Variable | Purpose |
|---|---|
| `LM_STUDIO_URL` | OpenAI-compatible LLM endpoint |
| `DEFAULT_TOPICS` | Comma-separated default research topics |
| `WHATSAPP_CHANNEL_ENABLED` | Enable WhatsApp channel (`true`/`false`) |
| `WHATSAPP_MODE` | `echo` (sandbox test) or `interview` (live) |
| `WHATSAPP_INVITE_TEXT` | Freeform invite copy; `{topics}` substituted |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | Twilio credentials |
| `TWILIO_WHATSAPP_FROM` | Sender number e.g. `whatsapp:+14155238886` |
| `PUBLIC_BASE_URL` | Public HTTPS URL for Twilio webhook |
| `CHECKPOINT_DB_PATH` | SQLite checkpoint path (default: `./data/checkpoints.sqlite`) |
| `WHATSAPP_QUIET_HOURS` | Block template sends (`HH-HH`, e.g. `22-08`) |
| `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` | LiveKit credentials |
| `WHISPER_BIN` / `WHISPER_MODEL` | Local Whisper STT |
| `TTS_VENV_PYTHON` / `TTS_HELPER` | KokoroTTS subprocess |

---

## Status

**Voice channel:** production-ready for local deployment. Browser-based respondent interface with pre-join device setup, researcher control room with live transcription + per-turn voice signal badges, topic override, and instant transcript report on stop.

**WhatsApp channel:** live-validated (real phone sessions). Turn-by-turn async interview with SQLite persistence, freeform invite, text and voice-note input, per-phone serialized concurrency, idempotent webhook, quiet-hours guard. Voice notes analysed for acoustic emotion; text turns analysed for sentiment and hesitation. Analysis metadata shown in the WhatsApp session detail panel.

**Analysis layer:** paralinguistic features (pitch, energy, speaking rate, VADER sentiment, acoustic valence/arousal via audEERING) stored per turn in `interview_turns`. `POST /api/analysis/backfill-text-meta` populates text signals for pre-Phase-45 sessions.

Full technical detail: [plan.md](plan.md) · LangGraph internals: [docs/langgraph-arch-guide.md](docs/langgraph-arch-guide.md)

---

## License

MIT © Federico Baguear 2026. See [LICENSE](LICENSE).
