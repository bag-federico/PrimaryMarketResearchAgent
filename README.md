# Primary Market Research Voice Agent

An AI interviewer that conducts live spoken interviews in the browser — from opening questions through strategic probing to structured report generation — entirely in natural voice conversation, with no human moderator required.

---

## Executive Summary

The Primary Market Research Voice Agent is an autonomous AI interviewer that replaces human moderators in qualitative research. Respondents join through a browser link, select their microphone and speaker, and speak naturally — the agent listens, probes, adapts, and closes the interview on its own.

Researchers monitor every session live from a control room dashboard: watching topic coverage build in real time, reading transcripts as they form, and steering the interview by overriding the current topic at any moment. When the session ends, a structured transcript report is ready instantly.

Multiple interviews aggregate into cross-interview analyses identifying consensus findings, divergent views, and common themes — delivered in minutes, not weeks.

The entire pipeline runs **locally and privately**. No audio, no transcripts, and no respondent data leave the machine.

---

## Business Value

| Value Driver | Impact |
|---|---|
| **60–80% cost reduction** | No moderators to hire, brief, schedule, or debrief. Every interview runs autonomously at the same quality |
| **Browser-native for respondents** | No app download, no phone call, no technical setup. Respondents join via a link and speak naturally |
| **Eliminate interviewer bias** | Questions are generated from data — topic coverage gaps and conversation history — not personal judgment or leading phrasing |
| **Real-time course correction** | Researchers see topic coverage build live and can override the active topic at any moment via the control room |
| **Instant, structured output** | The transcript report is written the moment the interview ends — not after days of analyst work |
| **Unlimited scale** | The same agent, the same quality, zero marginal staffing cost per additional interview |
| **Full data privacy** | All voice processing (STT, TTS) and LLM inference run locally. Nothing is sent to third-party APIs |

---

## How It Works

```
Researcher                     Respondent (browser)
Control Room ◄── live state ─── LiveKit Room ◄── speaks
   │                                 │
   └── topic override               VAD detects speech
                                     │
                              Whisper transcribes
                                     │
                              LLM evaluates coverage
                                     │
                              LLM generates next question
                                     │
                              KokoroTTS synthesizes
                                     │
                              Agent publishes audio ──► Respondent hears
```

### Interview Flow

1. **Researcher sets up** — Opens the Control Room, enters research topics and duration, clicks Start. Shares a browser link with the respondent.
2. **Respondent joins** — Opens the link, selects microphone and speaker on the pre-join screen, clicks Join Interview. No app required.
3. **Greeting** — The agent introduces itself and explains the session. The Speech Orb shows the agent is speaking (indigo, with expanding rings).
4. **Question generation** — LLM analyzes conversation history, topic coverage gaps, and remaining time to generate the next question.
5. **Listening** — The Speech Orb shifts to a soft grey pulse. Silero VAD (neural voice activity detection) listens. Short pauses are held — the agent does not interrupt mid-sentence.
6. **Processing** — Animated thinking dots (`...`) appear while speech is transcribed (Whisper) and the next response is synthesized (KokoroTTS).
7. **Probing** — If an answer was thin, the agent asks a targeted follow-up. After exhausting probing, it moves to uncovered topics.
8. **Time management** — The agent tracks elapsed time and increases urgency as the budget runs low, shifting from exploration to ensuring remaining topics are covered.
9. **Stop or natural close** — The researcher can stop the interview at any moment. A Markdown transcript is written immediately. On natural close, a closing statement is spoken first.

---

## Capabilities

### Voice & Audio
- **WebRTC audio** via LiveKit — browser-native mic capture and speaker playback, no plugins
- **Neural VAD** (Silero) with 1.5-second silence threshold — holds through natural pauses without cutting off respondents mid-sentence
- **High-quality TTS** via KokoroTTS (MLX, local) — natural pacing and prosody; falls back to macOS `say` if unavailable
- **Whisper STT** — local transcription, no data sent externally
- **Echo suppression** — VAD is muted during TTS playback to prevent the agent's own voice from being queued as a respondent answer
- **Device selection** — Respondents choose their microphone and speaker before joining; selections applied immediately on connect

### Interview Intelligence
- **Dynamic question generation** — LLM adapts questions to each respondent's conversation history, not a fixed script
- **Intelligent probing** — Detects shallow or incomplete answers and asks targeted follow-ups; switches topics when a respondent is exhausted on a subject
- **Topic coverage tracking** — Monitors progress across all research topics with confidence scoring
- **Strategic topic selection** — Prioritizes uncovered topics, balances turn counts, respects configurable priority ordering
- **Graduated urgency** — Shifts tone and focus as time runs low (normal → caution → urgent → wrap-up)
- **Configurable topic templates** — Define per-topic sub-questions, minimum turns, and priority order in YAML

### Researcher Control Room
- **Live topic coverage map** — Visual progress across all research areas, updated after each respondent turn
- **Live transcription feed** — Full conversation as it happens, role-labelled (Interviewer / Respondent)
- **Signal Strength gauge** — Animated circular score (0–100) reading response completeness and topic confidence; color-coded Low / Moderate / Good / Strong
- **Urgency HUD** — Dual ring-and-bar timer showing elapsed vs. allocated minutes; ring color and pulse speed escalate through normal → caution → urgent → wrap-up
- **Coverage Digest panel** — Slide-in sidebar triggered on conversation summary updates; topic status tiles (green fully covered / yellow partially covered / grey not started) with auto-collapse after 10 seconds
- **Topic override** — Force the agent to focus on a specific topic at any moment
- **Respondent link** — One-click share with the interview link next to the active interview ID
- **Instant stop** — Stop Interview writes the transcript report immediately and shows a green confirmation banner

### Speech Orb (Respondent UI)
A real-time visual indicator that tells the respondent exactly what to do:

| Orb State | Appearance | Meaning |
|---|---|---|
| **Speaking** | Indigo gradient, expanding rings | Agent is talking — listen |
| **Thinking** | Grey, animated `...` dots | System is processing — wait |
| **Listening** | Soft grey, breathing pulse | Respondent's turn — speak |
| **Idle** | Static neutral grey | Interview not yet started |

### Reporting
- **Instant Markdown transcript** — Written the moment the interview ends or is stopped; includes topic coverage status and full conversation
- **Executive summary** — Auto-generated section capturing the key decision drivers and findings from the respondent's answers
- **Key quotes** — Verbatim pull-quotes from the respondent extracted directly into the report
- **Unanswered / follow-up items** — Topics or probes the respondent did not address, flagged explicitly for analyst review
- **Aggregated cross-interview report** — Consensus findings, divergent views, common themes across multiple sessions
- **JSON export** — Machine-readable parallel to the Markdown for downstream analysis pipelines

---

## Capturing Customer Insights After Interactions

Beyond planned market research studies, this platform is purpose-built for **capturing qualitative insight at any customer touchpoint** — where traditional surveys collect ratings but miss the reasoning behind them.

### Post-Purchase Depth
A customer completes an order. Within minutes, an automated interview invitation lands — asking not "rate your experience 1-5" but "walk me through what drove you to choose us today." The agent probes for: switching triggers, comparison criteria, confidence moments, and unmet expectations. The result is a verbatim understanding of the purchase decision — not a satisfaction score.

**Ideal for:** e-commerce, SaaS trial conversion, high-consideration B2B purchases.

### Post-Onboarding Discovery
Three days after a new customer completes onboarding, the agent conducts a 10-minute interview: What did they find confusing? What was missing? What would they tell a colleague? Structured findings are available to the customer success team before the week-one check-in call — with specific friction points identified by name.

**Ideal for:** SaaS platforms, financial products, enterprise software.

### Churn Prevention Signal
When a customer cancels or goes dormant, an interview captures the real reason — not a dropdown selection. The agent probes around: what changed, what competitors were considered, what would have kept them. Aggregated across multiple churned accounts, this reveals which failure modes are systematic.

**Ideal for:** subscription businesses, membership organizations, recurring revenue models.

### Post-Support Resolution
After a complex support ticket is resolved, a 5-minute interview captures: was the resolution satisfactory, what could have been clearer, was there an underlying need the ticket didn't surface? Support teams receive actionable product feedback, not just a thumbs-up/thumbs-down rating.

**Ideal for:** any business with a support team, especially where tickets reveal product gaps.

### Event and Content Feedback
After a webinar, conference session, or content download, an interview goes deeper than an NPS survey: What resonated? What was missing? What action will you take? This turns passive content consumption into structured insight — identifying which messages land and which fall flat.

**Ideal for:** B2B marketing, demand generation, event teams.

### Win/Loss Analysis at Scale
When a deal closes or is lost, the agent conducts a structured win/loss interview with the relevant stakeholder. No more relying on reps to self-report. Aggregated findings reveal consistent patterns: which objections kill deals, which competitor is taking accounts, which value props convert.

**Ideal for:** B2B sales organizations, revenue operations.

### Employee and Team Pulse
Quarterly employee pulse interviews — structured around engagement, manager effectiveness, and growth — surface the reasoning behind scores that aggregate surveys flatten. Researchers review aggregated findings with specific topic coverage and verbatim themes, not just average ratings.

**Ideal for:** HR, people operations, culture programs.

### What the Agent Produces After Every Interaction

Regardless of the touchpoint, every completed interview generates the same structured output immediately:

| Output | Content |
|---|---|
| **Executive summary** | 2–3 sentence synthesis of the respondent's core position and key drivers |
| **Topic findings** | Per-topic narrative of what was said, how completely, and with what confidence |
| **Key quotes** | Verbatim pull-quotes extracted from the transcript — ready for slide decks and reports |
| **Unanswered items** | Topics the respondent didn't reach — flagged for follow-up or next-round research |
| **Coverage status** | Per-topic: fully covered / partially covered / not started |
| **Aggregated view** | When multiple sessions run, cross-interview consensus and divergent patterns |

---

## Commercialization Opportunities

| Opportunity | Description |
|---|---|
| **Product research** | Replace focus groups for concept validation. Interview 20–30 target users autonomously — structured findings in hours instead of weeks |
| **Pricing studies** | Conduct willingness-to-pay interviews at scale. Track pricing sensitivity across segments, surface optimal price points and value drivers |
| **Brand perception** | Map brand associations and positioning gaps. Compare perceived versus intended identity across respondent segments |
| **Competitive intelligence** | Understand how respondents frame competitive choices. Surface unmet needs, switching triggers, and competitor perception |
| **Concept testing** | Validate messaging, packaging, or positioning. Iterate based on live coverage data across multiple concepts |
| **Customer discovery** | Replace 1:1 discovery calls for early-stage products. Interview 50+ prospects to identify patterns before committing to a roadmap |
| **Post-interaction capture** | Automate qualitative insight collection at every customer touchpoint — purchase, onboarding, support resolution, churn |
| **Win/loss program** | Scale structured win/loss interviews without interviewer bandwidth limits |

---

## Architecture

The backend is a FastAPI server exposing REST and WebSocket endpoints. Interview audio runs through LiveKit WebRTC — the agent joins the same room as the respondent as a participant, subscribing to the respondent's microphone track and publishing TTS audio. The LangGraph-compiled interview graph drives the conversation state across turns.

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
                     └── LiveKit Agent (livekit_agent.py)
                                   │
                            LiveKit Server (port 7880)
                            ┌──────┴──────┐
                       Silero VAD    WebRTC Audio
                       Whisper STT
                       KokoroTTS
                       LangGraph LLM
```

### Frontend Component Map

| Component | Purpose |
|---|---|
| `ControlRoom.tsx` | Researcher dashboard — topics input, start/stop, live state |
| `RespondentView.tsx` | Respondent interview room — LiveKit audio, Speech Orb |
| `RespondentLanding.tsx` | Pre-join flow — device selection, session ID entry |
| `SpeechOrb.tsx` | 4-state animated orb: speaking / thinking / listening / idle |
| `TopicCoverageMap.tsx` | Per-topic progress visualization in researcher view |
| `TranscriptionFeed.tsx` | Live transcript scrolling feed, role-labelled |
| `CompletenessScore.tsx` | Animated circular gauge — signal strength 0–100 |
| `UrgencyHUD.tsx` | Ring + bar timer with urgency-driven color and pulse |
| `CoverageDigest.tsx` | Slide-in sidebar — topic status tiles + conversation summary |
| `InterviewControls.tsx` | Start / Stop interview buttons wired to backend |
| `ConnectionStatus.tsx` | WebSocket connection health indicator |

Full technical implementation details are in [plan.md](plan.md). LangGraph architecture is in [docs/langgraph-arch-guide.md](docs/langgraph-arch-guide.md).

---

## Status

**176 tests passing** (unit, integration, and full E2E with LiveKit). The system is production-ready for local deployment:

- Browser-based respondent interface with pre-join device setup
- Researcher control room with live transcription, topic override, signal strength gauge, and urgency HUD
- Coverage Digest panel with auto-collapsing topic tiles and conversation summary
- Instant transcript report on interview stop — including executive summary, key quotes, and unanswered items
- Neural VAD with 1.5s silence threshold for natural conversation
- Full echo suppression between TTS and mic capture
- All voice processing and LLM inference running locally

---

## License

Internal use only.
