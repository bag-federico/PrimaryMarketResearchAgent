# User Manual — Primary Market Research Agent

This manual covers everything needed to run a market research interview, from first-time setup through reading the final report. Two channels are supported: **Voice** (real-time browser interview) and **WhatsApp** (asynchronous, turn-by-turn over messaging).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [First-time setup](#2-first-time-setup)
3. [Voice interviews — step by step](#3-voice-interviews--step-by-step)
4. [WhatsApp interviews — step by step](#4-whatsapp-interviews--step-by-step)
5. [Reading reports](#5-reading-reports)
6. [Aggregating multiple interviews](#6-aggregating-multiple-interviews)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Prerequisites

### Always required

| Component | What it does | Check |
|---|---|---|
| **LM Studio** | Local LLM inference (question generation + evaluation) | `curl http://127.0.0.1:1234/v1/models` returns a model list |
| **Python 3.12+** | Runs the backend | `python3 --version` |
| **`.env` file** | All configuration | Exists at project root |

### Voice channel only

| Component | What it does | Check |
|---|---|---|
| **LiveKit server** | WebRTC room (audio routing) | `./start-livekit.sh` runs without error |
| **Whisper CLI** | Speech-to-text | `WHISPER_BIN` points to a valid binary in `.env` |
| **KokoroTTS** | Text-to-speech | `TTS_VENV_PYTHON` and `TTS_HELPER` set in `.env` |
| **Node.js 18+** | Frontend dev server | `node --version` |

### WhatsApp channel only

| Component | What it does | Check |
|---|---|---|
| **Twilio account** | Message delivery | `TWILIO_ACCOUNT_SID` and `TWILIO_AUTH_TOKEN` in `.env` |
| **ngrok / cloudflared** | Public HTTPS tunnel for webhook | `PUBLIC_BASE_URL` in `.env` points to live tunnel |
| **SQLite** | Session and checkpoint storage | `data/` directory writable; created automatically |
| **Sandbox join** | Dev/test only — respondent texts `join satellites-colony` to +14155238886 | One-time per device |

---

## 2. First-time setup

### 2.1 Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2.2 Configure environment

Copy the template and fill in your values:

```bash
cp .env.example .env   # or edit .env directly
```

Key variables for each channel:

```bash
# Always
LM_STUDIO_URL=http://127.0.0.1:1234/v1
DEFAULT_TOPICS=specialty pet food brand perception,premium pricing willingness,natural ingredient trust,purchase decision drivers

# Voice only
WHISPER_BIN=/path/to/whisper-cli
WHISPER_MODEL=/path/to/model.bin
TTS_VENV_PYTHON=/path/to/tts_venv/bin/python3
TTS_HELPER=/path/to/tts_helper.py
LIVEKIT_URL=ws://127.0.0.1:7880
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...

# WhatsApp only
WHATSAPP_CHANNEL_ENABLED=true
WHATSAPP_MODE=interview
TWILIO_ACCOUNT_SID=ACxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxx
TWILIO_WHATSAPP_FROM=whatsapp:+14155238886
PUBLIC_BASE_URL=https://your-tunnel.ngrok-free.app
CHECKPOINT_DB_PATH=./data/checkpoints.sqlite
```

### 2.3 Initialize the database (WhatsApp only)

```bash
python3 scripts/migrate_40a.py
```

This creates `data/checkpoints.sqlite` with WAL mode and all required tables. Safe to re-run.

### 2.4 Install frontend (Voice only)

```bash
cd frontend && npm install
```

---

## 3. Voice interviews — step by step

### Overview

```
Terminal 1: LiveKit server
Terminal 2: FastAPI backend
Terminal 3: React frontend (dev) or browser pointing to built frontend
Researcher: opens /researcher in browser
Respondent: opens the link the researcher shares
```

### Step 1 — Start the infrastructure

Open three terminals:

**Terminal 1 — LiveKit server**
```bash
./start-livekit.sh
```
Expected: `LiveKit server starting... ready on :7880`

**Terminal 2 — FastAPI backend**
```bash
uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000 --reload
```
Expected: `Application startup complete.`

**Terminal 3 — Frontend (development)**
```bash
cd frontend && npm run dev
```
Expected: `Local: http://localhost:5173`

### Step 2 — Open the Control Room

Navigate to: `http://localhost:5173/researcher`

The browser auto-generates an interview ID (e.g., `interview_1720000000000`) and redirects to `/researcher/interview_1720000000000`.

### Step 3 — Configure the interview

In the Control Room header:

| Field | What to enter |
|---|---|
| **Topics** | Comma-separated research topics. Example: `specialty pet food brand perception, premium pricing willingness, natural ingredient trust` |
| **Duration (min)** | Total interview budget. Default: 60. Range: 1–180. |

### Step 4 — Share the respondent link

Click **"Respondent link ↗"** next to the interview ID. This copies or opens:
```
http://localhost:5173/interview/<interview_id>
```

Share this link with the respondent. They open it in any modern browser on any device.

> **Remote respondents:** replace `localhost:5173` with your machine's local IP (e.g., `192.168.1.42:5173`) or expose via ngrok.

### Step 5 — Start the interview

1. Click **Start Interview** in the Control Room.
2. The backend launches the LiveKit agent. Status shows "running".
3. The respondent is on the pre-join screen — they select their microphone and speaker, then click **Join Interview**.
4. The agent plays a greeting. The Speech Orb on the respondent's screen shows **indigo + expanding rings** (speaking).

### Step 6 — Monitor the session live

The Control Room updates after every respondent turn:

| Panel | What it shows |
|---|---|
| **Topic Coverage Map** | Grey = not started / Amber = partially covered / Green = fully covered. Confidence score shown on each tile. |
| **Transcription Feed** | Full conversation in real time. Scroll to follow or let it auto-scroll. |
| **Signal Strength** | 0–100 score: completeness of the last response × topic confidence. Green ≥ 60, amber 30–59, red < 30. |
| **Urgency HUD** | Ring + bar timer. Blue (normal) → amber (caution at 60%) → orange (urgent at 80%) → red (wrap-up at 95%). |
| **Coverage Digest** | Slide-in side panel that appears when the agent summarizes past topics. Auto-hides after 10 seconds. |

### Step 7 — Override a topic (optional)

If you want the agent to focus on a specific topic next, use the **Override Topic** dropdown in InterviewControls and click **Apply**. The agent picks it up on the next turn.

### Step 8 — Stop the interview

Click **Stop Interview**. The backend:
1. Injects a stop sentinel — the agent finishes the current sentence, does not speak a closing.
2. Writes the transcript report immediately.
3. The Control Room shows a green banner: `✓ Interview stopped. Transcript saved: interview_report_<timestamp>.md`

The interview ends. The respondent's browser shows a thank-you screen.

### Step 9 — Find the report

Reports are written to the project root by default:
```
interview_report_<YYYYMMDD_HHMMSS>.md     ← full transcript + summary
interview_report_<YYYYMMDD_HHMMSS>.json   ← structured data (topics, quotes, coverage)
```

---

## 4. WhatsApp interviews — step by step

### Overview

```
Terminal 1: FastAPI backend (with WhatsApp enabled)
Terminal 2: ngrok tunnel (keeps PUBLIC_BASE_URL live)
Researcher:  runs kickoff script from command line
Respondent:  receives WhatsApp message, replies at their own pace
```

No browser UI is needed for the researcher to run sessions. A UI dashboard for managing WhatsApp sessions is planned (Phase 40d).

### Step 1 — Start the tunnel

If ngrok is already running and the URL matches `PUBLIC_BASE_URL` in `.env`, skip this. Otherwise:

```bash
ngrok http 8000
```

Copy the HTTPS URL (e.g., `https://abc123.ngrok-free.app`) and update `.env`:
```bash
PUBLIC_BASE_URL=https://abc123.ngrok-free.app
```

### Step 2 — Configure Twilio webhook

In the **Twilio Console → Messaging → Try it out → WhatsApp Sandbox Settings**, set:

| Field | Value |
|---|---|
| **When a message comes in** | `https://<your-tunnel>/api/webhooks/twilio/whatsapp` |
| **Method** | POST |
| **Status callback URL** | `https://<your-tunnel>/api/webhooks/twilio/status` |

> This step is one-time per tunnel URL. If the tunnel URL changes (ngrok free tier), update both Twilio and `.env`.

### Step 3 — Start the backend

```bash
WHATSAPP_MODE=interview uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000
```

Or set `WHATSAPP_MODE=interview` in `.env` and run without the prefix.

Verify the webhook is reachable:
```bash
curl -s -o /dev/null -w "%{http_code}" https://<your-tunnel>/api/webhooks/twilio/whatsapp
# Expected: 403 (correct — unsigned request rejected)
```

### Step 4 — Sandbox: respondent joins once (dev/test only)

> **Production with a real WABA number: skip this step entirely.**

The respondent needs to join the Twilio sandbox exactly once per phone number. Send them this link:

```
https://wa.me/14155238886?text=join%20satellites-colony
```

When they click it, WhatsApp opens pre-filled. They tap Send. This is the only one-time action the respondent takes — it never repeats for subsequent interviews.

### Step 5 — Kick off an interview

Run the kickoff script with the respondent's phone number in E.164 format:

```bash
python3 scripts/kickoff_whatsapp.py +34666278061
```

Output:
```
✓ Session created!
  interview_id: wa_c94aeffe94be
  phone:        +34666278061
  status:       invited

→ Invite sent. Ask +34666278061 to reply START to begin.
```

The respondent receives a WhatsApp message:
> *"Hi! We're doing a quick research chat about specialty pet food brand perception, premium pricing willingness, natural ingredient trust — would love your take. Reply START whenever you're ready (takes about 5 min). Reply STOP to opt out."*

To change topics for a specific session, edit `scripts/kickoff_whatsapp.py` or pass a topics list directly.

### Step 6 — Respondent replies START

The respondent replies `START` (or `INICIAR` or `BEGIN`). The webhook fires, the session activates, and the agent sends the first question within a few seconds:

> *"Thanks for joining! I'd love to understand how you think about specialty pet food brands. When you're browsing pet food, what's the first thing that catches your attention about a brand you've never tried before?"*

### Step 7 — Interview proceeds asynchronously

The respondent replies whenever they like — now, in an hour, tomorrow. Each reply:
1. Triggers the Twilio webhook
2. The agent loads the checkpoint from SQLite
3. Evaluates the answer, generates the next question
4. Sends the reply within seconds

The respondent can send **text** or a **voice note** — both are handled. Voice notes are transcribed via Whisper before entering the graph.

**What the respondent can send:**

| Input | How it's handled |
|---|---|
| Text reply | Forwarded directly to the graph |
| Voice note | Downloaded, transcribed via Whisper, then forwarded |
| `STOP` / `BAJA` / `SALIR` | Session marked `opted_out`, no further messages sent |

> **Note on STOP:** `STOP` is also intercepted by Twilio/carriers at the network level (TCPA compliance). To test opt-out during development without getting unsubscribed from the sandbox, use `salir` or `baja` instead.

### Step 8 — Monitor session status

While the UI is not yet built (Phase 40d), check session state via the database:

```bash
sqlite3 data/checkpoints.sqlite \
  "SELECT interview_id, status, turn_count, last_inbound_at FROM wa_sessions WHERE phone_e164 = '+34666278061';"
```

Check recent outbound messages:
```bash
sqlite3 data/checkpoints.sqlite \
  "SELECT body_preview, status, sent_at FROM wa_outbound_log WHERE phone_e164 = '+34666278061' ORDER BY sent_at DESC LIMIT 10;"
```

Status values:

| Status | Meaning |
|---|---|
| `invited` | Invite sent, waiting for START reply |
| `active` | Interview in progress |
| `awaiting_respondent` | 24h messaging window closed; waiting for respondent to reply |
| `completed` | Turn budget reached or graph ended normally |
| `opted_out` | Respondent sent STOP/BAJA |
| `expired` | Idle past 48h without activity |

### Step 9 — Interview completes

When the turn budget is exhausted or the LLM signals the end of the interview, the agent sends a closing message:

> *"Thank you for your time! We've reached the end of our interview. Your responses have been recorded."*

The session status moves to `completed`. The report is written to:
```
data/reports/<interview_id>.md
```

---

## 5. Reading reports

Every completed interview generates two files:

### Markdown report (`.md`)

```
# Interview Report — <date>
## Topic Coverage
  - specialty pet food brand perception: fully_covered (confidence: 87%)
  - premium pricing willingness: partially_covered (confidence: 64%)
  ...

## Executive Summary
  <2–3 paragraph synthesis of key findings>

## Topic Findings
  ### Specialty pet food brand perception
  <What the respondent said, how completely>

## Key Quotes
  - "We always look at the ingredient list first before anything else."
  - "I'd pay more if I trusted the brand, but trust is hard to build."

## Unanswered / Follow-up Items
  - Purchase decision drivers: not addressed

## Full Transcript
  [Interviewer] Thanks for joining! ...
  [Respondent] Sure, happy to help. ...
```

### JSON report (`.json`)

Machine-readable parallel with the same fields — suitable for downstream analysis pipelines, spreadsheet imports, or building aggregated dashboards.

```json
{
  "report_metadata": { "date": "...", "topics": [...], "turn_count": 8 },
  "topic_coverage": { "brand perception": "fully_covered", ... },
  "executive_summary": "...",
  "topic_findings": { "brand perception": "..." },
  "key_quotes": ["...", "..."],
  "unanswered_questions": ["..."],
  "confidence_level": "medium"
}
```

---

## 6. Aggregating multiple interviews

After running multiple sessions (voice or WhatsApp), generate a cross-interview analysis:

```bash
python3 -m src.main --aggregate data/reports/ --aggregate-output data/aggregated_report.md
```

The aggregated report identifies:
- **Consensus findings** — what most respondents agreed on per topic
- **Divergent views** — where respondents disagreed significantly
- **Common themes** — patterns that appeared across multiple sessions
- **Overall market sentiment**

Requires at least 2 completed interview reports in the target directory.

---

## 7. Troubleshooting

### Voice channel

**Agent doesn't speak / orb stays grey**
- Check LiveKit server is running (`./start-livekit.sh`)
- Confirm `LIVEKIT_URL=ws://127.0.0.1:7880` (not `localhost` — macOS resolves `localhost` to IPv6 `::1` which breaks WebRTC ICE)
- Check browser autoplay: the pre-join device selection step (`getUserMedia`) unlocks autoplay. If skipped, the browser may block audio

**Respondent mic not captured**
- Confirm respondent completed the pre-join device selection and clicked "Join Interview"
- Check browser microphone permissions (site settings)

**Interview restarting from the beginning every turn**
- This was a bug fixed in Phase 40f (aget vs get). Ensure codebase is up to date.

**TTS not working / agent speaks in a robot voice**
- Check `TTS_VENV_PYTHON` and `TTS_HELPER` paths in `.env`
- Test: `$TTS_VENV_PYTHON $TTS_HELPER --text "hello" > /tmp/test.wav`

**LLM not responding**
- Verify LM Studio is running and a model is loaded
- `curl http://127.0.0.1:1234/v1/models` should return a model list
- Check `LM_STUDIO_MODEL` in `.env` matches the loaded model name

### WhatsApp channel

**Webhook returns 403 on real messages**
- `PUBLIC_BASE_URL` in `.env` must exactly match the URL Twilio is calling
- Restart the backend after changing `PUBLIC_BASE_URL`
- Temporarily disable signature validation for debugging: `TWILIO_SIGNATURE_VALIDATION=off` (never in production)

**Respondent gets no reply after typing START**
- Confirm `WHATSAPP_MODE=interview` (not `echo`)
- Confirm the session exists with status `invited`: `sqlite3 data/checkpoints.sqlite "SELECT status FROM wa_sessions WHERE phone_e164 = '+34...'"`
- Check server logs for errors during `_handle_interview_turn`
- LM Studio must be running — the first question requires an LLM call

**Interview restarts from question 1 on every reply**
- Fixed in Phase 40f. Ensure `_advance_graph` uses `await checkpointer.aget(config)` (not `.get()`)

**Outbound message fails with error 63015**
- The respondent typed STOP and was unsubscribed at the Twilio/carrier level
- They need to text START to the sandbox number to re-subscribe, or click `wa.me/14155238886?text=START`
- In sandbox: alternatively rejoin via `wa.me/14155238886?text=join%20satellites-colony`

**Template send blocked by quiet hours**
- Template sends are blocked between `WHATSAPP_QUIET_HOURS` (default 22:00–08:00 in respondent timezone)
- Freeform messages (replies to active conversations) are never blocked
- The invite uses freeform by default (`WHATSAPP_INVITE_TEXT`) and is not subject to quiet hours

**Turn count not incrementing**
- Check that the webhook is receiving the message (server logs should show `POST /api/webhooks/twilio/whatsapp 200 OK`)
- If messages arrive but sessions stay at turn 0, the graph advance is likely failing — check for LM Studio connectivity

### Database

**Reset a specific session (testing)**
```bash
sqlite3 data/checkpoints.sqlite \
  "DELETE FROM wa_sessions WHERE phone_e164 = '+34666278061' AND status IN ('invited','active','awaiting_respondent');"
```

**List all active sessions**
```bash
sqlite3 data/checkpoints.sqlite \
  "SELECT phone_e164, interview_id, status, turn_count, last_inbound_at FROM wa_sessions WHERE status IN ('invited','active','awaiting_respondent');"
```

**Check checkpoint for a session**
```bash
sqlite3 data/checkpoints.sqlite \
  "SELECT thread_id, checkpoint_ns FROM checkpoints WHERE thread_id LIKE 'wa_%' ORDER BY rowid DESC LIMIT 5;"
```
