# Primary Market Research Voice Agent

An AI interviewer that conducts live spoken market research interviews end-to-end — from opening questions through strategic probing to structured report generation — all in natural voice conversation.

## Executive Summary

The Primary Market Research Voice Agent is an autonomous AI interviewer that replaces human moderators in qualitative market research. It conducts one-on-one spoken interviews with respondents, dynamically adapting questions based on answers, probing shallow responses, tracking topic coverage in real time, and producing structured reports with executive summaries and key findings.

Multiple interviews are aggregated into consolidated cross-interview analyses identifying consensus findings, divergent views, and common themes across respondents.

## Business Value

| Value Driver | Impact |
|---|---|
| **60-80% cost reduction** | No need to train, schedule, or pay human moderators. Each interview runs autonomously with the same quality |
| **Eliminate interviewer bias** | Questions are delivered consistently across all interviews, with probing guided by data (coverage gaps) not personal intuition |
| **Real-time course correction** | Topic coverage is tracked live. If a critical topic is being missed, the agent pivots immediately — no waiting for post-interview review |
| **Structured, actionable output** | Every interview generates a report with executive summary, per-topic findings, and verbatim quotes — ready for stakeholder review or downstream analysis |
| **Unlimited scale** | Run 1 interview or 100 in parallel. The same agent, same quality, no marginal staffing cost |
| **Fully private** | All voice processing and LLM inference run locally. No audio or transcripts leave the machine |

## How It Works

```
Interviewer AI ──speaks──→  Respondent
       ↑                        │
       │                  responds (voice)
       │                        │
       │                  transcribes (speech-to-text)
       │                        │
       │                  evaluates coverage & probes
       │                        │
       └────────────────────────┘
```

The agent conducts interviews following a structured flow:

1. **Opening** — Introduces itself, asks a contextual warm-up question, then begins the first research topic
2. **Question generation** — An LLM-powered interviewer analyzes conversation history, topic coverage, and time remaining to generate the next question
3. **Response capture** — Speaks the question aloud, listens for the answer using voice activity detection, transcribes speech to text
4. **Coverage evaluation** — A hidden LLM call assesses which research topics were addressed, how deeply, and whether the response was substantive
5. **Strategic probing** — If the response was thin, the agent asks a targeted follow-up. If probing is exhausted, it pivots to an uncovered area
6. **Topic selection** — Uncovered topics are prioritized first, then partially covered ones, with tie-breaking by configurable priority order and turn balance
7. **Time management** — Tracks elapsed time and escalates urgency as the budget runs low, shifting from exploration to coverage of remaining topics
8. **Closing** — A natural goodbye is spoken, then a structured report is written

## Capabilities

- **Dynamic question generation** — LLM-powered interviewer adapts to each respondent in real time
- **Intelligent probing** — Detects shallow answers and asks targeted follow-ups automatically
- **Topic coverage tracking** — Monitors progress across all research topics with confidence scoring
- **Graduated urgency** — Adjusts interview strategy as time runs low (warn → focus → wrap-up)
- **Multi-language support** — Auto-detects respondent language, switches voice accordingly
- **Structured reporting** — Executive summaries, per-topic findings, verbatim quotes, full transcripts
- **Cross-interview aggregation** — Consolidates multiple interviews into consensus/divergent findings
- **Configurable templates** — Define topic-specific sub-questions, time budgets, and priority ordering

## Output

Each interview produces:

- **Structured report** (.md + optional .json) — Executive summary, per-topic findings, key quotes, unanswered items, full transcript, topic coverage status. JSON export enables downstream analysis and aggregation pipeline integration.
- **Aggregated report** — Cross-interview analysis with consensus findings, divergent views, common themes, and overall market sentiment

## Commercialization Opportunities

| Opportunity | Description |
|---|---|
| **Product research** | Replace focus groups for early-stage product concept validation. Interview 20-30 target users autonomously, get structured findings in hours instead of weeks |
| **Pricing studies** | Conduct willingness-to-price interviews at scale. Track pricing sensitivity across segments, identify optimal price points |
| **Brand perception** | Map brand associations and positioning gaps. Compare perceived vs. intended brand identity across respondent segments |
| **Competitive intelligence** | Understand how respondents frame competitive choices. Identify unmet needs and switching triggers |
| **Concept testing** | Validate messaging, packaging, or positioning concepts. Iterate based on real-time coverage data |
| **Customer discovery** | Replace 1:1 customer discovery calls for early-stage startups. Interview 50+ prospects to identify patterns |

## Architecture

The agent is built on LangGraph's `StateGraph` with three core nodes (interviewer, listen-and-evaluate, force-topic-switch) and a conditional router. Full technical details are in the [LangGraph Architecture Guide](docs/langgraph-arch-guide.md).

## Status

All 23 core phases are implemented and tested with 84+ unit and integration tests. The system supports three voice modes (mock for testing, real for local interviews, LiveKit for remote interviews) and includes a complete report generation and multi-interview aggregation pipeline.

## License

Internal use only.
