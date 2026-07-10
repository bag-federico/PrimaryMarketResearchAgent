import { useState, useCallback, useRef, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import useResearcherWS from '@/hooks/useResearcherWS'
import TopicCoverageMap from '@/components/TopicCoverageMap'
import UrgencyHUD from '@/components/UrgencyHUD'
import CompletenessScore from '@/components/CompletenessScore'
import TranscriptionFeed from '@/components/TranscriptionFeed'
import InterviewControls from '@/components/InterviewControls'
import InterviewList from '@/components/InterviewList'
import ConnectionStatus from '@/components/ConnectionStatus'
import ResearcherNav from '@/components/ResearcherNav'
import type { ConversationMessage, VoiceMeta } from '@/types/interview'

interface ControlRoomProps {
  interviewId: string
}

function ControlRoom({ interviewId }: ControlRoomProps) {
  const navigate = useNavigate()
  const [activeInterviewId, setActiveInterviewId] = useState(interviewId)
  const [starting, setStarting] = useState(false)
  const [stopped, setStopped] = useState(false)
  const [reportPath, setReportPath] = useState<string | null>(null)
  const [topicsInput, setTopicsInput] = useState(
    'specialty pet food brand perception, premium pricing willingness, natural ingredient trust, purchase decision drivers'
  )
  const [durationMins, setDurationMins] = useState(60)

  const navigateRef = useRef(navigate)
  navigateRef.current = navigate

  // Turn-level voice/text metadata and DB-derived transcript, loaded from DB
  const [turnMeta, setTurnMeta] = useState<Record<string, VoiceMeta>>({})
  const [dbMessages, setDbMessages] = useState<ConversationMessage[]>([])

  const loadDbTurns = useCallback(() => {
    if (!activeInterviewId) return
    fetch(`/api/analysis/turns/${activeInterviewId}`)
      .then((r) => r.ok ? r.json() : [])
      .catch(() => [])
      .then((turns: Array<{
        turn_number: number | null; role: string; content: string;
        text_valence: number | null; acoustic_valence: number | null;
        acoustic_arousal: number | null; text_acoustic_divergence: number | null;
        sme_review_flag: number | null; sme_flag_reason: string | null;
        hesitation_count: number | null; message_word_count: number | null;
        speaking_rate_wpm: number | null; pause_before_ms: number | null;
        response_latency_ms: number | null; energy_rms: number | null;
      }>) => {
        // Build content→meta index for enriching WS messages
        const meta: Record<string, VoiceMeta> = {}
        for (const t of turns) {
          if (t.role !== 'respondent') continue
          if (t.text_valence === null && t.hesitation_count === null && t.message_word_count === null) continue
          meta[t.content] = {
            acoustic_valence: t.acoustic_valence,
            acoustic_arousal: t.acoustic_arousal,
            text_valence: t.text_valence,
            text_acoustic_divergence: t.text_acoustic_divergence,
            sme_review_flag: Boolean(t.sme_review_flag),
            sme_flag_reason: t.sme_flag_reason,
            hesitation_count: t.hesitation_count ?? 0,
            message_word_count: t.message_word_count ?? 0,
            speaking_rate_wpm: t.speaking_rate_wpm,
            pause_before_ms: t.pause_before_ms,
            response_latency_ms: t.response_latency_ms,
            energy_rms: t.energy_rms,
          }
        }
        setTurnMeta(meta)

        // Build full DB transcript (sorted by turn_number) — used when wsMessages is
        // empty (e.g. viewing a completed interview without an active WS connection)
        if (turns.length > 0) {
          const sorted = [...turns].sort((a, b) => (a.turn_number ?? 0) - (b.turn_number ?? 0))
          const built: ConversationMessage[] = sorted.slice(-50).map((t) => {
            const msgType: 'human' | 'ai' = t.role === 'respondent' ? 'human' : 'ai'
            const msg: ConversationMessage = {
              type: msgType,
              content: t.content,
              timestamp: Date.now() / 1000,
            }
            if (msgType === 'human') {
              msg.voice_meta = {
                acoustic_valence: t.acoustic_valence,
                acoustic_arousal: t.acoustic_arousal,
                text_valence: t.text_valence,
                text_acoustic_divergence: t.text_acoustic_divergence,
                sme_review_flag: Boolean(t.sme_review_flag),
                sme_flag_reason: t.sme_flag_reason,
                hesitation_count: t.hesitation_count ?? 0,
                message_word_count: t.message_word_count ?? 0,
                speaking_rate_wpm: t.speaking_rate_wpm,
                pause_before_ms: t.pause_before_ms,
                response_latency_ms: t.response_latency_ms,
                energy_rms: t.energy_rms,
              }
            }
            return msg
          })
          setDbMessages(built)
        }
      })
  }, [activeInterviewId])

  // Initial load when interview changes
  useEffect(() => {
    loadDbTurns()
  }, [loadDbTurns])

  const handleStartInterview = useCallback(async () => {
    setStarting(true)
    try {
      const topics = topicsInput.split(',').map((t) => t.trim()).filter(Boolean)
      const res = await fetch('/api/interviews/livekit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          interview_id: activeInterviewId,
          topics: topics.length > 0 ? topics : ['general market feedback'],
          time_allocated_mins: durationMins,
        }),
      })
      if (res.ok) {
        const data = await res.json()
        const newId = data.interview_id
        if (newId !== activeInterviewId) {
          setActiveInterviewId(newId)
          navigateRef.current(`/researcher/${newId}`, { replace: true })
        }
      } else {
        console.error('Failed to start interview:', res.status)
      }
    } catch (e) {
      console.error('Failed to start interview:', e)
    } finally {
      setStarting(false)
    }
  }, [activeInterviewId, topicsInput, durationMins])

  const { connected, snapshot, messages: wsMessages, reconnect } = useResearcherWS({
    interviewId: activeInterviewId,
    onStateUpdate: useCallback(() => {}, []),
  })

  // Periodic refresh for live interviews (every 15s) — keeps voice badges up-to-date
  // as the DB writer flushes metadata from the write-behind queue
  useEffect(() => {
    if (stopped) return
    const timer = setInterval(loadDbTurns, 15_000)
    return () => clearInterval(timer)
  }, [stopped, loadDbTurns])

  // Merge real-time WS messages with DB-loaded turn metadata.
  // Priority: WS messages with embedded voice_meta (live) > DB content-matched meta.
  // Fallback: when WS is empty (completed interview), use DB-derived transcript directly.
  const messages: ConversationMessage[] = wsMessages.length > 0
    ? wsMessages.map((m) => {
        if (m.type !== 'human') return m
        if (m.voice_meta) return m  // WS already has it
        const dbMeta = turnMeta[m.content]
        return dbMeta ? { ...m, voice_meta: dbMeta } : m
      })
    : dbMessages

  const handleStop = useCallback(async () => {
    try {
      const res = await fetch(`/api/interviews/livekit/${activeInterviewId}/stop`, { method: 'POST' })
      if (res.ok) {
        const data = await res.json()
        setStopped(true)
        if (data.report_path) setReportPath(data.report_path)
      } else {
        console.error('Stop failed:', res.status, await res.text())
      }
    } catch (e) {
      console.error('Stop request error:', e)
    }
  }, [activeInterviewId])

  const handleSelectInterview = useCallback((id: string) => {
    setActiveInterviewId(id)
    setStopped(false)
    setReportPath(null)
    setTurnMeta({})
    setDbMessages([])
  }, [])

  const handleViewReport = useCallback(() => {
    const path = reportPath
      ? `/api/reports/${encodeURIComponent(reportPath)}`
      : `/api/reports/${activeInterviewId}`
    window.open(path, '_blank')
  }, [reportPath, activeInterviewId])

  const topicsFromInput = topicsInput.split(',').map((t) => t.trim()).filter(Boolean)
  const topics =
    snapshot && Object.keys(snapshot.topic_coverage || {}).length > 0
      ? Object.keys(snapshot.topic_coverage)
      : topicsFromInput
  const topicConfidence = snapshot?.topic_confidence || {}
  const topicTurnCounts = snapshot?.topic_turn_counts || {}

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', background: '#f9fafb', fontSize: 13 }}>
      {/* Shared researcher nav */}
      <ResearcherNav />

      {/* Page body */}
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {/* Left sidebar: interview list */}
        <div
          style={{
            width: 220,
            background: '#fff',
            borderRight: '1px solid #e5e7eb',
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
            flexShrink: 0,
          }}
        >
          <div style={{ padding: '10px 14px', borderBottom: '1px solid #e5e7eb', fontWeight: 600, fontSize: 13, color: '#374151' }}>
            Voice Sessions
          </div>
          <div style={{ flex: 1, overflowY: 'auto', padding: 8 }}>
            <InterviewList onSelect={handleSelectInterview} activeId={activeInterviewId} />
          </div>
        </div>

        {/* Main panel */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
          {/* Controls bar */}
          <div
            style={{
              background: '#fff',
              borderBottom: '1px solid #e5e7eb',
              padding: '8px 16px',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 12,
              flexWrap: 'wrap',
            }}
          >
            {/* Left: session info */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span style={{ fontWeight: 600, fontSize: 13, color: '#374151' }}>
                Session:
              </span>
              <code style={{ fontSize: 11, color: '#6b7280', background: '#f3f4f6', padding: '2px 6px', borderRadius: 4 }}>
                {activeInterviewId}
              </code>
              <a
                href={`/interview/${activeInterviewId}`}
                target="_blank"
                rel="noopener noreferrer"
                style={{ fontSize: 11, color: '#3b82f6', textDecoration: 'none' }}
                title="Share with respondent"
              >
                Respondent link ↗
              </a>
            </div>

            {/* Right: topic/duration inputs + start/stop */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <input
                type="text"
                value={topicsInput}
                onChange={(e) => setTopicsInput(e.target.value)}
                placeholder="Topics (comma-separated)"
                style={{
                  padding: '5px 10px',
                  fontSize: 12,
                  border: '1px solid #d1d5db',
                  borderRadius: 6,
                  width: 260,
                  color: '#374151',
                }}
              />
              <input
                type="number"
                value={durationMins}
                onChange={(e) => setDurationMins(Math.max(1, parseInt(e.target.value) || 60))}
                min={1}
                max={180}
                style={{
                  padding: '5px 8px',
                  fontSize: 12,
                  border: '1px solid #d1d5db',
                  borderRadius: 6,
                  width: 60,
                  color: '#374151',
                  textAlign: 'center',
                }}
                title="Duration (minutes)"
              />
              <span style={{ fontSize: 11, color: '#9ca3af' }}>min</span>
              <button
                onClick={handleStartInterview}
                disabled={starting}
                style={{
                  background: starting ? '#9ca3af' : '#10b981',
                  color: '#fff',
                  border: 'none',
                  borderRadius: 6,
                  padding: '6px 14px',
                  fontSize: 13,
                  fontWeight: 600,
                  cursor: starting ? 'not-allowed' : 'pointer',
                  whiteSpace: 'nowrap',
                }}
              >
                {starting ? 'Starting…' : 'Start Interview'}
              </button>
              <InterviewControls
                interviewId={activeInterviewId}
                onStop={handleStop}
                onTopicOverride={() => {}}
                topics={topics}
                canOperator={!stopped}
                onViewReport={handleViewReport}
              />
            </div>
          </div>

          <ConnectionStatus state={connected ? 'connected' : 'disconnected'} onReconnect={reconnect} />

          {stopped && (
            <div
              style={{
                background: '#f0fdf4',
                borderBottom: '1px solid #86efac',
                padding: '8px 16px',
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                fontSize: 13,
                color: '#166534',
              }}
            >
              <span style={{ fontWeight: 600 }}>✓ Interview stopped.</span>
              {reportPath ? (
                <span>
                  Transcript: <code style={{ fontSize: 12 }}>{reportPath}</code>
                </span>
              ) : (
                <span>No transcript (no turns completed).</span>
              )}
              <button
                onClick={() => { setStopped(false); setReportPath(null) }}
                style={{ marginLeft: 'auto', fontSize: 12, color: '#166534', background: 'none', border: 'none', cursor: 'pointer' }}
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Content grid */}
          <div
            style={{
              flex: 1,
              overflow: 'auto',
              padding: 14,
              display: 'grid',
              gridTemplateColumns: '1fr 280px',
              gridTemplateRows: 'auto 1fr',
              gap: 14,
            }}
          >
            {/* Topic coverage — full width */}
            <div
              style={{
                gridColumn: '1 / -1',
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                Topic Coverage
              </div>
              <TopicCoverageMap
                topicCoverage={snapshot?.topic_coverage || {}}
                topicConfidence={topicConfidence}
                topicTurnCounts={topicTurnCounts}
                conversationSummary={snapshot?.conversation_summary || ''}
              />
            </div>

            {/* Left: time + completeness + transcript */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14, overflow: 'hidden' }}>
              <div style={{ display: 'flex', gap: 14 }}>
                <div style={{ flex: 1, background: '#fff', borderRadius: 8, border: '1px solid #e5e7eb', padding: 14 }}>
                  <div style={{ fontWeight: 600, fontSize: 13, color: '#374151', marginBottom: 8 }}>Time</div>
                  <UrgencyHUD
                    elapsedMins={snapshot?.time_elapsed_mins || 0}
                    allocatedMins={snapshot?.time_allocated_mins || 60}
                    urgencyLevel={snapshot?.urgency_level || 'normal'}
                  />
                </div>
                <div style={{ flex: 1, background: '#fff', borderRadius: 8, border: '1px solid #e5e7eb', padding: 14 }}>
                  <CompletenessScore score={snapshot?.completeness_score || 0} />
                </div>
              </div>

              <div
                style={{
                  flex: 1,
                  background: '#fff',
                  borderRadius: 8,
                  border: '1px solid #e5e7eb',
                  padding: 14,
                  overflow: 'hidden',
                  display: 'flex',
                  flexDirection: 'column',
                  minHeight: 200,
                }}
              >
                <div style={{ fontWeight: 600, fontSize: 13, color: '#374151', marginBottom: 6 }}>
                  Live Transcription
                </div>
                {messages.length > 0 && (
                  <div style={{
                    fontSize: 10, color: '#166534', background: '#f0fdf4',
                    border: '1px solid #bbf7d0', borderRadius: 5,
                    padding: '3px 8px', marginBottom: 8,
                  }}>
                    🧠 Sentiment, hesitations &amp; acoustic signals scored per turn · injected into follow-up prompts
                  </div>
                )}
                <div style={{ flex: 1, overflow: 'hidden' }}>
                  <TranscriptionFeed messages={messages} />
                </div>
              </div>
            </div>

            {/* Right: current focus + summary */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ background: '#fff', borderRadius: 8, border: '1px solid #e5e7eb', padding: 14 }}>
                <div style={{ fontWeight: 600, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                  Current Focus
                </div>
                <div style={{ fontSize: 12, color: '#4b5563' }}>
                  <div style={{ marginBottom: 6 }}>
                    <span style={{ fontSize: 10, color: '#9ca3af', fontWeight: 600 }}>TOPIC</span>
                    <div style={{ fontWeight: 600, marginTop: 2 }}>{snapshot?.current_topic || '—'}</div>
                  </div>
                  <div style={{ marginBottom: 6 }}>
                    <span style={{ fontSize: 10, color: '#9ca3af', fontWeight: 600 }}>TURNS</span>
                    <div style={{ fontWeight: 600, marginTop: 2 }}>{snapshot?.turn_count || 0}</div>
                  </div>
                  {snapshot?.topic_transition_text && (
                    <div>
                      <span style={{ fontSize: 10, color: '#9ca3af', fontWeight: 600 }}>TRANSITION</span>
                      <div style={{ fontStyle: 'italic', marginTop: 2, fontSize: 11 }}>
                        {snapshot.topic_transition_text}
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div
                style={{
                  flex: 1,
                  background: '#fff',
                  borderRadius: 8,
                  border: '1px solid #e5e7eb',
                  padding: 14,
                  overflow: 'auto',
                }}
              >
                <div style={{ fontWeight: 600, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                  Summary
                </div>
                <div style={{ fontSize: 12, color: '#4b5563', lineHeight: 1.6 }}>
                  {snapshot?.conversation_summary || 'No summary yet'}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

export default ControlRoom
