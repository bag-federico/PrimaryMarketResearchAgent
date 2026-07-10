import { useState, useEffect } from 'react'
import TopicCoverageMap from '@/components/TopicCoverageMap'
import TranscriptionFeed from '@/components/TranscriptionFeed'
import type { WaSessionDetail as WaSessionDetailType } from '@/types/whatsapp'
import type { ConversationMessage, TopicStatus, VoiceMeta } from '@/types/interview'

interface WaSessionDetailProps {
  interviewId: string
}

// Minimal shape returned by GET /api/analysis/turns/{id}
interface TurnRow {
  turn_number: number
  role: string
  content: string
  acoustic_valence: number | null
  acoustic_arousal: number | null
  text_valence: number | null
  text_acoustic_divergence: number | null
  sme_review_flag: number | null
  sme_flag_reason: string | null
  hesitation_count: number | null
  message_word_count: number | null
  speaking_rate_wpm: number | null
  pause_before_ms: number | null
  response_latency_ms: number | null
  energy_rms: number | null
}

function WaSessionDetail({ interviewId }: WaSessionDetailProps) {
  const [detail, setDetail] = useState<WaSessionDetailType | null>(null)
  const [turnMeta, setTurnMeta] = useState<Record<string, VoiceMeta>>({})
  const [loading, setLoading] = useState(true)
  const [nudging, setNudging] = useState(false)
  const [nudgeResult, setNudgeResult] = useState<{ ok: boolean; msg: string } | null>(null)

  const loadData = (showSpinner = false) => {
    if (showSpinner) setLoading(true)
    setNudgeResult(null)
    Promise.all([
      fetch(`/api/whatsapp/sessions/${interviewId}`).then((r) => r.json()),
      fetch(`/api/analysis/turns/${interviewId}`).then((r) => r.ok ? r.json() : []).catch(() => []),
    ]).then(([d, turns]) => {
      setDetail(d)
      // Build content→meta index as a fallback for sessions where the transcript
      // API did not yet have voice_meta (e.g. older sessions, timing edge cases)
      const metaByContent: Record<string, VoiceMeta> = {}
      for (const t of turns as TurnRow[]) {
        if (t.role !== 'respondent') continue
        if (t.text_valence === null && t.hesitation_count === null && t.message_word_count === null) continue
        metaByContent[t.content] = {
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
      setTurnMeta(metaByContent)
      setLoading(false)
    }).catch(() => setLoading(false))
  }

  useEffect(() => {
    loadData(true)
  }, [interviewId])

  // Auto-refresh turn metadata every 15s for active sessions
  useEffect(() => {
    if (!detail) return
    const isActive = detail.status === 'active' || detail.status === 'running'
    if (!isActive) return
    const timer = setInterval(() => loadData(false), 15_000)
    return () => clearInterval(timer)
  }, [detail?.status, interviewId])

  const handleNudge = async () => {
    setNudging(true)
    setNudgeResult(null)
    try {
      const res = await fetch(`/api/whatsapp/sessions/${interviewId}/nudge`, { method: 'POST' })
      if (res.ok) {
        setNudgeResult({ ok: true, msg: 'Nudge sent ✓' })
      } else {
        const data = await res.json()
        const reason = typeof data.detail === 'object' ? data.detail.reason : String(data.detail)
        const msg =
          reason === 'window_open'
            ? 'Window still open — respondent can reply any time'
            : reason === 'quiet_hours'
            ? 'Quiet hours active — try again later'
            : `Failed: ${reason}`
        setNudgeResult({ ok: false, msg })
      }
    } catch {
      setNudgeResult({ ok: false, msg: 'Request failed' })
    } finally {
      setNudging(false)
    }
  }

  if (loading) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#9ca3af' }}>
        Loading…
      </div>
    )
  }

  if (!detail) {
    return (
      <div style={{ padding: 24, color: '#9ca3af', fontSize: 13 }}>
        Could not load session.
      </div>
    )
  }

  // Checkpoint transcript is authoritative (complete history).
  // voice_meta comes from the transcript API (enriched server-side) with the
  // DB content-match index (turnMeta) as a fallback for any missed turns.
  const messages: ConversationMessage[] = (detail.transcript || []).map((m: any) => {
    const msg: ConversationMessage = {
      type: m.type as 'human' | 'ai',
      content: m.content,
      timestamp: m.timestamp,
    }
    if (m.type === 'human') {
      const vm = m.voice_meta || turnMeta[m.content]
      if (vm) msg.voice_meta = vm as VoiceMeta
    }
    return msg
  })

  const topicCoverage = (detail.topic_coverage || {}) as Record<string, TopicStatus>

  const canNudge = detail.status !== 'completed' && detail.status !== 'expired' && detail.status !== 'opted_out'

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 8 }}>
        <div>
          <span style={{ fontFamily: 'monospace', fontSize: 15, fontWeight: 700, color: '#111827' }}>
            {detail.phone_masked}
          </span>
          <span
            style={{
              marginLeft: 10,
              fontSize: 12,
              fontWeight: 600,
              color: '#374151',
              background: '#f3f4f6',
              padding: '2px 8px',
              borderRadius: 8,
            }}
          >
            {detail.status.replace('_', ' ')}
          </span>
          <span style={{ marginLeft: 8, fontSize: 12, color: '#6b7280' }}>
            {detail.turn_count} / {detail.max_turns} turns
          </span>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          {canNudge && (
            <button
              onClick={handleNudge}
              disabled={nudging}
              style={{
                padding: '6px 14px',
                fontSize: 13,
                fontWeight: 600,
                background: nudging ? '#e5e7eb' : '#2563eb',
                color: nudging ? '#9ca3af' : '#fff',
                border: 'none',
                borderRadius: 6,
                cursor: nudging ? 'not-allowed' : 'pointer',
              }}
            >
              {nudging ? 'Sending…' : 'Nudge'}
            </button>
          )}
          {detail.report_available && (
            <a
              href={`/api/whatsapp/sessions/${interviewId}/report`}
              target="_blank"
              rel="noreferrer"
              style={{
                padding: '6px 14px',
                fontSize: 13,
                fontWeight: 600,
                background: '#f3f4f6',
                color: '#374151',
                border: '1px solid #d1d5db',
                borderRadius: 6,
                textDecoration: 'none',
              }}
            >
              View Full Report ↗
            </a>
          )}
        </div>
      </div>

      {nudgeResult && (
        <div
          style={{
            padding: '8px 12px',
            borderRadius: 6,
            background: nudgeResult.ok ? '#dcfce7' : '#fef9c3',
            color: nudgeResult.ok ? '#166534' : '#854d0e',
            fontSize: 13,
          }}
        >
          {nudgeResult.msg}
        </div>
      )}

      {/* Topic Coverage */}
      {Object.keys(topicCoverage).length > 0 && (
        <div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: '#374151', marginBottom: 10 }}>
            Topic Coverage
          </h3>
          <TopicCoverageMap topicCoverage={topicCoverage} />
        </div>
      )}

      {/* Pipeline status */}
      <div style={{
        display: 'flex', alignItems: 'center', gap: 6,
        padding: '6px 10px', borderRadius: 6,
        background: '#f0fdf4', border: '1px solid #bbf7d0',
        fontSize: 11, color: '#166534',
      }}>
        <span style={{ fontSize: 14 }}>🧠</span>
        <span>
          <strong>Signal analysis active</strong> — each response is scored for sentiment,
          hesitations{detail?.status === 'active' ? ', and response latency' : ''}.
          Signals above threshold are injected into the interviewer's prompt to adapt follow-up questions.
          {Object.keys(turnMeta).length > 0 && (
            <span style={{ marginLeft: 6, opacity: 0.7 }}>
              ({Object.keys(turnMeta).length} turns analysed)
            </span>
          )}
        </span>
      </div>

      {/* Transcript */}
      <div>
        <h3 style={{ fontSize: 13, fontWeight: 600, color: '#374151', marginBottom: 10, display: 'flex', alignItems: 'center', gap: 8 }}>
          Transcript {messages.length > 0 && `(${messages.length} messages)`}
          {(detail?.status === 'active' || detail?.status === 'running') && (
            <span style={{ fontSize: 10, fontWeight: 400, color: '#6b7280', background: '#f3f4f6', padding: '1px 7px', borderRadius: 8 }}>
              auto-refreshing
            </span>
          )}
        </h3>
        <TranscriptionFeed messages={messages} />
      </div>
    </div>
  )
}

export default WaSessionDetail
