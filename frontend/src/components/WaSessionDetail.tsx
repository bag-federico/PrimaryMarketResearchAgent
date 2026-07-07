import { useState, useEffect } from 'react'
import TopicCoverageMap from '@/components/TopicCoverageMap'
import TranscriptionFeed from '@/components/TranscriptionFeed'
import type { WaSessionDetail as WaSessionDetailType } from '@/types/whatsapp'
import type { ConversationMessage, TopicStatus } from '@/types/interview'

interface WaSessionDetailProps {
  interviewId: string
}

function WaSessionDetail({ interviewId }: WaSessionDetailProps) {
  const [detail, setDetail] = useState<WaSessionDetailType | null>(null)
  const [loading, setLoading] = useState(true)
  const [nudging, setNudging] = useState(false)
  const [nudgeResult, setNudgeResult] = useState<{ ok: boolean; msg: string } | null>(null)

  useEffect(() => {
    setLoading(true)
    setNudgeResult(null)
    fetch(`/api/whatsapp/sessions/${interviewId}`)
      .then((r) => r.json())
      .then((d) => { setDetail(d); setLoading(false) })
      .catch(() => setLoading(false))
  }, [interviewId])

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

  const messages: ConversationMessage[] = (detail.transcript || []).map((m) => ({
    type: m.type as 'human' | 'ai',
    content: m.content,
    timestamp: m.timestamp,
  }))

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

      {/* Transcript */}
      <div>
        <h3 style={{ fontSize: 13, fontWeight: 600, color: '#374151', marginBottom: 10 }}>
          Transcript {messages.length > 0 && `(last ${messages.length} messages)`}
        </h3>
        <TranscriptionFeed messages={messages} />
      </div>
    </div>
  )
}

export default WaSessionDetail
