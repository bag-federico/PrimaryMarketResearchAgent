import { useState } from 'react'

interface InterviewControlsProps {
  interviewId: string
  onStop: () => void
  onTopicOverride?: (topic: string) => void
  topics: string[]
  canOperator?: boolean
  onViewReport?: () => void
}

function InterviewControls({
  interviewId,
  onStop,
  onTopicOverride,
  topics,
  canOperator = true,
  onViewReport,
}: InterviewControlsProps) {
  const [showOverride, setShowOverride] = useState(false)
  const [selectedTopic, setSelectedTopic] = useState('')
  const [overrideSent, setOverrideSent] = useState(false)

  const handleOverride = async () => {
    if (!selectedTopic) return
    try {
      await fetch(`/api/interviews/${interviewId}/override-topic`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic: selectedTopic }),
      })
      setOverrideSent(true)
      setTimeout(() => setOverrideSent(false), 3000)
      setShowOverride(false)
      setSelectedTopic('')
      onTopicOverride?.(selectedTopic)
    } catch (e) {
      console.error('Topic override failed:', e)
    }
  }

  const handleStop = async () => {
    try {
      // LiveKit interviews use the livekit-specific stop endpoint which plays
      // a closing statement and generates a transcript report before exiting.
      await fetch(`/api/interviews/livekit/${interviewId}/stop`, { method: 'POST' })
    } catch (e) {
      console.error('Stop failed:', e)
    }
    onStop()
  }

  if (!canOperator) return null

  return (
    <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
      <button
        onClick={handleStop}
        style={{
          background: '#ef4444',
          color: '#fff',
          border: 'none',
          borderRadius: 6,
          padding: '6px 14px',
          fontSize: 13,
          fontWeight: 600,
          cursor: 'pointer',
        }}
      >
        Stop Interview
      </button>

      <button
        onClick={() => setShowOverride(!showOverride)}
        style={{
          background: '#f3f4f6',
          color: '#374151',
          border: '1px solid #d1d5db',
          borderRadius: 6,
          padding: '6px 14px',
          fontSize: 13,
          cursor: 'pointer',
        }}
      >
        Override Topic
      </button>

      {showOverride && (
        <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
          <select
            value={selectedTopic}
            onChange={e => setSelectedTopic(e.target.value)}
            style={{
              padding: '6px 10px',
              borderRadius: 6,
              border: '1px solid #d1d5db',
              fontSize: 13,
              minWidth: 160,
            }}
          >
            <option value="">Select topic...</option>
            {topics.map(t => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
          <button
            onClick={handleOverride}
            disabled={!selectedTopic}
            style={{
              background: selectedTopic ? '#3b82f6' : '#d1d5db',
              color: '#fff',
              border: 'none',
              borderRadius: 6,
              padding: '6px 12px',
              fontSize: 13,
              cursor: selectedTopic ? 'pointer' : 'not-allowed',
              fontWeight: 600,
            }}
          >
            Apply
          </button>
        </div>
      )}

      {overrideSent && (
        <span style={{ fontSize: 12, color: '#166534', fontWeight: 500 }}>
          Topic override applied
        </span>
      )}

      {onViewReport && (
        <button
          onClick={onViewReport}
          style={{
            background: '#f3f4f6',
            color: '#374151',
            border: '1px solid #d1d5db',
            borderRadius: 6,
            padding: '6px 14px',
            fontSize: 13,
            cursor: 'pointer',
          }}
        >
          View Report
        </button>
      )}
    </div>
  )
}

export default InterviewControls
