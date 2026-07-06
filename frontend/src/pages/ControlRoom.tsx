import { useState, useCallback, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import useResearcherWS from '@/hooks/useResearcherWS'
import TopicCoverageMap from '@/components/TopicCoverageMap'
import UrgencyHUD from '@/components/UrgencyHUD'
import CompletenessScore from '@/components/CompletenessScore'
import TranscriptionFeed from '@/components/TranscriptionFeed'
import InterviewControls from '@/components/InterviewControls'
import InterviewList from '@/components/InterviewList'
import ConnectionStatus from '@/components/ConnectionStatus'

interface ControlRoomProps {
  interviewId: string
}

function ControlRoom({ interviewId }: ControlRoomProps) {
  const navigate = useNavigate()
  const [activeInterviewId, setActiveInterviewId] = useState(interviewId)
  const [starting, setStarting] = useState(false)
  const [stopped, setStopped] = useState(false)
  const [reportPath, setReportPath] = useState<string | null>(null)
  const [topicsInput, setTopicsInput] = useState('specialty pet food brand perception, premium pricing willingness, natural ingredient trust, purchase decision drivers')
  const [durationMins, setDurationMins] = useState(60)

  const navigateRef = useRef(navigate)
  navigateRef.current = navigate

  const handleStartInterview = useCallback(async () => {
    setStarting(true)
    try {
      const topics = topicsInput
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean)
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
        // Only navigate if the backend assigned a different ID (e.g. on conflict)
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

  const { connected, snapshot, messages, reconnect } = useResearcherWS({
    interviewId: activeInterviewId,
    onStateUpdate: useCallback(() => {
      // Could dispatch to a store here
    }, []),
  })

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
  }, [])

  const handleTopicOverride = useCallback((_topic: string) => {
    // Topic override is sent via API, no local state needed
  }, [])

  const handleViewReport = useCallback(() => {
    // Show report from disk path if we have it; otherwise fall back to API
    const path = reportPath
      ? `/api/reports/${encodeURIComponent(reportPath)}`
      : `/api/reports/${activeInterviewId}`
    window.open(path, '_blank')
  }, [reportPath, activeInterviewId])

  // Use snapshot topics when available; fall back to the researcher's input box
  const topicsFromInput = topicsInput.split(',').map(t => t.trim()).filter(Boolean)
  const topics = snapshot && Object.keys(snapshot.topic_coverage || {}).length > 0
    ? Object.keys(snapshot.topic_coverage)
    : topicsFromInput
  const topicConfidence = snapshot?.topic_confidence || {}
  const topicTurnCounts = snapshot?.topic_turn_counts || {}

  return (
    <div style={{ display: 'flex', height: '100vh', background: '#f9fafb', fontSize: 13 }}>
      {/* Left sidebar: Interview list */}
      <div
        style={{
          width: 240,
          background: '#fff',
          borderRight: '1px solid #e5e7eb',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        <div style={{ padding: '12px 14px', borderBottom: '1px solid #e5e7eb', fontWeight: 700, fontSize: 14, color: '#1f2937' }}>
          Interviews
        </div>
        <div style={{ flex: 1, overflowY: 'auto', padding: 8 }}>
          <InterviewList onSelect={handleSelectInterview} activeId={activeInterviewId} />
        </div>
      </div>

      {/* Main content area */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        {/* Top bar: connection status + controls */}
        <div style={{
          background: '#fff',
          borderBottom: '1px solid #e5e7eb',
          padding: '8px 16px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <span style={{ fontWeight: 700, fontSize: 15, color: '#1f2937' }}>
              Control Room
            </span>
            <span style={{ fontSize: 11, color: '#6b7280' }}>
              ID: {activeInterviewId}
            </span>
            <a
              href={`/interview/${activeInterviewId}`}
              target="_blank"
              rel="noopener noreferrer"
              style={{ fontSize: 11, color: '#3b82f6', textDecoration: 'none' }}
              title="Share this link with the respondent"
            >
              Respondent link ↗
            </a>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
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
                width: 280,
                color: '#374151',
              }}
              title="Comma-separated research topics"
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
                width: 68,
                color: '#374151',
                textAlign: 'center',
              }}
              title="Interview duration in minutes"
            />
            <span style={{ fontSize: 11, color: '#9ca3af', whiteSpace: 'nowrap' }}>min</span>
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
              {starting ? 'Starting...' : 'Start Interview'}
            </button>
          </div>
          <InterviewControls
            interviewId={activeInterviewId}
            onStop={handleStop}
            onTopicOverride={handleTopicOverride}
            topics={topics}
            canOperator={!stopped}
            onViewReport={handleViewReport}
          />
        </div>

        <ConnectionStatus state={connected ? 'connected' : 'disconnected'} onReconnect={reconnect} />

        {stopped && (
          <div style={{
            background: '#f0fdf4',
            borderBottom: '1px solid #86efac',
            padding: '8px 16px',
            display: 'flex',
            alignItems: 'center',
            gap: 10,
            fontSize: 13,
            color: '#166534',
          }}>
            <span style={{ fontWeight: 600 }}>✓ Interview stopped.</span>
            {reportPath
              ? <span>Transcript saved: <code style={{ fontSize: 12 }}>{reportPath}</code></span>
              : <span>No transcript (no turns completed).</span>
            }
            <button
              onClick={() => { setStopped(false); setReportPath(null) }}
              style={{ marginLeft: 'auto', fontSize: 12, color: '#166534',
                       background: 'none', border: 'none', cursor: 'pointer' }}
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Main content grid */}
        <div style={{
          flex: 1,
          overflow: 'auto',
          padding: 16,
          display: 'grid',
          gridTemplateColumns: '1fr 300px',
          gridTemplateRows: 'auto 1fr',
          gap: 16,
        }}>
          {/* Top row: coverage map (spans full width) */}
          <div
            style={{
              gridColumn: '1 / -1',
              background: '#fff',
              borderRadius: 8,
              border: '1px solid #e5e7eb',
              padding: 14,
            }}
          >
            <div style={{ fontWeight: 600, fontSize: 14, color: '#374151', marginBottom: 10 }}>
              Topic Coverage
            </div>
            <TopicCoverageMap
              topicCoverage={snapshot?.topic_coverage || {}}
              topicConfidence={topicConfidence}
              topicTurnCounts={topicTurnCounts}
              conversationSummary={snapshot?.conversation_summary || ''}
            />
          </div>

          {/* Left column: time + completeness + transcription */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14, overflow: 'hidden' }}>
            <div
              style={{
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 14, color: '#374151', marginBottom: 10, textAlign: 'center' }}>
                Time Remaining
              </div>
              <UrgencyHUD
                elapsedMins={snapshot?.time_elapsed_mins || 0}
                allocatedMins={snapshot?.time_allocated_mins || 15}
                urgencyLevel={snapshot?.urgency_level || 'normal'}
              />
            </div>

            <div
              style={{
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
              }}
            >
              <CompletenessScore score={snapshot?.completeness_score || 0} />
            </div>

            <div
              style={{
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
                flex: 1,
                overflow: 'hidden',
                display: 'flex',
                flexDirection: 'column',
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 14, color: '#374151', marginBottom: 10 }}>
                Live Transcription
              </div>
              <div style={{ flex: 1, overflow: 'hidden' }}>
                <TranscriptionFeed messages={messages} />
              </div>
            </div>
          </div>

          {/* Right column: current topic + summary */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div
              style={{
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 14, color: '#374151', marginBottom: 10 }}>
                Current Focus
              </div>
              <div style={{ fontSize: 13, color: '#4b5563' }}>
                <div style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 11, color: '#9ca3af', fontWeight: 500 }}>TOPIC</span>
                  <div style={{ fontWeight: 600, marginTop: 2 }}>
                    {snapshot?.current_topic || 'Not set'}
                  </div>
                </div>
                <div style={{ marginBottom: 8 }}>
                  <span style={{ fontSize: 11, color: '#9ca3af', fontWeight: 500 }}>TURNS</span>
                  <div style={{ fontWeight: 600, marginTop: 2 }}>
                    {snapshot?.turn_count || 0}
                  </div>
                </div>
                {snapshot?.topic_transition_text && (
                  <div>
                    <span style={{ fontSize: 11, color: '#9ca3af', fontWeight: 500 }}>TRANSITION</span>
                    <div style={{ fontStyle: 'italic', marginTop: 2, fontSize: 12 }}>
                      {snapshot.topic_transition_text}
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div
              style={{
                background: '#fff',
                borderRadius: 8,
                border: '1px solid #e5e7eb',
                padding: 14,
                flex: 1,
                overflow: 'auto',
              }}
            >
              <div style={{ fontWeight: 600, fontSize: 14, color: '#374151', marginBottom: 10 }}>
                Conversation Summary
              </div>
              <div style={{ fontSize: 12, color: '#4b5563', lineHeight: 1.6 }}>
                {snapshot?.conversation_summary || 'No summary available yet'}
              </div>
              <p style={{ marginTop: 8, fontSize: 10, color: '#9ca3af', fontStyle: 'italic' }}>
                Only summarized topics shown — no verbatim transcripts
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

export default ControlRoom
