/**
 * Respondent "Focus Mode" view — LiveKit E2E edition.
 *
 * Device selection and mic permission happen on RespondentLanding before the
 * user reaches this page. Preferred device IDs are stored in sessionStorage
 * and applied to the LiveKit room options here.
 */

import { useParams, useNavigate } from 'react-router-dom'
import { useState, useEffect, useRef, useCallback } from 'react'
import {
  LiveKitRoom,
  RoomAudioRenderer,
  useConnectionState,
} from '@livekit/components-react'
import '@livekit/components-styles'

import SpeechOrb from '../components/SpeechOrb'
import type { OrbState } from '../components/SpeechOrb'
import CoverageDigest from '../components/CoverageDigest'
import TopicTransition from '../components/TopicTransition'
import ConnectionStatus from '../components/ConnectionStatus'
import useResearcherWS from '../hooks/useResearcherWS'
import type { InterviewStateSnapshot } from '../types/interview'

// OrbState imported from SpeechOrb

// ---------------------------------------------------------------------------
// Inner component inside LiveKitRoom
// ---------------------------------------------------------------------------

function InterviewUI({
  fetchError,
  wsConnected,
  wsError,
  snapshot,
  interviewEnded,
  agentReady,
  agentStatus,
  onRetryAudio,
}: {
  fetchError: string | null
  wsConnected: boolean
  wsError: string | null
  snapshot: InterviewStateSnapshot | null
  interviewEnded: boolean
  agentReady: boolean
  agentStatus: string
  onRetryAudio: () => void
}) {
  const _connState = useConnectionState()
  const livekitConnected: boolean = typeof _connState === 'string' && _connState === 'connected'

  // Derive orb state from agentStatus (broadcast by backend at each transition).
  // Never use remote track presence — the track is always published (even in silence).
  const effectiveOrbState: OrbState = (() => {
    if (!agentReady) return 'idle'
    if (agentStatus === 'speaking')  return 'speaking'
    if (agentStatus === 'thinking')  return 'thinking'
    if (agentStatus === 'listening') return 'listening'
    return 'listening' // default once interview starts
  })()

  const connectionIssues: string[] = []
  if (fetchError) connectionIssues.push(`Token fetch failed: ${fetchError}`)
  if (!wsConnected && !wsError) connectionIssues.push('Researcher connection unavailable')
  if (wsError) connectionIssues.push(wsError)
  if (!livekitConnected) connectionIssues.push('LiveKit not connected')

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        background: '#f9fafb',
        padding: 16,
      }}
    >
      <ConnectionStatus
        state={wsConnected ? (wsError ? 'degraded' : 'connected') : 'disconnected'}
        onReconnect={() => window.location.reload()}
      />

      {!interviewEnded ? (
        <>
          {!agentReady ? (
            /* Waiting state: agent hasn't confirmed readiness yet */
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: 48, marginBottom: 16 }}>
                {livekitConnected ? '\u{1F3A4}' : '\u{1F4E6}'}
              </div>
              <h2 style={{ fontSize: 20, fontWeight: 600, color: '#111827', marginBottom: 8 }}>
                {livekitConnected ? 'Waiting for interviewer...' : 'Connecting to interview...'}
              </h2>
              <p style={{ fontSize: 14, color: '#6b7280', marginBottom: 16 }}>
                {livekitConnected
                  ? 'The interviewer will begin shortly. Make sure your microphone is enabled.'
                  : 'Setting up your audio connection. Please wait a moment.'}
              </p>
              {connectionIssues.length > 0 && (
                <div style={{
                  background: '#fef3c7',
                  border: '1px solid #f59e0b',
                  borderRadius: 8,
                  padding: '10px 16px',
                  fontSize: 13,
                  color: '#92400e',
                  maxWidth: 400,
                  margin: '0 auto',
                }}>
                  {connectionIssues.map((issue, i) => (
                    <div key={i}>{issue}</div>
                  ))}
                </div>
              )}
              {onRetryAudio && (
                <button
                  onClick={onRetryAudio}
                  style={{
                    marginTop: 16,
                    padding: '8px 20px',
                    background: '#3b82f6',
                    color: '#fff',
                    border: 'none',
                    borderRadius: 6,
                    fontSize: 14,
                    fontWeight: 500,
                    cursor: 'pointer',
                  }}
                >
                  Retry Audio
                </button>
              )}
            </div>
          ) : (
            <>
              <TopicTransition
                topicTransitionText={snapshot?.topic_transition_text ?? null}
                previousTopic={snapshot?.previous_topic ?? null}
                currentTopic={snapshot?.current_topic ?? null}
              />
              <SpeechOrb state={effectiveOrbState} size={140} />
              {snapshot?.current_topic && (
                <p style={{ marginTop: 8, fontSize: 15, color: '#6b7280', fontWeight: 500 }}>
                  {snapshot.current_topic}
                </p>
              )}
              <CoverageDigest
                conversationSummary={snapshot?.conversation_summary ?? ''}
                topicCoverage={snapshot?.topic_coverage ?? {}}
              />
            </>
          )}
        </>
      ) : (
        <div style={{ textAlign: 'center' }}>
          <h1 style={{ fontSize: 24, fontWeight: 600, color: '#111827', marginBottom: 12 }}>
            Thank you!
          </h1>
          <p style={{ fontSize: 14, color: '#6b7280' }}>
            Your interview has been completed. Your responses have been recorded.
          </p>
        </div>
      )}
    </div>
  )
}

function RespondentView() {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()
  if (!id) {
    return <div style={{ padding: 32, textAlign: 'center' }}>Invalid interview ID</div>
  }

  const [snapshot, setSnapshot] = useState<InterviewStateSnapshot | null>(null)
  const [token, setToken] = useState<string>('')
  const [roomName, setRoomName] = useState<string>('')
  const [livekitUrl, setLivekitUrl] = useState<string>('')
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [agentReady, setAgentReady] = useState(false)
  const [interviewExists, setInterviewExists] = useState<boolean | null>(null)
  const agentCheckTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  // Check if the interview exists and is running
  useEffect(() => {
    let cancelled = false
    fetch(`/api/interviews/${id}`)
      .then((res) => {
        if (cancelled) return
        if (res.ok) {
          return res.json()
        }
        throw new Error('not_found')
      })
      .then(() => {
        if (cancelled) return
        setInterviewExists(true)
      })
      .catch(() => {
        if (cancelled) return
        setInterviewExists(false)
      })
    return () => { cancelled = true }
  }, [id])

  // Fetch LiveKit connection details from backend (only if interview exists)
  useEffect(() => {
    if (interviewExists !== true) return
    let cancelled = false
    fetch(`/api/livekit/room?interview_id=${id}`, { method: 'POST' })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data) => {
        if (cancelled) return
        setToken(data.token)
        setRoomName(data.room_name)
        setLivekitUrl(data.url)
      })
      .catch((err) => {
        if (cancelled) return
        setFetchError(err.message)
      })
    return () => { cancelled = true }
  }, [id, interviewExists])

  // Poll agent readiness: check if the agent has started the interview
  // The agent broadcasts a state snapshot after playing the greeting,
  // so checking if the interview is "running" means the agent is active.
  const checkAgentReady = useCallback(async () => {
    try {
      const res = await fetch(`/api/interviews/${id}`)
      if (res.ok) {
        const data = await res.json()
        // If the interview is running, the agent is likely active
        if (data.status === 'running') {
          setAgentReady(true)
          // Clear the timer once we know the agent is ready
          if (agentCheckTimerRef.current) {
            clearTimeout(agentCheckTimerRef.current)
            agentCheckTimerRef.current = null
          }
        }
      }
    } catch {
      // Ignore errors during polling
    }
  }, [id])

  // Start polling after token is fetched
  useEffect(() => {
    if (!token) return

    // Initial check
    checkAgentReady()

    // Poll every 2 seconds for up to 60 seconds (30 checks)
    let checkCount = 0
    const startPolling = async () => {
      if (agentReady || checkCount >= 30) return
      checkCount++
      await checkAgentReady()
      if (!agentReady) {
        agentCheckTimerRef.current = setTimeout(startPolling, 2000)
      }
    }
    agentCheckTimerRef.current = setTimeout(startPolling, 2000)

    return () => {
      if (agentCheckTimerRef.current) {
        clearTimeout(agentCheckTimerRef.current)
      }
    }
  }, [token, checkAgentReady, agentReady])

  // Subscribe to researcher WebSocket for state + agent_status updates
  const { connected: wsConnected, error: wsError, agentStatus } = useResearcherWS({
    interviewId: id,
    onStateUpdate: (s) => {
      setSnapshot(s)
      // Agent is definitely ready if we received a state snapshot
      if (!agentReady) {
        setAgentReady(true)
        if (agentCheckTimerRef.current) {
          clearTimeout(agentCheckTimerRef.current)
          agentCheckTimerRef.current = null
        }
      }
    },
  })

  const interviewEnded = Boolean(!wsConnected && snapshot && !wsError)

  // Retry audio: navigate away and back to force re-request of mic permissions
  const handleRetryAudio = useCallback(() => {
    navigate(`/interview/${id}`, { replace: true })
  }, [navigate, id])

  // Show "interview not found" message
  if (interviewExists === false) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: '#f9fafb',
        }}
      >
        <div style={{ textAlign: 'center', maxWidth: 400 }}>
          <div style={{ fontSize: 48, marginBottom: 16 }}> Waiting </div>
          <h2 style={{ fontSize: 20, fontWeight: 600, color: '#111827', marginBottom: 8 }}>
            Waiting for interviewer...
          </h2>
          <p style={{ fontSize: 14, color: '#6b7280', marginBottom: 16 }}>
            The interview hasn't started yet. Please wait while the researcher begins the session.
          </p>
          <button
            onClick={() => window.location.reload()}
            style={{
              padding: '8px 20px',
              background: '#3b82f6',
              color: '#fff',
              border: 'none',
              borderRadius: 6,
              fontSize: 14,
              fontWeight: 500,
              cursor: 'pointer',
            }}
          >
            Refresh
          </button>
        </div>
      </div>
    )
  }

  // Render nothing until token is fetched
  if (!token || !roomName || !livekitUrl) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: '#f9fafb',
        }}
      >
        <div style={{ textAlign: 'center' }}>
          <p style={{ fontSize: 16, color: '#6b7280' }}>
            {fetchError ? `Connection error: ${fetchError}` : 'Connecting to interview...'}
          </p>
        </div>
      </div>
    )
  }

  // Apply device preferences stored by RespondentLanding (set before joining)
  const preferredMic = sessionStorage.getItem('preferredMic') || undefined
  const preferredSpeaker = sessionStorage.getItem('preferredSpeaker') || undefined

  const roomOptions = {
    audioCaptureDefaults: {
      deviceId: preferredMic,
    },
    // Speaker device routing (where supported by browser)
    ...(preferredSpeaker ? { audioOutput: { deviceId: preferredSpeaker } } : {}),
  }

  return (
    <LiveKitRoom
      serverUrl={livekitUrl}
      token={token}
      audio={true}
      options={roomOptions}
      style={{ minHeight: '100vh' }}
    >
      {/* RoomAudioRenderer plays all remote audio tracks (agent TTS).
          Browser autoplay is already unlocked: the user clicked a button on
          RespondentLanding which triggered getUserMedia — a user gesture that
          permanently unlocks audio for this session. No StartAudio needed. */}
      <RoomAudioRenderer />
      <InterviewUI
        fetchError={fetchError}
        wsConnected={wsConnected}
        wsError={wsError}
        snapshot={snapshot}
        interviewEnded={interviewEnded}
        agentReady={agentReady}
        agentStatus={agentStatus}
        onRetryAudio={handleRetryAudio}
      />
    </LiveKitRoom>
  )
}

export default RespondentView
