import { useEffect, useRef, useState, useCallback } from 'react'

export interface InterviewStateSnapshot {
  topic_coverage: Record<string, string>
  urgency_level: string | null
  time_elapsed_mins: number
  turn_count: number
  current_topic: string | null
  conversation_summary: string
  completeness_score: number
  last_user_response: string
  last_interviewer_utterance: string
  previous_topic: string | null
  topic_transition_text: string | null
  timestamp: number
}

type ServerMessageType =
  | { type: 'tts_audio'; data: string }
  | { type: 'state'; data: InterviewStateSnapshot }
  | { type: 'ready' }
  | { type: 'error'; message: string }
  | { type: 'connected'; session_id: string; timestamp: number }
  | { type: 'initial'; interview_id: string; timestamp: number }

export interface UseInterviewWebSocketOptions {
  interviewId: string
  onStateUpdate?: (snapshot: InterviewStateSnapshot) => void
  onTtsAudio?: (audioBase64: string) => void
  onStatusChange?: (status: 'connecting' | 'ready' | 'speaking' | 'listening' | 'error') => void
  onAudioReady?: () => void  // Called when backend is ready to receive mic audio
}

/**
 * Manages a single WebSocket connection for the respondent interview.
 * Handles both state updates and audio streaming (TTS in, mic audio out).
 */
function useInterviewWebSocket({
  interviewId,
  onStateUpdate,
  onTtsAudio,
  onStatusChange,
  onAudioReady,
}: UseInterviewWebSocketOptions) {
  const [connected, setConnected] = useState(false)
  const [status, setStatus] = useState<'connecting' | 'ready' | 'error'>('connecting')
  const [error, setError] = useState<string | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const audioReadyRef = useRef(false) // true once backend sends "ready" after interview starts
  const reconnectCountRef = useRef(0)
  const MAX_RECONNECTS = 5
  const intentionalCloseRef = useRef(false) // true when disconnect() was called
  const startedRef = useRef(false) // true once sendStart has been called
  const listeningRef = useRef(false) // true when frontend should send audio

  const connect = useCallback(() => {
    // Guard: don't open a second connection if one is already in progress
    if (wsRef.current && wsRef.current.readyState === WebSocket.CONNECTING) {
      console.log('[WS] SKIP: already connecting')
      return
    }

    // Connect directly to backend — Vite's WS proxy doesn't forward properly
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = '127.0.0.1:8000'
    const url = `${protocol}//${host}/ws/interview/${interviewId}`

    console.log('[WS] Connecting:', url)
    const ws = new WebSocket(url)
    wsRef.current = ws

    ws.onopen = () => {
      console.log('[WS] OPEN')
      reconnectCountRef.current = 0 // Reset on successful connection
      setConnected(true)
      setError(null)
      setStatus('connecting')
    }

    ws.onmessage = (event) => {
      try {
        const msg: ServerMessageType = JSON.parse(event.data)
        console.log('[WS] RECVD type=%s', msg.type, msg.type === 'state' ? msg.data : '')
        if (msg.type === 'state') {
          onStateUpdate?.(msg.data)
        } else if (msg.type === 'tts_audio') {
          onTtsAudio?.(msg.data)
        } else if (msg.type === 'error') {
          setError(msg.message)
          setStatus('error')
          onStatusChange?.('error')
        } else if (msg.type === 'connected') {
          // Server is ready, waiting for client to signal start
          console.log('[WS] RECVD connected')
          setStatus('ready')
          onStatusChange?.('ready')
        } else if (msg.type === 'initial') {
          console.log('[WS] RECVD initial')
          setStatus('ready')
          onStatusChange?.('ready')
        } else if (msg.type === 'ready') {
          // Backend is ready to receive mic audio (interview has started)
          console.log('[WS] RECVD ready — enabling mic')
          audioReadyRef.current = true
          onAudioReady?.()
        }
      } catch (err) {
        console.error('[WS] Failed to parse:', event.data, err)
      }
    }

    ws.onerror = (e) => {
      console.error('[WS] ERROR', e)
      setError('WebSocket connection error')
      setStatus('error')
      onStatusChange?.('error')
    }

    ws.onclose = (e) => {
      console.log('[WS] CLOSE code=%d reason=%s intentional=%s', e.code, e.reason, intentionalCloseRef.current)
      setConnected(false)
      if (intentionalCloseRef.current) {
        intentionalCloseRef.current = false
        return // disconnect() was called — don't reconnect
      }
      // Unexpected close — auto-reconnect after 3s, but limit attempts
      reconnectCountRef.current += 1
      if (reconnectCountRef.current <= MAX_RECONNECTS) {
        reconnectTimerRef.current = setTimeout(connect, 3000)
      } else {
        console.error('[WS] Max reconnects reached')
        setError('Backend connection failed. Is the server running on port 8000?')
        setStatus('error')
      }
    }
  }, [interviewId, onStateUpdate, onTtsAudio, onStatusChange, onAudioReady, MAX_RECONNECTS])

  const disconnect = useCallback(() => {
    intentionalCloseRef.current = true // Mark as intentional so onclose won't reconnect
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
    reconnectCountRef.current = 0
    wsRef.current?.close()
    wsRef.current = null
    setConnected(false)
  }, [])

  const sendAudioFrame = useCallback((audioBase64: string) => {
    if (!listeningRef.current) {
      return // Don't send — not in listening mode (AI is speaking)
    }
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'audio_frame', data: audioBase64 }))
    }
  }, [])

  const sendTtsPlaybackDone = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      console.log('[WS] SEND tts_playback_done')
      wsRef.current.send(JSON.stringify({ type: 'tts_playback_done' }))
    }
  }, [])

  const sendStart = useCallback(() => {
    if (startedRef.current) {
      console.log('[WS] SEND start SKIPPED: already sent')
      return
    }
    startedRef.current = true
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      console.log('[WS] SEND start')
      wsRef.current.send(JSON.stringify({ type: 'start' }))
    }
  }, [])

  useEffect(() => {
    connect()
    return disconnect
  }, [connect, disconnect])

  return {
    connected,
    status,
    error,
    reconnect: connect,
    disconnect,
    sendAudioFrame,
    sendTtsPlaybackDone,
    sendStart,
    setListening: (listening: boolean) => { listeningRef.current = listening },
  }
}

export default useInterviewWebSocket
