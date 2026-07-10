import { useEffect, useRef, useState, useCallback } from 'react'
import type { InterviewStateSnapshot, ConversationMessage, VoiceMeta } from '@/types/interview'

type ServerMessageType =
  | { type: 'initial'; interview_id: string; timestamp: number }
  | { type: 'state'; data: InterviewStateSnapshot }
  | { type: 'agent_status'; status: string }
  | { type: 'connected'; session_id: string; timestamp: number }

function parseMessage(msg: string): ConversationMessage | null {
  try {
    const parsed = JSON.parse(msg)
    const role = parsed.type || parsed.role
    if (role === 'human' || role === 'ai' || role === 'HumanMessage' || role === 'AIMessage') {
      const out: ConversationMessage = {
        type: role === 'ai' || role === 'AIMessage' ? 'ai' : 'human',
        content: typeof parsed.content === 'string' ? parsed.content : String(parsed.content),
        timestamp: parsed.timestamp || Date.now() / 1000,
      }
      if (parsed.voice_meta) out.voice_meta = parsed.voice_meta as VoiceMeta
      return out
    }
  } catch {
    // Not a message object
  }
  return null
}

interface UseResearcherWSOptions {
  interviewId: string
  onStateUpdate?: (snapshot: InterviewStateSnapshot) => void
  onAgentStatus?: (status: string) => void
}

function useResearcherWS({ interviewId, onStateUpdate, onAgentStatus }: UseResearcherWSOptions) {
  const [connected, setConnected] = useState(false)
  const [snapshot, setSnapshot] = useState<InterviewStateSnapshot | null>(null)
  const [messages, setMessages] = useState<ConversationMessage[]>([])
  const [agentStatus, setAgentStatus] = useState<string>('idle')
  const [error, setError] = useState<string | null>(null)
  const onAgentStatusRef = useRef(onAgentStatus)
  onAgentStatusRef.current = onAgentStatus
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const cancelledRef = useRef(false)

  // Keep a stable ref to the latest onStateUpdate so callers can pass inline
  // arrow functions without triggering the connect useEffect on every render.
  const onStateUpdateRef = useRef(onStateUpdate)
  onStateUpdateRef.current = onStateUpdate

  const connect = useCallback(() => {
    // Reset cancelled flag so reconnects work after React StrictMode's
    // double-effect tears down and re-establishes the connection.
    cancelledRef.current = false

    // VITE_WS_BASE (set in .env.development) bypasses Vite 6.x's upgrade handler,
    // which intercepts all /ws connections before the proxy rule fires and
    // immediately closes them (it speaks the Vite HMR protocol, not ours).
    // In production (no env var, FastAPI serves the built assets), the WS
    // goes to the same host that served the page.
    const wsBase = import.meta.env.VITE_WS_BASE
      ?? (() => {
          const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
          return `${proto}//${window.location.host || '127.0.0.1:8000'}`
        })()
    const url = `${wsBase}/ws/researcher/${interviewId}`

    const ws = new WebSocket(url)
    wsRef.current = ws

    ws.onopen = () => {
      setConnected(true)
      setError(null)
    }

    ws.onmessage = (event) => {
      try {
        const msg: ServerMessageType = JSON.parse(event.data)
        if (msg.type === 'state') {
          setSnapshot(msg.data)
          // Read the latest callback from the ref — never a stale closure
          onStateUpdateRef.current?.(msg.data)
          if (msg.data.conversation_history) {
            // Replace (not append) — the snapshot already contains the full recent history,
            // so appending would create duplicates on every state update.
            const allMsgs: ConversationMessage[] = []
            for (const m of msg.data.conversation_history as Record<string, unknown>[]) {
              const parsed = parseMessage(JSON.stringify(m))
              if (parsed) allMsgs.push(parsed)
            }
            setMessages(allMsgs)
          }
        } else if (msg.type === 'agent_status') {
          setAgentStatus(msg.status)
          onAgentStatusRef.current?.(msg.status)
        } else if (msg.type === 'initial' || msg.type === 'connected') {
          // Connected — waiting for first state snapshot
        }
      } catch {
        setError('Failed to parse WebSocket message')
      }
    }

    ws.onerror = () => {
      setError('WebSocket connection error')
    }

    ws.onclose = () => {
      setConnected(false)
      if (!cancelledRef.current) {
        reconnectTimerRef.current = setTimeout(connect, 3000)
      }
    }
  // onStateUpdate deliberately excluded — stored in onStateUpdateRef so
  // inline callbacks in callers don't recreate connect on every render.
  }, [interviewId])  // eslint-disable-line react-hooks/exhaustive-deps

  const disconnect = useCallback(() => {
    cancelledRef.current = true
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
    wsRef.current?.close()
    wsRef.current = null
    setConnected(false)
  }, [])

  useEffect(() => {
    connect()
    return () => {
      cancelledRef.current = true
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current)
        reconnectTimerRef.current = null
      }
      wsRef.current?.close()
      wsRef.current = null
      setConnected(false)
    }
  }, [connect])

  return { connected, snapshot, messages, agentStatus, error, reconnect: connect, disconnect }
}

export default useResearcherWS
