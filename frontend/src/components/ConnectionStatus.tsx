import { useEffect, useState } from 'react'

type ConnectionState =
  | 'connecting'
  | 'connected'
  | 'degraded'
  | 'disconnected'

interface ConnectionStatusProps {
  state: ConnectionState
  onReconnect?: () => void
}

const RECONNECT_TIMEOUT_MS = 10_000

function ConnectionStatus({ state, onReconnect }: ConnectionStatusProps) {
  const [showMessage, setShowMessage] = useState(false)
  const [disconnectedAt, setDisconnectedAt] = useState<number | null>(null)

  const config: Record<ConnectionState, { label: string; color: string; bg: string }> = {
    connecting: { label: 'Connecting...', color: '#6b7280', bg: '#f3f4f6' },
    connected: { label: 'Connected', color: '#166534', bg: '#dcfce7' },
    degraded: { label: 'Connection unstable', color: '#854d0e', bg: '#fef9c3' },
    disconnected: { label: 'Disconnected', color: '#991b1b', bg: '#fee2e2' },
  }

  const { label, color, bg } = config[state]

  // Show reconnect prompt after timeout
  useEffect(() => {
    if (state === 'disconnected') {
      setShowMessage(false)
      const now = Date.now()
      setDisconnectedAt(now)

      const timer = setTimeout(() => setShowMessage(true), RECONNECT_TIMEOUT_MS)
      return () => clearTimeout(timer)
    } else {
      if (state === 'connected' && disconnectedAt) {
        // Reconnected after disconnect — show briefly
        setShowMessage(true)
        const timer = setTimeout(() => setShowMessage(false), 2000)
        return () => clearTimeout(timer)
      }
      setShowMessage(false)
    }
  }, [state, disconnectedAt])

  return (
    <div
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        zIndex: 200,
        background: bg,
        color,
        fontSize: 13,
        fontWeight: 500,
        padding: '6px 16px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 12,
        opacity: showMessage || state === 'connecting' ? 1 : 0,
        transition: 'opacity 0.3s ease',
        pointerEvents: (showMessage && state === 'disconnected') ? 'auto' : 'none',
      }}
    >
      <span
        style={{
          width: 8,
          height: 8,
          borderRadius: '50%',
          background: color,
          display: 'inline-block',
          flexShrink: 0,
        }}
      />
      <span>{label}</span>
      {showMessage && state === 'disconnected' && onReconnect && (
        <button
          onClick={onReconnect}
          style={{
            background: color,
            color: '#fff',
            border: 'none',
            borderRadius: 4,
            padding: '3px 10px',
            fontSize: 12,
            cursor: 'pointer',
            fontWeight: 600,
          }}
        >
          Reconnect
        </button>
      )}
    </div>
  )
}

export default ConnectionStatus
