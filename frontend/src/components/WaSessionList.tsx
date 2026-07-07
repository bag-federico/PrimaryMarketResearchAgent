import type { WaSessionSummary } from '@/types/whatsapp'

interface WaSessionListProps {
  sessions: WaSessionSummary[]
  selectedId: string | null
  onSelect: (id: string) => void
}

const STATUS_CHIP: Record<string, { bg: string; color: string; dot: string }> = {
  active:               { bg: '#dcfce7', color: '#166534', dot: '#22c55e' },
  invited:              { bg: '#fef9c3', color: '#854d0e', dot: '#eab308' },
  awaiting_respondent:  { bg: '#fef9c3', color: '#854d0e', dot: '#eab308' },
  completed:            { bg: '#f3f4f6', color: '#374151', dot: '#9ca3af' },
  expired:              { bg: '#fef2f2', color: '#991b1b', dot: '#ef4444' },
  opted_out:            { bg: '#fef2f2', color: '#991b1b', dot: '#ef4444' },
}

function relativeTime(iso: string | null): string {
  if (!iso) return '—'
  const diff = Date.now() - new Date(iso).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  const hrs = Math.floor(mins / 60)
  if (hrs < 24) return `${hrs}h ago`
  const days = Math.floor(hrs / 24)
  return `${days}d ago`
}

function WaSessionList({ sessions, selectedId, onSelect }: WaSessionListProps) {
  if (sessions.length === 0) {
    return (
      <div style={{ padding: 24, color: '#9ca3af', fontSize: 13, textAlign: 'center' }}>
        No sessions yet. Use [+ New Interview] to start one.
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      {sessions.map((s) => {
        const chip = STATUS_CHIP[s.status] ?? STATUS_CHIP.completed
        const isSelected = s.interview_id === selectedId
        return (
          <button
            key={s.interview_id}
            onClick={() => onSelect(s.interview_id)}
            style={{
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
              padding: '10px 14px',
              background: isSelected ? '#eff6ff' : '#fff',
              border: isSelected ? '1px solid #bfdbfe' : '1px solid transparent',
              borderRadius: 8,
              cursor: 'pointer',
              textAlign: 'left',
              transition: 'background 0.15s',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 13, fontWeight: 600, color: '#111827', fontFamily: 'monospace' }}>
                {s.phone_masked}
              </span>
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                  fontSize: 11,
                  fontWeight: 600,
                  padding: '2px 8px',
                  borderRadius: 12,
                  background: chip.bg,
                  color: chip.color,
                }}
              >
                <span
                  style={{
                    width: 6,
                    height: 6,
                    borderRadius: '50%',
                    background: chip.dot,
                    display: 'inline-block',
                  }}
                />
                {s.status.replace('_', ' ')}
              </span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#6b7280' }}>
              <span>
                {s.turn_count} / {s.max_turns} turns
              </span>
              <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                {s.modality_last === 'voice_note' ? '🎙' : s.modality_last === 'text' ? '💬' : null}
                {relativeTime(s.last_activity)}
              </span>
            </div>
          </button>
        )
      })}
    </div>
  )
}

export default WaSessionList
