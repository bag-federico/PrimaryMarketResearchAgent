import { useState } from 'react'

interface WaNewInterviewModalProps {
  onClose: () => void
  onCreated: (interviewId: string) => void
}

const TIMEZONES = [
  'UTC', 'Europe/Madrid', 'Europe/London', 'Europe/Paris', 'America/New_York',
  'America/Chicago', 'America/Denver', 'America/Los_Angeles', 'Asia/Tokyo',
  'Asia/Singapore', 'Australia/Sydney',
]

function WaNewInterviewModal({ onClose, onCreated }: WaNewInterviewModalProps) {
  const [phone, setPhone] = useState('')
  const [topicsText, setTopicsText] = useState('')
  const [maxTurns, setMaxTurns] = useState(10)
  const [tz, setTz] = useState('UTC')
  const [force, setForce] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)

    const topics = topicsText
      .split('\n')
      .map((t) => t.trim())
      .filter(Boolean)

    if (!phone.match(/^\+\d{7,15}$/)) {
      setError('Phone must be E.164 format: +<country_code><number>, e.g. +15550001234')
      return
    }
    if (topics.length === 0) {
      setError('Enter at least one topic')
      return
    }

    setSubmitting(true)
    try {
      const res = await fetch('/api/whatsapp/kickoff', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ phone, topics, max_turns: maxTurns, respondent_tz: tz, force }),
      })
      const data = await res.json()
      if (!res.ok) {
        setError(data.detail ?? 'Failed to start interview')
        return
      }
      setSuccess(true)
      setTimeout(() => {
        onCreated(data.interview_id)
      }, 1200)
    } catch {
      setError('Network error — is the server running?')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(0,0,0,0.4)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 100,
        padding: 16,
      }}
      onClick={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        style={{
          background: '#fff',
          borderRadius: 12,
          padding: 28,
          width: '100%',
          maxWidth: 440,
          boxShadow: '0 20px 60px rgba(0,0,0,0.2)',
        }}
      >
        <h2 style={{ fontSize: 17, fontWeight: 700, color: '#111827', marginBottom: 20 }}>
          New WhatsApp Interview
        </h2>

        {success ? (
          <div style={{ textAlign: 'center', padding: '20px 0', color: '#166534', fontSize: 15 }}>
            Invite sent ✓
          </div>
        ) : (
          <form onSubmit={handleSubmit}>
            <label style={labelStyle}>Phone number (E.164)</label>
            <input
              type="tel"
              value={phone}
              onChange={(e) => setPhone(e.target.value)}
              placeholder="+15550001234"
              style={inputStyle}
              autoFocus
            />

            <label style={{ ...labelStyle, marginTop: 14 }}>Topics (one per line)</label>
            <textarea
              value={topicsText}
              onChange={(e) => setTopicsText(e.target.value)}
              placeholder={"specialty pet food\npremium pricing\ningredient trust"}
              rows={4}
              style={{ ...inputStyle, resize: 'vertical' }}
            />

            <div style={{ display: 'flex', gap: 12, marginTop: 14 }}>
              <div style={{ flex: 1 }}>
                <label style={labelStyle}>Max turns</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={maxTurns}
                  onChange={(e) => setMaxTurns(Number(e.target.value))}
                  style={inputStyle}
                />
              </div>
              <div style={{ flex: 2 }}>
                <label style={labelStyle}>Timezone</label>
                <select
                  value={tz}
                  onChange={(e) => setTz(e.target.value)}
                  style={{ ...inputStyle, background: '#fff' }}
                >
                  {TIMEZONES.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Force restart */}
            <label
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: 10,
                marginTop: 16,
                cursor: 'pointer',
              }}
            >
              <input
                type="checkbox"
                checked={force}
                onChange={(e) => setForce(e.target.checked)}
                style={{ marginTop: 2, flexShrink: 0 }}
              />
              <span style={{ fontSize: 13, color: '#374151', lineHeight: 1.5 }}>
                <strong>Force restart</strong> — expire the existing active session for this number
                and start a fresh interview. Use when the respondent needs to begin again.
              </span>
            </label>

            {error && (
              <div style={{ marginTop: 12, padding: '8px 12px', background: '#fef2f2', color: '#991b1b', borderRadius: 6, fontSize: 13 }}>
                {error}
                {error.includes('active session') && !force && (
                  <div style={{ marginTop: 6, fontWeight: 600 }}>
                    ↑ Check "Force restart" above to replace it.
                  </div>
                )}
              </div>
            )}

            <div style={{ display: 'flex', gap: 10, marginTop: 20 }}>
              <button
                type="button"
                onClick={onClose}
                style={{
                  flex: 1,
                  padding: '9px 0',
                  fontSize: 14,
                  background: '#f3f4f6',
                  color: '#374151',
                  border: 'none',
                  borderRadius: 6,
                  cursor: 'pointer',
                }}
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={submitting}
                style={{
                  flex: 2,
                  padding: '9px 0',
                  fontSize: 14,
                  fontWeight: 600,
                  background: submitting ? '#93c5fd' : '#2563eb',
                  color: '#fff',
                  border: 'none',
                  borderRadius: 6,
                  cursor: submitting ? 'not-allowed' : 'pointer',
                }}
              >
                {submitting ? 'Sending…' : 'Send Invite'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  )
}

const labelStyle: React.CSSProperties = {
  display: 'block',
  fontSize: 13,
  fontWeight: 500,
  color: '#374151',
  marginBottom: 5,
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '9px 11px',
  fontSize: 14,
  border: '1px solid #d1d5db',
  borderRadius: 6,
  outline: 'none',
  boxSizing: 'border-box',
  color: '#111827',
}

export default WaNewInterviewModal
