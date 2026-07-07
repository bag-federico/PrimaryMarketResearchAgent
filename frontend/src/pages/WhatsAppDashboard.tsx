import { useState, useEffect, useCallback } from 'react'
import WaSessionList from '@/components/WaSessionList'
import WaSessionDetail from '@/components/WaSessionDetail'
import WaNewInterviewModal from '@/components/WaNewInterviewModal'
import ResearcherNav from '@/components/ResearcherNav'
import type { WaSessionSummary } from '@/types/whatsapp'

const FILTER_OPTIONS = ['All', 'Active', 'Invited', 'Completed', 'Expired']

const FILTER_STATUS_MAP: Record<string, string | null> = {
  All: null,
  Active: 'active,awaiting_respondent',
  Invited: 'invited',
  Completed: 'completed',
  Expired: 'expired,opted_out',
}

function WhatsAppDashboard() {
  const [sessions, setSessions] = useState<WaSessionSummary[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [filter, setFilter] = useState('All')
  const [showModal, setShowModal] = useState(false)
  const [loading, setLoading] = useState(true)
  const [fetchError, setFetchError] = useState<string | null>(null)

  const fetchSessions = useCallback(async () => {
    const status = FILTER_STATUS_MAP[filter]
    const url = status
      ? `/api/whatsapp/sessions?status=${encodeURIComponent(status)}`
      : '/api/whatsapp/sessions'
    try {
      const res = await fetch(url)
      if (res.ok) {
        const data: WaSessionSummary[] = await res.json()
        setSessions(data)
        setFetchError(null)
      } else {
        const text = await res.text()
        setFetchError(`Backend error ${res.status} — try restarting the server.\n${text}`)
      }
    } catch (e) {
      setFetchError(`Cannot reach backend. Is the server running on port 8000?\n${e}`)
    } finally {
      setLoading(false)
    }
  }, [filter])

  useEffect(() => {
    setLoading(true)
    setFetchError(null)
    fetchSessions()
    const timer = setInterval(fetchSessions, 30000)
    return () => clearInterval(timer)
  }, [fetchSessions])

  const handleCreated = (newId: string) => {
    setShowModal(false)
    fetchSessions().then(() => setSelectedId(newId))
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', background: '#f9fafb', fontSize: 13 }}>
      {/* Shared researcher nav */}
      <ResearcherNav />

      {/* Page body */}
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {/* Left panel — session list */}
        <div
          style={{
            width: 260,
            flexShrink: 0,
            background: '#fff',
            borderRight: '1px solid #e5e7eb',
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
          }}
        >
          {/* Panel header */}
          <div style={{ padding: '10px 14px', borderBottom: '1px solid #e5e7eb' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 13, color: '#374151' }}>
                WhatsApp Sessions
              </span>
              <button
                onClick={() => setShowModal(true)}
                style={{
                  padding: '4px 10px',
                  fontSize: 12,
                  fontWeight: 600,
                  background: '#2563eb',
                  color: '#fff',
                  border: 'none',
                  borderRadius: 5,
                  cursor: 'pointer',
                }}
              >
                + New
              </button>
            </div>
            <div style={{ display: 'flex', gap: 3, flexWrap: 'wrap' }}>
              {FILTER_OPTIONS.map((f) => (
                <button
                  key={f}
                  onClick={() => setFilter(f)}
                  style={{
                    padding: '2px 8px',
                    fontSize: 11,
                    fontWeight: filter === f ? 700 : 500,
                    background: filter === f ? '#eff6ff' : 'transparent',
                    color: filter === f ? '#2563eb' : '#6b7280',
                    border: filter === f ? '1px solid #bfdbfe' : '1px solid transparent',
                    borderRadius: 10,
                    cursor: 'pointer',
                  }}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          {/* Session list */}
          <div style={{ flex: 1, overflowY: 'auto', padding: '6px 8px' }}>
            {loading ? (
              <div style={{ padding: 16, textAlign: 'center', color: '#9ca3af', fontSize: 13 }}>
                Loading…
              </div>
            ) : fetchError ? (
              <div
                style={{
                  margin: 8,
                  padding: '10px 12px',
                  background: '#fef2f2',
                  border: '1px solid #fecaca',
                  borderRadius: 6,
                  fontSize: 12,
                  color: '#991b1b',
                  lineHeight: 1.5,
                  whiteSpace: 'pre-wrap',
                  wordBreak: 'break-word',
                }}
              >
                {fetchError}
              </div>
            ) : (
              <WaSessionList
                sessions={sessions}
                selectedId={selectedId}
                onSelect={setSelectedId}
              />
            )}
          </div>
        </div>

        {/* Right panel — session detail */}
        <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
          {selectedId ? (
            <WaSessionDetail key={selectedId} interviewId={selectedId} />
          ) : (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                height: '100%',
                color: '#9ca3af',
                gap: 12,
              }}
            >
              <span style={{ fontSize: 32 }}>💬</span>
              <span style={{ fontSize: 14 }}>Select a session to view details</span>
              <span style={{ fontSize: 12 }}>
                or{' '}
                <button
                  onClick={() => setShowModal(true)}
                  style={{ fontSize: 12, color: '#2563eb', background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
                >
                  start a new interview
                </button>
              </span>
            </div>
          )}
        </div>
      </div>

      {showModal && (
        <WaNewInterviewModal
          onClose={() => setShowModal(false)}
          onCreated={handleCreated}
        />
      )}
    </div>
  )
}

export default WhatsAppDashboard
