import { useState, useEffect } from 'react'
import type { InterviewMeta } from '@/types/analysis'

interface AnalysisQueryBuilderProps {
  onRun: (params: { interview_ids: string[]; topic_focus: string; min_cluster_size: number }) => void
  running: boolean
}

function relativeTime(iso: string | null): string {
  if (!iso) return '—'
  const diff = Date.now() - new Date(iso).getTime()
  const days = Math.floor(diff / 86400000)
  if (days === 0) return 'today'
  if (days === 1) return 'yesterday'
  return `${days}d ago`
}

function interviewTitle(iv: InterviewMeta): string {
  if (iv.target_topics && iv.target_topics.length > 0) {
    return iv.target_topics.slice(0, 2).join(', ')
  }
  return iv.respondent_ref ?? iv.interview_id.slice(0, 16)
}

const CHANNEL_ICON: Record<string, string> = { voice: '🎙', whatsapp: '💬' }

function AnalysisQueryBuilder({ onRun, running }: AnalysisQueryBuilderProps) {
  const [interviews, setInterviews] = useState<InterviewMeta[]>([])
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [analysisLabel, setAnalysisLabel] = useState('')
  const [minCluster, setMinCluster] = useState(2)
  const [channelFilter, setChannelFilter] = useState<'all' | 'voice' | 'whatsapp'>('all')
  const [loadError, setLoadError] = useState<string | null>(null)
  const [syncing, setSyncing] = useState(false)
  const [seeding, setSeeding] = useState(false)
  const [seedMsg, setSeedMsg] = useState<string | null>(null)

  const loadData = () => {
    fetch('/api/analysis/interviews')
      .then(r => r.json())
      .then((data: InterviewMeta[]) => {
        setInterviews(data)
        setSelectedIds(new Set(data.map(i => i.interview_id)))
        setLoadError(null)
      })
      .catch(() => setLoadError('Could not load interviews — is the server running?'))
  }

  useEffect(() => { loadData() }, [])

  const handleSync = async () => {
    setSyncing(true)
    try {
      await fetch('/api/analysis/sync', { method: 'POST' })
      loadData()
    } catch {
      setLoadError('Sync failed — is the server running?')
    } finally {
      setSyncing(false)
    }
  }

  const handleSeedDemo = async () => {
    setSeeding(true)
    setSeedMsg(null)
    try {
      const res = await fetch('/api/analysis/seed-demo', { method: 'POST' })
      const data = await res.json()
      setSeedMsg(`Demo data loaded: ${data.demo_interviews} interviews, ${data.newly_embedded} fragments embedded`)
      loadData()
    } catch {
      setSeedMsg('Seed failed — is the server running?')
    } finally {
      setSeeding(false)
    }
  }

  const visible = interviews.filter(
    i => channelFilter === 'all' || i.channel === channelFilter
  )

  const toggleAll = () => {
    if (selectedIds.size === visible.length) {
      setSelectedIds(new Set())
    } else {
      setSelectedIds(new Set(visible.map(i => i.interview_id)))
    }
  }

  const toggle = (id: string) => {
    const next = new Set(selectedIds)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    setSelectedIds(next)
  }

  const canRun = selectedIds.size > 0 && !running

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14, height: '100%' }}>
      {/* Analysis label — optional */}
      <div>
        <label style={labelStyle}>Analysis label <span style={{ color: '#9ca3af', fontWeight: 400 }}>(optional)</span></label>
        <input
          type="text"
          value={analysisLabel}
          onChange={e => setAnalysisLabel(e.target.value)}
          placeholder="e.g. brand perception study"
          style={inputStyle}
        />
        <div style={{ fontSize: 11, color: '#9ca3af', marginTop: 3 }}>
          All responses from selected interviews will be clustered automatically.
        </div>
      </div>

      {/* Min cluster size */}
      <div>
        <label style={labelStyle}>Min cluster size</label>
        <input
          type="number"
          min={1}
          max={10}
          value={minCluster}
          onChange={e => setMinCluster(Math.max(1, Number(e.target.value)))}
          style={{ ...inputStyle, width: 80 }}
        />
      </div>

      {/* Channel filter */}
      <div>
        <label style={labelStyle}>Channel</label>
        <div style={{ display: 'flex', gap: 4 }}>
          {(['all', 'voice', 'whatsapp'] as const).map(ch => (
            <button
              key={ch}
              onClick={() => setChannelFilter(ch)}
              style={{
                padding: '3px 10px',
                fontSize: 11,
                fontWeight: channelFilter === ch ? 700 : 500,
                background: channelFilter === ch ? '#eff6ff' : 'transparent',
                color: channelFilter === ch ? '#2563eb' : '#6b7280',
                border: channelFilter === ch ? '1px solid #bfdbfe' : '1px solid #e5e7eb',
                borderRadius: 8,
                cursor: 'pointer',
              }}
            >
              {ch === 'all' ? 'All' : ch === 'voice' ? '🎙 Voice' : '💬 WhatsApp'}
            </button>
          ))}
        </div>
      </div>

      {/* Interview list */}
      <div style={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <label style={labelStyle}>Interview groups ({selectedIds.size} selected)</label>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <button
              onClick={handleSync}
              disabled={syncing}
              title="Sync interviews and reports from database"
              style={{ fontSize: 11, color: syncing ? '#9ca3af' : '#6b7280', background: 'none', border: 'none', cursor: syncing ? 'not-allowed' : 'pointer', padding: 0 }}
            >
              {syncing ? '⟳ syncing…' : '⟳ sync'}
            </button>
            <button
              onClick={toggleAll}
              style={{ fontSize: 11, color: '#2563eb', background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
            >
              {selectedIds.size === visible.length ? 'Deselect all' : 'Select all'}
            </button>
          </div>
        </div>
        <div style={{ flex: 1, overflowY: 'auto', border: '1px solid #e5e7eb', borderRadius: 6 }}>
          {loadError ? (
            <div style={{ padding: 12, fontSize: 12, color: '#991b1b' }}>{loadError}</div>
          ) : visible.length === 0 ? (
            <div style={{ padding: 12, fontSize: 12, color: '#9ca3af', textAlign: 'center' }}>
              No interviews yet — use sync to import or load demo data below.
            </div>
          ) : (
            visible.map(i => (
              <label
                key={i.interview_id}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '7px 10px',
                  borderBottom: '1px solid #f3f4f6',
                  cursor: 'pointer',
                  background: selectedIds.has(i.interview_id) ? '#f0f9ff' : '#fff',
                  fontSize: 12,
                }}
              >
                <input
                  type="checkbox"
                  checked={selectedIds.has(i.interview_id)}
                  onChange={() => toggle(i.interview_id)}
                  style={{ flexShrink: 0 }}
                />
                <span style={{ fontSize: 13 }}>{CHANNEL_ICON[i.channel]}</span>
                <span style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontWeight: 600, color: '#111827', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {interviewTitle(i)}
                  </div>
                  <div style={{ color: '#9ca3af', fontSize: 11 }}>
                    {i.turn_count}t · {relativeTime(i.created_at)}
                  </div>
                </span>
              </label>
            ))
          )}
        </div>
      </div>

      {/* Run button */}
      <button
        onClick={() => onRun({
          interview_ids: Array.from(selectedIds),
          topic_focus: analysisLabel.trim() || 'All topics',
          min_cluster_size: minCluster,
        })}
        disabled={!canRun}
        style={{
          padding: '10px 0',
          fontSize: 14,
          fontWeight: 700,
          background: canRun ? '#2563eb' : '#e5e7eb',
          color: canRun ? '#fff' : '#9ca3af',
          border: 'none',
          borderRadius: 7,
          cursor: canRun ? 'pointer' : 'not-allowed',
        }}
      >
        {running ? 'Running analysis…' : 'Run Analysis'}
      </button>

      {/* Demo data seeder */}
      <div style={{ borderTop: '1px solid #f3f4f6', paddingTop: 10 }}>
        <button
          onClick={handleSeedDemo}
          disabled={seeding}
          title="Load synthetic interviews across 3 weeks for timeline demo"
          style={{
            width: '100%',
            padding: '6px 0',
            fontSize: 11,
            color: seeding ? '#9ca3af' : '#6b7280',
            background: 'transparent',
            border: '1px dashed #d1d5db',
            borderRadius: 6,
            cursor: seeding ? 'not-allowed' : 'pointer',
          }}
        >
          {seeding ? '⏳ Loading demo data…' : '🧪 Load demo data (3 weeks)'}
        </button>
        {seedMsg && (
          <div style={{ marginTop: 6, fontSize: 11, color: '#065f46', background: '#d1fae5', padding: '4px 8px', borderRadius: 4 }}>
            {seedMsg}
          </div>
        )}
      </div>
    </div>
  )
}

const labelStyle: React.CSSProperties = {
  display: 'block',
  fontSize: 12,
  fontWeight: 600,
  color: '#374151',
  marginBottom: 5,
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '7px 10px',
  fontSize: 13,
  border: '1px solid #d1d5db',
  borderRadius: 6,
  color: '#111827',
  boxSizing: 'border-box',
  background: '#fff',
}

export default AnalysisQueryBuilder
