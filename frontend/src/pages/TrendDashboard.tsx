import { useState, useEffect } from 'react'
import InsightCard from '@/components/InsightCard'
import TrendTimeline from '@/components/TrendTimeline'
import type { InterviewMeta, TrendResult, ClusterDelta } from '@/types/analysis'

type TimeBucket = 'day' | 'week' | 'month'

function interviewTitle(iv: InterviewMeta): string {
  if (iv.target_topics && iv.target_topics.length > 0) {
    return iv.target_topics.slice(0, 2).join(', ')
  }
  return iv.respondent_ref ?? iv.interview_id.slice(0, 16)
}

interface TrendQueryBuilderProps {
  interviews: InterviewMeta[]
  running: boolean
  seeding: boolean
  seedMsg: string | null
  onRun: (params: {
    topic_focus: string
    interview_ids: string[]
    time_bucket: TimeBucket
    min_support: number
    min_cluster_size: number
  }) => void
  onSeedDemo: () => void
}

function TrendQueryBuilder({ interviews, running, seeding, seedMsg, onRun, onSeedDemo }: TrendQueryBuilderProps) {
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [bucket, setBucket] = useState<TimeBucket>('week')
  const [minSupport, setMinSupport] = useState(2)
  const [label, setLabel] = useState('')

  // Select all by default when interviews load
  useEffect(() => {
    if (interviews.length > 0 && selectedIds.length === 0) {
      setSelectedIds(interviews.map(i => i.interview_id))
    }
  }, [interviews])

  const toggleAll = () => {
    if (selectedIds.length === interviews.length) {
      setSelectedIds([])
    } else {
      setSelectedIds(interviews.map(i => i.interview_id))
    }
  }

  const toggle = (id: string) => {
    setSelectedIds(prev =>
      prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]
    )
  }

  const handleRun = () => {
    if (selectedIds.length === 0) return
    onRun({
      topic_focus: label.trim() || 'All topics',
      interview_ids: selectedIds,
      time_bucket: bucket,
      min_support: minSupport,
      min_cluster_size: 2,
    })
  }

  const CHANNEL_ICON: Record<string, string> = { voice: '🎙', whatsapp: '💬' }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14, fontSize: 13 }}>
      <div>
        <label style={labelStyle}>Analysis label <span style={{ color: '#9ca3af', fontWeight: 400 }}>(optional)</span></label>
        <input
          type="text"
          value={label}
          onChange={e => setLabel(e.target.value)}
          placeholder="All topics (discovery mode)"
          style={inputStyle}
        />
        <div style={{ fontSize: 11, color: '#9ca3af', marginTop: 3 }}>
          Leave blank to cluster all fragments across selected interviews.
        </div>
      </div>

      <div>
        <label style={labelStyle}>Time bucket</label>
        <select
          value={bucket}
          onChange={e => setBucket(e.target.value as TimeBucket)}
          style={inputStyle}
        >
          <option value="day">Day</option>
          <option value="week">Week (default)</option>
          <option value="month">Month</option>
        </select>
      </div>

      <div>
        <label style={labelStyle}>Min support</label>
        <input
          type="number"
          min={1}
          max={20}
          value={minSupport}
          onChange={e => setMinSupport(Number(e.target.value))}
          style={{ ...inputStyle, width: 60 }}
        />
        <div style={{ fontSize: 11, color: '#9ca3af', marginTop: 3 }}>
          Min fragments per bucket to count as a trend.
        </div>
      </div>

      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <label style={labelStyle}>Interview groups</label>
          <button
            onClick={toggleAll}
            style={{ fontSize: 11, color: '#2563eb', background: 'none', border: 'none', cursor: 'pointer', padding: 0 }}
          >
            {selectedIds.length === interviews.length ? 'Deselect all' : `Select all (${interviews.length})`}
          </button>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2, maxHeight: 220, overflowY: 'auto', border: '1px solid #e5e7eb', borderRadius: 6 }}>
          {interviews.length === 0 ? (
            <div style={{ padding: 12, fontSize: 12, color: '#9ca3af', textAlign: 'center' }}>
              No interviews — load demo data below or run Static Analysis first.
            </div>
          ) : interviews.map(iv => (
            <label
              key={iv.interview_id}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                padding: '6px 10px',
                cursor: 'pointer',
                background: selectedIds.includes(iv.interview_id) ? '#f0f9ff' : '#fff',
                borderBottom: '1px solid #f3f4f6',
                fontSize: 12,
              }}
            >
              <input
                type="checkbox"
                checked={selectedIds.includes(iv.interview_id)}
                onChange={() => toggle(iv.interview_id)}
              />
              <span>{CHANNEL_ICON[iv.channel]}</span>
              <span style={{ flex: 1, overflow: 'hidden' }}>
                <div style={{ fontWeight: 600, color: '#111827', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {interviewTitle(iv)}
                </div>
                <div style={{ fontSize: 11, color: '#9ca3af' }}>
                  {iv.turn_count}t
                </div>
              </span>
            </label>
          ))}
        </div>
      </div>

      <button
        onClick={handleRun}
        disabled={running || selectedIds.length === 0}
        style={{
          padding: '8px 0',
          background: running || selectedIds.length === 0 ? '#e5e7eb' : '#2563eb',
          color: running || selectedIds.length === 0 ? '#9ca3af' : '#fff',
          border: 'none',
          borderRadius: 8,
          fontWeight: 700,
          fontSize: 13,
          cursor: running || selectedIds.length === 0 ? 'not-allowed' : 'pointer',
        }}
      >
        {running ? 'Running…' : '📊 Run Trend Analysis'}
      </button>

      <div style={{ borderTop: '1px solid #f3f4f6', paddingTop: 10 }}>
        <button
          onClick={onSeedDemo}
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
  fontSize: 11,
  fontWeight: 600,
  color: '#374151',
  marginBottom: 4,
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '6px 8px',
  border: '1px solid #d1d5db',
  borderRadius: 6,
  fontSize: 12,
  boxSizing: 'border-box' as const,
}

function TrendDashboard() {
  const [interviews, setInterviews] = useState<InterviewMeta[]>([])
  const [result, setResult] = useState<TrendResult | null>(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [compareRunId, setCompareRunId] = useState('')
  const [delta, setDelta] = useState<ClusterDelta | null>(null)
  const [seeding, setSeeding] = useState(false)
  const [seedMsg, setSeedMsg] = useState<string | null>(null)

  const loadInterviews = () => {
    fetch('/api/analysis/interviews')
      .then(r => r.json())
      .then(data => setInterviews(data))
      .catch(() => {})
  }

  useEffect(() => { loadInterviews() }, [])

  const handleRun = async (params: {
    topic_focus: string
    interview_ids: string[]
    time_bucket: TimeBucket
    min_support: number
    min_cluster_size: number
  }) => {
    setRunning(true)
    setError(null)
    setResult(null)
    setDelta(null)
    try {
      const res = await fetch('/api/analysis/trends/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      })
      if (res.ok) {
        setResult(await res.json())
      } else {
        const d = await res.json().catch(() => ({ detail: res.statusText }))
        setError(typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail))
      }
    } catch (e) {
      setError(`Network error: ${e}`)
    } finally {
      setRunning(false)
    }
  }

  const handleSeedDemo = async () => {
    setSeeding(true)
    setSeedMsg(null)
    try {
      const res = await fetch('/api/analysis/seed-demo', { method: 'POST' })
      const data = await res.json()
      setSeedMsg(`Demo loaded: ${data.demo_interviews} interviews, ${data.newly_embedded} fragments embedded`)
      loadInterviews()
    } catch {
      setSeedMsg('Seed failed — is the server running?')
    } finally {
      setSeeding(false)
    }
  }

  const handleCompare = async () => {
    if (!result || !compareRunId.trim()) return
    try {
      const res = await fetch('/api/analysis/trends/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id_1: compareRunId.trim(), run_id_2: result.run_id }),
      })
      if (res.ok) setDelta(await res.json())
    } catch {}
  }

  const clusterMetas = result
    ? result.insights.map(ins => ({ cluster_id: ins.cluster_id, label: ins.label }))
    : []

  return (
    <div style={{ display: 'flex', height: '100%', overflow: 'hidden' }}>
      {/* Left panel */}
      <div
        style={{
          width: 280,
          flexShrink: 0,
          background: '#fff',
          borderRight: '1px solid #e5e7eb',
          padding: 16,
          overflowY: 'auto',
        }}
      >
        <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 14 }}>
          Trend Settings
        </div>
        <TrendQueryBuilder
          interviews={interviews}
          running={running}
          seeding={seeding}
          seedMsg={seedMsg}
          onRun={handleRun}
          onSeedDemo={handleSeedDemo}
        />
      </div>

      {/* Right panel */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 24 }}>
        {running && (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '50%', gap: 12, color: '#6b7280' }}>
            <div style={{ fontSize: 32 }}>⏳</div>
            <div style={{ fontSize: 14, fontWeight: 500 }}>Clustering and scoring trends…</div>
            <div style={{ fontSize: 12 }}>This takes ~5–30 seconds depending on data volume</div>
          </div>
        )}

        {error && !running && (
          <div style={{ padding: '12px 16px', background: '#fef2f2', border: '1px solid #fecaca', borderRadius: 8, color: '#991b1b', fontSize: 13 }}>
            {error}
          </div>
        )}

        {result && !running && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 24, maxWidth: 900 }}>
            {/* Run metadata */}
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
              <span style={{ fontSize: 17, fontWeight: 700, color: '#111827' }}>
                {result.topic_focus}
              </span>
              <span style={{ fontSize: 11, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                {result.interview_count} interview{result.interview_count !== 1 ? 's' : ''}
              </span>
              <span style={{ fontSize: 11, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                {result.fragment_count} fragments
              </span>
              <span style={{ fontSize: 11, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                silhouette {result.silhouette.toFixed(3)}
              </span>
              <span style={{ fontSize: 11, color: '#9ca3af', marginLeft: 'auto' }}>
                {result.run_id}
              </span>
            </div>

            {/* Insights */}
            {result.insights.length > 0 && (
              <div>
                <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                  Insights ({result.insights.length})
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 10 }}>
                  {result.insights.map(ins => (
                    <InsightCard key={ins.cluster_id} insight={ins} />
                  ))}
                </div>
              </div>
            )}

            {/* Timeline */}
            {result.timeline.length > 1 ? (
              <div>
                <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                  Timeline ({result.time_bucket})
                </div>
                <div style={{ background: '#fff', border: '1px solid #e5e7eb', borderRadius: 10, padding: '16px 20px' }}>
                  <TrendTimeline timeline={result.timeline} clusters={clusterMetas} />
                </div>
              </div>
            ) : result.timeline.length === 1 ? (
              <div style={{ padding: '12px 16px', background: '#f9fafb', border: '1px solid #e5e7eb', borderRadius: 8, fontSize: 12, color: '#6b7280' }}>
                📅 Only one time period found — use <strong>Load demo data</strong> in the left panel to populate 3 weeks of synthetic data and see the full timeline.
              </div>
            ) : null}

            {/* LLM status — subtle footnote, not a warning banner */}
            {!result.llm_available && (
              <div style={{ fontSize: 11, color: '#9ca3af', textAlign: 'center' }}>
                LM Studio was offline during this run — cluster labels are from top representative quotes. Start LM Studio and re-run for AI-generated labels.
              </div>
            )}

            {/* Compare runs */}
            <div style={{ background: '#f9fafb', border: '1px solid #e5e7eb', borderRadius: 10, padding: 16 }}>
              <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                Compare with another run
              </div>
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <input
                  type="text"
                  placeholder="Paste run_id from earlier run…"
                  value={compareRunId}
                  onChange={e => setCompareRunId(e.target.value)}
                  style={{ flex: 1, padding: '6px 8px', border: '1px solid #d1d5db', borderRadius: 6, fontSize: 12 }}
                />
                <button
                  onClick={handleCompare}
                  disabled={!compareRunId.trim()}
                  style={{
                    padding: '7px 14px',
                    background: compareRunId.trim() ? '#2563eb' : '#e5e7eb',
                    color: compareRunId.trim() ? '#fff' : '#9ca3af',
                    border: 'none', borderRadius: 6, fontSize: 12, fontWeight: 600,
                    cursor: compareRunId.trim() ? 'pointer' : 'not-allowed',
                  }}
                >
                  Compare
                </button>
              </div>

              {delta && (
                <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {delta.matches.map(m => {
                    const statusColor = m.status === 'new' ? '#065f46' : m.status === 'stable' ? '#1d4ed8' : '#92400e'
                    const statusBg = m.status === 'new' ? '#d1fae5' : m.status === 'stable' ? '#dbeafe' : '#fef3c7'
                    return (
                      <div key={m.cluster_id_new} style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
                        <span style={{ fontSize: 11, fontWeight: 700, padding: '2px 8px', borderRadius: 8, background: statusBg, color: statusColor, textTransform: 'uppercase' }}>
                          {m.status}
                        </span>
                        <span style={{ color: '#374151' }}>
                          Cluster {m.cluster_id_new}{m.cluster_id_old !== null && ` ↔ ${m.cluster_id_old}`}
                        </span>
                        <span style={{ color: '#9ca3af' }}>sim: {m.similarity.toFixed(3)}</span>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {!result && !running && !error && (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '70%', color: '#9ca3af', gap: 12 }}>
            <span style={{ fontSize: 48 }}>📈</span>
            <span style={{ fontSize: 14, fontWeight: 500 }}>Trend Tracker</span>
            <span style={{ fontSize: 12, textAlign: 'center', maxWidth: 320, lineHeight: 1.6 }}>
              Select interview groups and click <strong>Run Trend Analysis</strong>.<br />
              Use <strong>Load demo data</strong> to populate 3 weeks of synthetic data and see how the timeline looks.
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

export default TrendDashboard
