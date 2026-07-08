import { useState } from 'react'
import ResearcherNav from '@/components/ResearcherNav'
import AnalysisQueryBuilder from '@/components/AnalysisQueryBuilder'
import ClusterCard from '@/components/ClusterCard'
import TrendDashboard from '@/pages/TrendDashboard'
import type { AnalysisResult } from '@/types/analysis'

type Tab = 'static' | 'trends'

function AnalysisDashboard() {
  const [activeTab, setActiveTab] = useState<Tab>('static')
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleRun = async (params: {
    interview_ids: string[]
    topic_focus: string
    min_cluster_size: number
  }) => {
    setRunning(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch('/api/analysis/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      })
      if (res.ok) {
        const data: AnalysisResult = await res.json()
        setResult(data)
      } else {
        const detail = await res.json().catch(() => ({ detail: res.statusText }))
        setError(typeof detail.detail === 'string' ? detail.detail : JSON.stringify(detail.detail))
      }
    } catch (e) {
      setError(`Network error: ${e}`)
    } finally {
      setRunning(false)
    }
  }

  const tabBtn = (label: string, t: Tab) => (
    <button
      onClick={() => setActiveTab(t)}
      style={{
        padding: '6px 16px',
        border: 'none',
        background: activeTab === t ? '#2563eb' : '#f3f4f6',
        color: activeTab === t ? '#fff' : '#374151',
        borderRadius: 6,
        fontWeight: activeTab === t ? 700 : 500,
        fontSize: 12,
        cursor: 'pointer',
        transition: 'background 0.15s',
      }}
    >
      {label}
    </button>
  )

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', background: '#f9fafb', fontSize: 13 }}>
      <ResearcherNav />

      {/* Sub-tab switcher */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 8,
          padding: '8px 20px',
          background: '#fff',
          borderBottom: '1px solid #e5e7eb',
          flexShrink: 0,
        }}
      >
        {tabBtn('📋 Static Analysis', 'static')}
        {tabBtn('📈 Trend Tracker', 'trends')}
      </div>

      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {activeTab === 'static' ? (
          <>
            {/* Left panel — query builder */}
            <div
              style={{
                width: 300,
                flexShrink: 0,
                background: '#fff',
                borderRight: '1px solid #e5e7eb',
                display: 'flex',
                flexDirection: 'column',
                padding: 16,
                overflow: 'hidden',
              }}
            >
              <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 14 }}>
                Analysis Settings
              </div>
              <AnalysisQueryBuilder onRun={handleRun} running={running} />
            </div>

            {/* Right panel — results */}
            <div style={{ flex: 1, overflowY: 'auto', padding: 24 }}>
              {running && (
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '60%', gap: 12, color: '#6b7280' }}>
                  <div style={{ fontSize: 32 }}>⏳</div>
                  <div style={{ fontSize: 14, fontWeight: 500 }}>Running analysis…</div>
                  <div style={{ fontSize: 12 }}>Clustering responses and generating summaries</div>
                </div>
              )}

              {error && !running && (
                <div style={{ padding: '12px 16px', background: '#fef2f2', border: '1px solid #fecaca', borderRadius: 8, color: '#991b1b', fontSize: 13 }}>
                  {error}
                </div>
              )}

              {result && !running && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 20, maxWidth: 860 }}>
                  {/* Metadata bar */}
                  <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', alignItems: 'center' }}>
                    <span style={{ fontSize: 18, fontWeight: 700, color: '#111827' }}>
                      {result.topic_focus}
                    </span>
                    <span style={{ fontSize: 12, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                      {result.interview_count} interview{result.interview_count !== 1 ? 's' : ''}
                    </span>
                    <span style={{ fontSize: 12, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                      {result.turn_count} responses
                    </span>
                    <span style={{ fontSize: 12, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                      {result.clusters.length} cluster{result.clusters.length !== 1 ? 's' : ''}
                    </span>
                    {!result.ran_with_embeddings && (
                      <span style={{ fontSize: 11, color: '#854d0e', background: '#fef9c3', padding: '3px 10px', borderRadius: 10 }}>
                        ⚠ No embeddings — keyword clustering used
                      </span>
                    )}
                    {result.llm_available === false && (
                      <span style={{ fontSize: 11, color: '#6b7280', background: '#f3f4f6', padding: '3px 10px', borderRadius: 10 }}>
                        LM Studio offline — labels use top quotes
                      </span>
                    )}
                  </div>

                  {/* Executive summary */}
                  <div style={{ background: '#fff', borderRadius: 10, border: '1px solid #e5e7eb', padding: 18 }}>
                    <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 8 }}>
                      Executive Summary
                    </div>
                    <p style={{ fontSize: 13, color: '#374151', lineHeight: 1.7, margin: 0 }}>
                      {result.executive_summary}
                    </p>
                  </div>

                  {/* Clusters */}
                  {result.clusters.length > 0 ? (
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 13, color: '#374151', marginBottom: 10 }}>
                        Semantic Clusters
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                        {result.clusters.map((c, i) => (
                          <ClusterCard key={c.cluster_id} cluster={c} index={i} />
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div style={{ padding: 20, textAlign: 'center', color: '#9ca3af', fontSize: 13 }}>
                      No responses found for this topic in the selected interviews.
                    </div>
                  )}
                </div>
              )}

              {!result && !running && !error && (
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
                  <span style={{ fontSize: 40 }}>📊</span>
                  <span style={{ fontSize: 14 }}>Select interviews and a topic, then click Run Analysis</span>
                </div>
              )}
            </div>
          </>
        ) : (
          <TrendDashboard />
        )}
      </div>
    </div>
  )
}

export default AnalysisDashboard
