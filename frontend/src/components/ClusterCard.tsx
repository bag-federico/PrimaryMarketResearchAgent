import { useState } from 'react'
import type { ClusterResult } from '@/types/analysis'

const CLUSTER_COLORS = [
  { bg: '#eff6ff', border: '#bfdbfe', label: '#1d4ed8' },
  { bg: '#f0fdf4', border: '#bbf7d0', label: '#15803d' },
  { bg: '#fef9c3', border: '#fde047', label: '#854d0e' },
  { bg: '#fdf4ff', border: '#e879f9', label: '#86198f' },
  { bg: '#fff1f2', border: '#fda4af', label: '#be123c' },
  { bg: '#f0f9ff', border: '#7dd3fc', label: '#0369a1' },
]

interface ClusterCardProps {
  cluster: ClusterResult
  index: number
}

function ClusterCard({ cluster, index }: ClusterCardProps) {
  const [expanded, setExpanded] = useState(false)
  const color = CLUSTER_COLORS[index % CLUSTER_COLORS.length]

  return (
    <div
      style={{
        border: `1px solid ${color.border}`,
        borderRadius: 10,
        background: color.bg,
        overflow: 'hidden',
      }}
    >
      {/* Header */}
      <div
        style={{
          padding: '12px 16px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          gap: 12,
        }}
      >
        <div style={{ flex: 1 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
            <span
              style={{
                fontSize: 11,
                fontWeight: 700,
                color: '#fff',
                background: color.label,
                padding: '2px 8px',
                borderRadius: 10,
              }}
            >
              {cluster.size} {cluster.size === 1 ? 'response' : 'responses'}
            </span>
            <span style={{ fontSize: 13, fontWeight: 700, color: '#111827' }}>
              {cluster.label}
            </span>
          </div>
          {cluster.summary && (
            <p style={{ fontSize: 12, color: '#374151', lineHeight: 1.5, margin: 0 }}>
              {cluster.summary}
            </p>
          )}
        </div>
        <button
          onClick={() => setExpanded(!expanded)}
          style={{
            flexShrink: 0,
            fontSize: 11,
            color: color.label,
            background: 'transparent',
            border: `1px solid ${color.border}`,
            borderRadius: 5,
            padding: '3px 8px',
            cursor: 'pointer',
          }}
        >
          {expanded ? 'Hide quotes' : 'Show quotes'}
        </button>
      </div>

      {/* Expandable quotes */}
      {expanded && cluster.representative_quotes.length > 0 && (
        <div
          style={{
            borderTop: `1px solid ${color.border}`,
            padding: '10px 16px',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <span style={{ fontSize: 10, fontWeight: 700, color: '#6b7280', letterSpacing: '0.05em' }}>
            REPRESENTATIVE QUOTES
          </span>
          {cluster.representative_quotes.map((q, i) => (
            <blockquote
              key={i}
              style={{
                margin: 0,
                padding: '6px 10px',
                borderLeft: `3px solid ${color.label}`,
                background: 'rgba(255,255,255,0.6)',
                borderRadius: '0 6px 6px 0',
                fontSize: 12,
                color: '#374151',
                lineHeight: 1.5,
                fontStyle: 'italic',
              }}
            >
              "{q}"
            </blockquote>
          ))}
        </div>
      )}
    </div>
  )
}

export default ClusterCard
