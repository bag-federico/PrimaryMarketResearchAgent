import type { InsightScore } from '@/types/analysis'

const TREND_BADGE: Record<InsightScore['trend'], { icon: string; color: string; bg: string }> = {
  emerging:  { icon: '🌱', color: '#065f46', bg: '#d1fae5' },
  growing:   { icon: '📈', color: '#1d4ed8', bg: '#dbeafe' },
  stable:    { icon: '📊', color: '#374151', bg: '#f3f4f6' },
  fading:    { icon: '📉', color: '#9a3412', bg: '#ffedd5' },
  recurring: { icon: '🔁', color: '#6d28d9', bg: '#ede9fe' },
}

interface Props {
  insight: InsightScore
}

function SupportBar({ score }: { score: number }) {
  const pct = Math.round(score * 100)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <div
        style={{
          flex: 1,
          height: 6,
          background: '#e5e7eb',
          borderRadius: 3,
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            width: `${pct}%`,
            height: '100%',
            background: pct >= 60 ? '#2563eb' : pct >= 30 ? '#f59e0b' : '#9ca3af',
            borderRadius: 3,
            transition: 'width 0.4s',
          }}
        />
      </div>
      <span style={{ fontSize: 11, color: '#6b7280', minWidth: 28, textAlign: 'right' }}>
        {pct}%
      </span>
    </div>
  )
}

function InsightCard({ insight }: Props) {
  const badge = TREND_BADGE[insight.trend] ?? TREND_BADGE.stable

  return (
    <div
      style={{
        background: '#fff',
        border: '1px solid #e5e7eb',
        borderRadius: 10,
        padding: '14px 16px',
        display: 'flex',
        flexDirection: 'column',
        gap: 10,
      }}
    >
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
        <span
          style={{
            fontSize: 11,
            fontWeight: 700,
            padding: '2px 8px',
            borderRadius: 10,
            background: badge.bg,
            color: badge.color,
            flexShrink: 0,
            textTransform: 'uppercase',
            letterSpacing: '0.05em',
          }}
        >
          {badge.icon} {insight.trend}
        </span>
        <span style={{ fontWeight: 700, fontSize: 13, color: '#111827', lineHeight: 1.4 }}>
          {insight.label}
        </span>
      </div>

      {/* Support bar */}
      <div>
        <div style={{ fontSize: 11, color: '#6b7280', marginBottom: 4 }}>
          Support score
        </div>
        <SupportBar score={insight.support_score} />
      </div>

      {/* Temporal span */}
      <div style={{ fontSize: 11, color: '#9ca3af' }}>
        {insight.first_seen === insight.last_seen
          ? `Seen: ${insight.first_seen}`
          : `${insight.first_seen} → ${insight.last_seen}`}
      </div>

      {/* Summary */}
      {insight.summary && (
        <p style={{ fontSize: 12, color: '#374151', lineHeight: 1.6, margin: 0 }}>
          {insight.summary}
        </p>
      )}

      {/* Representative quotes */}
      {insight.representative_quotes.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
          {insight.representative_quotes.slice(0, 2).map((q, i) => (
            <div
              key={i}
              style={{
                fontSize: 12,
                color: '#6b7280',
                fontStyle: 'italic',
                borderLeft: '2px solid #e5e7eb',
                paddingLeft: 8,
              }}
            >
              "{q.length > 120 ? q.slice(0, 120) + '…' : q}"
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export default InsightCard
