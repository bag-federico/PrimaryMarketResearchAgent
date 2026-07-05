import { useState } from 'react'
import type { TopicStatus } from '@/types/interview'

interface TopicCoverageMapProps {
  topicCoverage: Record<string, TopicStatus>
  topicConfidence?: Record<string, number>
  topicTurnCounts?: Record<string, number>
  conversationSummary?: string
}

const statusConfig: Record<TopicStatus, { bg: string; color: string; label: string }> = {
  unaddressed: { bg: '#f3f4f6', color: '#6b7280', label: 'Not addressed' },
  partially_covered: { bg: '#fef9c3', color: '#854d0e', label: 'Partially covered' },
  fully_covered: { bg: '#dcfce7', color: '#166534', label: 'Fully covered' },
}

function TopicCoverageMap({
  topicCoverage,
  topicConfidence = {},
  topicTurnCounts = {},
  conversationSummary = '',
}: TopicCoverageMapProps) {
  const [expandedTopic, setExpandedTopic] = useState<string | null>(null)

  if (Object.keys(topicCoverage).length === 0) {
    return (
      <div style={{ padding: 16, color: '#9ca3af', fontSize: 13, textAlign: 'center' }}>
        No topics configured yet
      </div>
    )
  }

  return (
    <div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: 10 }}>
        {Object.entries(topicCoverage).map(([topic, status]) => {
          const config = statusConfig[status]
          const confidence = topicConfidence[topic] ?? 0
          const turnCount = topicTurnCounts[topic] ?? 0
          const isExpanded = expandedTopic === topic

          return (
            <div
              key={topic}
              onClick={() => setExpandedTopic(isExpanded ? null : topic)}
              style={{
                padding: 12,
                borderRadius: 8,
                background: config.bg,
                border: `2px solid ${config.bg}`,
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                minWidth: 0,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <span
                  style={{
                    fontSize: 12,
                    fontWeight: 600,
                    color: config.color,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    flex: 1,
                    marginRight: 6,
                  }}
                >
                  {topic}
                </span>
                <span
                  style={{
                    fontSize: 10,
                    padding: '2px 6px',
                    borderRadius: 8,
                    background: config.color,
                    color: '#fff',
                    fontWeight: 600,
                    flexShrink: 0,
                  }}
                >
                  {config.label}
                </span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#6b7280' }}>
                <span>Confidence: {Math.round(confidence)}%</span>
                <span>{turnCount} turns</span>
              </div>

              {isExpanded && conversationSummary && (
                <div style={{ marginTop: 8, paddingTop: 8, borderTop: '1px solid rgba(0,0,0,0.1)', fontSize: 11, color: '#4b5563', lineHeight: 1.5 }}>
                  {conversationSummary}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

export default TopicCoverageMap
