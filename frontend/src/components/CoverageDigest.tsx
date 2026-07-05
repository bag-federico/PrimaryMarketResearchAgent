import { useState, useEffect } from 'react'

interface CoverageDigestProps {
  conversationSummary: string
  topicCoverage: Record<string, string>
}

const AUTO_COLLAPSE_MS = 10_000

function CoverageDigest({ conversationSummary, topicCoverage }: CoverageDigestProps) {
  const [visible, setVisible] = useState(false)

  // Auto-show digest when summary changes
  useEffect(() => {
    if (conversationSummary) {
      setVisible(true)
      const timer = setTimeout(() => setVisible(false), AUTO_COLLAPSE_MS)
      return () => clearTimeout(timer)
    }
  }, [conversationSummary])

  if (!conversationSummary && Object.keys(topicCoverage).length === 0) {
    return null
  }

  return (
    <div
      data-testid="coverage-digest"
      style={{
        position: 'fixed',
        right: 0,
        top: 0,
        width: 280,
        height: '100vh',
        background: 'rgba(255,255,255,0.97)',
        borderLeft: '1px solid #e5e7eb',
        padding: 16,
        overflowY: 'auto',
        transform: visible ? 'translateX(0)' : 'translateX(100%)',
        transition: 'transform 0.3s ease',
        zIndex: 50,
        fontSize: 13,
        lineHeight: 1.5,
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: '#374151' }}>
          Progress
        </h3>
        <button
          onClick={() => setVisible(false)}
          style={{ background: 'none', border: 'none', cursor: 'pointer', fontSize: 18, color: '#9ca3af' }}
          aria-label="Close progress panel"
        >
          &times;
        </button>
      </div>

      {/* Topic coverage tiles */}
      {Object.entries(topicCoverage).map(([topic, status]) => (
        <div
          key={topic}
          style={{
            display: 'inline-block',
            padding: '4px 10px',
            margin: '2px 4px 2px 0',
            borderRadius: 12,
            fontSize: 11,
            fontWeight: 500,
            background:
              status === 'fully_covered' ? '#dcfce7' :
              status === 'partially_covered' ? '#fef9c3' :
              '#f3f4f6',
            color:
              status === 'fully_covered' ? '#166534' :
              status === 'partially_covered' ? '#854d0e' :
              '#6b7280',
            transition: 'all 0.3s ease',
          }}
        >
          {topic}
        </div>
      ))}

      {/* Summary text */}
      {conversationSummary && (
        <div style={{ marginTop: 12, color: '#4b5563' }}>
          {conversationSummary}
        </div>
      )}

      <p style={{ marginTop: 12, fontSize: 10, color: '#9ca3af', fontStyle: 'italic' }}>
        Only summarized topics shown — no verbatim transcripts
      </p>
    </div>
  )
}

export default CoverageDigest
