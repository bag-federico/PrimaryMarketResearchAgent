import { useState, useEffect } from 'react'

interface CompletenessScoreProps {
  score: number
}

function getScoreColor(score: number): string {
  if (score < 30) return '#ef4444'
  if (score < 60) return '#f59e0b'
  return '#22c55e'
}

function getScoreLabel(score: number): string {
  if (score < 30) return 'Low signal'
  if (score < 60) return 'Moderate signal'
  if (score < 80) return 'Good signal'
  return 'Strong signal'
}

function CompletenessScore({ score }: CompletenessScoreProps) {
  const [displayScore, setDisplayScore] = useState(0)

  useEffect(() => {
    // Animate to target score
    const duration = 500
    const start = performance.now()
    const startScore = displayScore
    const timer = setInterval(() => {
      const elapsed = performance.now() - start
      const progress = Math.min(elapsed / duration, 1)
      setDisplayScore(Math.round(startScore + (score - startScore) * progress))
      if (progress >= 1) clearInterval(timer)
    }, 16)
    return () => clearInterval(timer)
  }, [score])

  const color = getScoreColor(displayScore)
  const label = getScoreLabel(displayScore)
  const circumference = 2 * Math.PI * 36
  const offset = circumference - (displayScore / 100) * circumference

  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{ fontSize: 13, fontWeight: 600, color: '#374151', marginBottom: 8 }}>
        Signal Strength
      </div>
      <svg width="80" height="80" viewBox="0 0 80 80">
        <circle
          cx="40" cy="40" r="36"
          fill="none"
          stroke="#e5e7eb"
          strokeWidth="6"
        />
        <circle
          cx="40" cy="40" r="36"
          fill="none"
          stroke={color}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 40 40)"
          style={{ transition: 'stroke-dashoffset 0.5s ease' }}
        />
        <text
          x="40" y="38"
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize="18"
          fontWeight="700"
          fill={color}
        >
          {displayScore}
        </text>
        <text
          x="40" y="52"
          textAnchor="middle"
          fontSize="8"
          fill="#6b7280"
        >
          / 100
        </text>
      </svg>
      <div style={{ fontSize: 11, color: '#6b7280', marginTop: 4 }}>
        {label}
      </div>
      <div
        style={{
          fontSize: 10,
          color: '#9ca3af',
          marginTop: 6,
          fontStyle: 'italic',
        }}
        title="Based on response completeness and topic confidence"
      >
        Based on response completeness &amp; topic confidence
      </div>
    </div>
  )
}

export default CompletenessScore
