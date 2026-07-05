import { useEffect, useState } from 'react'
import type { UrgencyLevel } from '@/types/interview'

interface UrgencyHUDProps {
  elapsedMins: number
  allocatedMins: number
  urgencyLevel: UrgencyLevel | null
}

const urgencyConfig: Record<UrgencyLevel, { ringColor: string; animation: string; className: string }> = {
  normal: { ringColor: '#3b82f6', animation: 'none', className: 'urgency-normal' },
  caution: { ringColor: '#f59e0b', animation: 'pulse 1.5s ease-in-out infinite', className: 'urgency-caution' },
  urgent: { ringColor: '#f97316', animation: 'pulse 1s ease-in-out infinite', className: 'urgency-urgent' },
  'wrap-up': { ringColor: '#ef4444', animation: 'pulse 0.6s ease-in-out infinite', className: 'urgency-wrap-up' },
}

function UrgencyHUD({ elapsedMins, allocatedMins, urgencyLevel }: UrgencyHUDProps) {
  const [percent, setPercent] = useState(0)

  useEffect(() => {
    const p = allocatedMins > 0 ? Math.min((elapsedMins / allocatedMins) * 100, 100) : 0
    setPercent(p)
  }, [elapsedMins, allocatedMins])

  const config = urgencyLevel ? urgencyConfig[urgencyLevel] : urgencyConfig.normal
  const circumference = 2 * Math.PI * 40
  const strokeDashoffset = circumference - (percent / 100) * circumference

  return (
    <div style={{ textAlign: 'center' }}>
      <svg width="120" height="120" viewBox="0 0 100 100" style={{ animation: config.animation }}>
        {/* Background circle */}
        <circle
          cx="50" cy="50" r="40"
          fill="none"
          stroke="#e5e7eb"
          strokeWidth="8"
        />
        {/* Progress ring */}
        <circle
          cx="50" cy="50" r="40"
          fill="none"
          stroke={config.ringColor}
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          transform="rotate(-90 50 50)"
          style={{ transition: 'stroke-dashoffset 0.5s ease, stroke 0.5s ease' }}
        />
        {/* Inner text */}
        <text
          x="50" y="46"
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize="16"
          fontWeight="700"
          fill="#1f2937"
        >
          {Math.round(elapsedMins)} / {Math.round(allocatedMins)} min
        </text>
        <text
          x="50" y="62"
          textAnchor="middle"
          fontSize="9"
          fill="#6b7280"
          fontWeight="500"
        >
          {urgencyLevel ? urgencyLevel.toUpperCase() : 'NORMAL'}
        </text>
      </svg>

      {/* Linear progress bar */}
      <div style={{ marginTop: 8, height: 4, background: '#e5e7eb', borderRadius: 2, overflow: 'hidden' }}>
        <div
          style={{
            width: `${percent}%`,
            height: '100%',
            background: config.ringColor,
            borderRadius: 2,
            transition: 'width 0.5s ease, background 0.5s ease',
          }}
        />
      </div>
    </div>
  )
}

export default UrgencyHUD
