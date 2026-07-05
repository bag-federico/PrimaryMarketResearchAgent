import { useEffect, useRef, useState } from 'react'

type MicState = 'idle' | 'listening' | 'speaking'

interface MicPulseProps {
  state: MicState
}

const STATE_COLORS: Record<MicState, string> = {
  idle: '#9ca3af',
  listening: '#22c55e',
  speaking: '#3b82f6',
}

function MicPulse({ state }: MicPulseProps) {
  const [pulsePhase, setPulsePhase] = useState(0)
  const svgRef = useRef<SVGSVGElement>(null)
  const ringCount = 3

  // Animate pulse rings during listening state
  useEffect(() => {
    if (state !== 'listening') {
      setPulsePhase(0)
      return
    }
    const interval = setInterval(() => {
      setPulsePhase((p) => (p + 1) % 60)
    }, 33) // ~30fps for smooth animation
    return () => clearInterval(interval)
  }, [state])

  const color = STATE_COLORS[state]
  const isPulsing = state === 'listening'

  // Compute ring animations based on pulse phase
  const rings = Array.from({ length: ringCount }, (_, i) => {
    const phaseOffset = i * 20
    const progress = Math.max(0, Math.min(1, (pulsePhase - phaseOffset) / 20))
    const radius = 24 + progress * 32
    const opacity = 1 - progress

    return (
      <circle
        key={i}
        cx="40"
        cy="40"
        r={radius}
        fill="none"
        stroke={color}
        strokeWidth={2 - progress * 1.5}
        opacity={opacity}
      />
    )
  })

  // SVG icon path for a microphone
  const micPath = (
    <path
      d="M35 20c-3.3 0-6 2.7-6 6v12c0 3.3 2.7 6 6 6s6-2.7 6-6V26c0-3.3-2.7-6-6-6zm-2 18v-12h4v12h-4zm10-6c0 4.4-3.6 8-8 8s-8-3.6-8-8v-4h-4v4c0 5.8 4.2 10.6 9.7 11.4V44h6.6v-2.6c5.5-.8 9.7-5.6 9.7-11.4v-4h-4v4z"
      fill={color}
    />
  )

  return (
    <svg
      ref={svgRef}
      width="80"
      height="80"
      viewBox="0 0 80 80"
      style={{
        filter: isPulsing ? `drop-shadow(0 0 8px ${color}66)` : 'none',
        transition: 'filter 0.3s ease',
      }}
    >
      {isPulsing && rings}
      {micPath}
    </svg>
  )
}

export default MicPulse
