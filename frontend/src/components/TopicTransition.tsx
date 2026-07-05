import { useEffect, useState } from 'react'

interface TopicTransitionProps {
  topicTransitionText: string | null
  previousTopic: string | null
  currentTopic: string | null
}

const FADE_IN_MS = 300
const DISPLAY_MS = 3000
const FADE_OUT_MS = 500

function TopicTransition({
  topicTransitionText,
  previousTopic,
  currentTopic,
}: TopicTransitionProps) {
  const [visible, setVisible] = useState(false)
  const [phase, setPhase] = useState<'hidden' | 'fading-in' | 'visible' | 'fading-out'>('hidden')

  useEffect(() => {
    if (
      topicTransitionText &&
      currentTopic &&
      previousTopic &&
      currentTopic !== previousTopic
    ) {
      // Debounce: only show once per topic switch
      setVisible(true)
      setPhase('fading-in')

      const fadeInTimer = setTimeout(() => setPhase('visible'), FADE_IN_MS)
      const fadeOutStart = FADE_IN_MS + DISPLAY_MS
      const fadeOutTimer = setTimeout(() => setPhase('fading-out'), fadeOutStart)
      const hideTimer = setTimeout(() => {
        setVisible(false)
        setPhase('hidden')
      }, fadeOutStart + FADE_OUT_MS)

      return () => {
        clearTimeout(fadeInTimer)
        clearTimeout(fadeOutTimer)
        clearTimeout(hideTimer)
      }
    }
  }, [topicTransitionText, currentTopic, previousTopic])

  if (!visible || !topicTransitionText) {
    return null
  }

  const opacity = phase === 'fading-in' ? 0.6 : phase === 'fading-out' ? 0.6 : 1

  return (
    <div
      data-testid="topic-transition"
      style={{
        position: 'fixed',
        inset: 0,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: 'rgba(0,0,0,0.7)',
        zIndex: 100,
        opacity,
        transition: `opacity ${phase === 'fading-in' ? FADE_IN_MS : FADE_OUT_MS}ms ease`,
      }}
    >
      <p
        style={{
          color: '#fff',
          fontSize: 28,
          fontWeight: 500,
          textAlign: 'center',
          maxWidth: 600,
          lineHeight: 1.4,
          padding: '0 24px',
        }}
      >
        {topicTransitionText}
      </p>
    </div>
  )
}

export default TopicTransition
