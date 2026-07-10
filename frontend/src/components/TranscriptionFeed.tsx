import { useEffect, useRef } from 'react'
import type { ConversationMessage } from '@/types/interview'
import VoiceSignalBadge from '@/components/VoiceSignalBadge'

interface TranscriptionFeedProps {
  messages: ConversationMessage[]
}

function TranscriptionFeed({ messages }: TranscriptionFeedProps) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length])

  if (messages.length === 0) {
    return (
      <div style={{ padding: 24, textAlign: 'center', color: '#9ca3af', fontSize: 13 }}>
        Waiting for conversation...
      </div>
    )
  }

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        maxHeight: '400px',
        overflowY: 'auto',
        padding: '0 4px',
      }}
    >
      {messages.map((msg, i) => (
        <div
          key={i}
          style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: msg.type === 'human' ? 'flex-end' : 'flex-start',
          }}
        >
          <div
            style={{
              maxWidth: '80%',
              padding: '8px 12px',
              borderRadius: 12,
              background: msg.type === 'human' ? '#f3f4f6' : '#eff6ff',
              border: msg.type === 'ai' ? '1px solid #bfdbfe' : 'none',
              fontSize: 13,
              lineHeight: 1.5,
              color: msg.type === 'human' ? '#1f2937' : '#1e40af',
            }}
          >
            <div style={{ fontSize: 10, fontWeight: 600, marginBottom: 2, textTransform: 'uppercase', opacity: 0.7 }}>
              {msg.type === 'human' ? 'Respondent' : 'Interviewer'}
            </div>
            <div>{msg.content}</div>
            <div style={{ fontSize: 9, opacity: 0.5, marginTop: 4 }}>
              {new Date(msg.timestamp * 1000).toLocaleTimeString()}
            </div>

            {/* Phase 45: emotion + paralinguistic metadata below respondent bubbles */}
            {msg.type === 'human' && msg.voice_meta && (
              <VoiceSignalBadge meta={msg.voice_meta} />
            )}
          </div>
        </div>
      ))}
      <div ref={bottomRef} />
    </div>
  )
}

export default TranscriptionFeed
