/**
 * OpenAI-style speech orb.
 *
 * States driven purely by agent_status from the WebSocket:
 *  "idle"      – static neutral grey (before interview starts)
 *  "speaking"  – interviewer talking: indigo/violet gradient, rings radiating out
 *  "thinking"  – system processing (STT → LLM → TTS): warm grey, slow rotation
 *  "listening" – respondent being captured: light grey, gentle breathing pulse
 */


export type OrbState = 'idle' | 'speaking' | 'thinking' | 'listening'

interface SpeechOrbProps {
  state: OrbState
  size?: number
}

const KEYFRAMES = `
@keyframes orb-speak {
  0%   { transform: scale(1);    box-shadow: 0 0 0 0 rgba(99,102,241,0.5), 0 0 0 0 rgba(139,92,246,0.3); }
  50%  { transform: scale(1.08); box-shadow: 0 0 0 24px rgba(99,102,241,0.0), 0 0 0 48px rgba(139,92,246,0.0); }
  100% { transform: scale(1);    box-shadow: 0 0 0 0 rgba(99,102,241,0.5), 0 0 0 0 rgba(139,92,246,0.3); }
}
@keyframes orb-listen {
  0%   { transform: scale(0.94); opacity: 0.7; }
  50%  { transform: scale(1.02); opacity: 1.0; }
  100% { transform: scale(0.94); opacity: 0.7; }
}
@keyframes orb-think {
  0%   { transform: scale(0.97) rotate(0deg);   opacity: 0.8; }
  33%  { transform: scale(1.00) rotate(120deg);  opacity: 1.0; }
  66%  { transform: scale(0.99) rotate(240deg);  opacity: 0.9; }
  100% { transform: scale(0.97) rotate(360deg);  opacity: 0.8; }
}
@keyframes ring-out {
  0%   { transform: scale(1);   opacity: 0.55; }
  100% { transform: scale(2.4); opacity: 0.00; }
}
@keyframes dot-bounce {
  0%, 80%, 100% { transform: translateY(0);   opacity: 0.4; }
  40%            { transform: translateY(-5px); opacity: 1.0; }
}
`

function ThinkingDots() {
  return (
    <div style={{ display: 'flex', gap: 5, alignItems: 'center', marginTop: 4 }}>
      {[0, 1, 2].map((i) => (
        <div
          key={i}
          style={{
            width: 6,
            height: 6,
            borderRadius: '50%',
            background: '#9ca3af',
            animation: `dot-bounce 1.4s ease-in-out ${i * 0.16}s infinite`,
          }}
        />
      ))}
    </div>
  )
}

function SpeechOrb({ state, size = 140 }: SpeechOrbProps) {
  const orbStyle: React.CSSProperties = {
    width: size,
    height: size,
    borderRadius: '50%',
    position: 'relative',
    transition: 'background 0.5s ease, box-shadow 0.5s ease',
    flexShrink: 0,
  }

  if (state === 'speaking') {
    Object.assign(orbStyle, {
      background: 'radial-gradient(circle at 38% 38%, #818cf8, #6366f1 45%, #7c3aed 80%, #4c1d95)',
      boxShadow: '0 0 40px rgba(99,102,241,0.55), 0 0 80px rgba(139,92,246,0.25)',
      animation: 'orb-speak 0.9s ease-in-out infinite',
    })
  } else if (state === 'thinking') {
    Object.assign(orbStyle, {
      background: 'radial-gradient(circle at 38% 38%, #d1d5db, #9ca3af 55%, #6b7280)',
      boxShadow: '0 0 20px rgba(0,0,0,0.1)',
      animation: 'orb-think 3s linear infinite',
    })
  } else if (state === 'listening') {
    Object.assign(orbStyle, {
      background: 'radial-gradient(circle at 38% 38%, #f3f4f6, #e5e7eb 50%, #d1d5db)',
      boxShadow: '0 0 12px rgba(0,0,0,0.06)',
      animation: 'orb-listen 2.2s ease-in-out infinite',
    })
  } else {
    // idle
    Object.assign(orbStyle, {
      background: 'radial-gradient(circle at 38% 38%, #f9fafb, #f3f4f6 50%, #e5e7eb)',
      boxShadow: '0 0 6px rgba(0,0,0,0.04)',
    })
  }

  const labelColor =
    state === 'speaking' ? '#6366f1' :
    state === 'thinking' ? '#6b7280' :
    '#9ca3af'

  const labelText =
    state === 'speaking'  ? 'Interviewer speaking' :
    state === 'listening' ? 'Listening…' :
    null

  return (
    <>
      <style>{KEYFRAMES}</style>

      <div
        style={{
          position: 'relative',
          width: size,
          height: size,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        {/* Rings during speech */}
        {state === 'speaking' && (
          <>
            {[0, 0.6, 1.2].map((delay, i) => (
              <div key={i} style={{
                position: 'absolute',
                width: size,
                height: size,
                borderRadius: '50%',
                border: `2px solid rgba(${i === 0 ? '99,102,241,0.5' : i === 1 ? '139,92,246,0.35' : '167,139,250,0.25'})`,
                animation: `ring-out 1.8s ease-out ${delay}s infinite`,
              }} />
            ))}
          </>
        )}

        {/* Orb sphere */}
        <div style={orbStyle} />

        {/* Specular highlight */}
        <div style={{
          position: 'absolute',
          top: size * 0.14,
          left: size * 0.21,
          width: size * 0.3,
          height: size * 0.17,
          borderRadius: '50%',
          background: 'rgba(255,255,255,0.32)',
          filter: 'blur(2px)',
          pointerEvents: 'none',
        }} />
      </div>

      {/* Label / dots */}
      <div style={{ marginTop: 12, minHeight: 24, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        {state === 'thinking' ? (
          <ThinkingDots />
        ) : labelText ? (
          <p style={{
            margin: 0,
            fontSize: 12,
            fontWeight: 500,
            color: labelColor,
            letterSpacing: '0.05em',
            textTransform: 'uppercase',
          }}>
            {labelText}
          </p>
        ) : null}
      </div>
    </>
  )
}

export default SpeechOrb
