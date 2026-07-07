import { useState } from 'react'
import { useNavigate } from 'react-router-dom'

type Step = 'id' | 'devices' | 'ready'

function RespondentLanding() {
  const navigate = useNavigate()
  const [sessionId, setSessionId] = useState('')
  const [step, setStep] = useState<Step>('id')
  const [idError, setIdError] = useState<string | null>(null)
  const [permError, setPermError] = useState<string | null>(null)

  const [mics, setMics] = useState<MediaDeviceInfo[]>([])
  const [speakers, setSpeakers] = useState<MediaDeviceInfo[]>([])
  const [selectedMic, setSelectedMic] = useState('')
  const [selectedSpeaker, setSelectedSpeaker] = useState('')

  // Step 1 → Step 2: validate session ID and request mic permission
  const handleIdSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!sessionId.trim()) {
      setIdError('Please enter your session ID')
      return
    }
    setIdError(null)
    setPermError(null)

    try {
      // getUserMedia is a user-gesture — this unlocks browser audio autoplay
      // for the rest of the session, so RoomAudioRenderer can play without
      // requiring a second "Click to allow audio" action inside the room.
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      stream.getTracks().forEach((t) => t.stop())

      const devices = await navigator.mediaDevices.enumerateDevices()
      const micList = devices.filter((d) => d.kind === 'audioinput' && d.deviceId)
      const spkList = devices.filter((d) => d.kind === 'audiooutput' && d.deviceId)

      setMics(micList)
      setSpeakers(spkList)
      setSelectedMic(micList[0]?.deviceId ?? '')
      setSelectedSpeaker(spkList[0]?.deviceId ?? '')
      setStep('devices')
    } catch {
      setPermError(
        'Microphone access was denied. Please allow microphone access in your browser and try again.',
      )
    }
  }

  // Step 2 → Join: persist device choice and navigate
  const handleJoin = () => {
    // Persist selections so RespondentView can configure LiveKit immediately
    sessionStorage.setItem('preferredMic', selectedMic)
    sessionStorage.setItem('preferredSpeaker', selectedSpeaker)
    navigate(`/interview/${sessionId.trim()}`)
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: '#f9fafb',
        padding: 24,
      }}
    >
      <div
        style={{
          maxWidth: 440,
          width: '100%',
          background: '#fff',
          borderRadius: 12,
          padding: 32,
          boxShadow: '0 1px 3px rgba(0,0,0,0.1)',
        }}
      >
        <h1 style={{ fontSize: 22, fontWeight: 600, color: '#111827', marginBottom: 4 }}>
          Primary Market Research
        </h1>

        {step === 'id' && (
          <>
            <p style={{ fontSize: 14, color: '#6b7280', marginBottom: 24 }}>
              Enter the session ID provided by your researcher to join the interview.
            </p>

            <form onSubmit={handleIdSubmit}>
              <label
                htmlFor="session-id"
                style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 6 }}
              >
                Session ID
              </label>
              <input
                id="session-id"
                type="text"
                value={sessionId}
                onChange={(e) => setSessionId(e.target.value)}
                placeholder="e.g., abc123"
                style={{
                  width: '100%',
                  padding: '10px 12px',
                  fontSize: 14,
                  border: '1px solid #d1d5db',
                  borderRadius: 6,
                  outline: 'none',
                  boxSizing: 'border-box',
                }}
                autoFocus
              />

              {idError && (
                <p style={{ fontSize: 13, color: '#dc2626', marginTop: 6 }}>{idError}</p>
              )}
              {permError && (
                <p style={{ fontSize: 13, color: '#dc2626', marginTop: 6 }}>{permError}</p>
              )}

              <button
                type="submit"
                style={{
                  width: '100%',
                  marginTop: 16,
                  padding: '10px 16px',
                  fontSize: 14,
                  fontWeight: 600,
                  color: '#fff',
                  background: '#2563eb',
                  border: 'none',
                  borderRadius: 6,
                  cursor: 'pointer',
                }}
              >
                Set up audio →
              </button>
            </form>
          </>
        )}

        {step === 'devices' && (
          <>
            <p style={{ fontSize: 14, color: '#6b7280', marginBottom: 24 }}>
              Select your microphone and speakers before joining.
            </p>

            <div style={{ marginBottom: 16 }}>
              <label
                style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 6 }}
              >
                🎤 Microphone
              </label>
              <select
                value={selectedMic}
                onChange={(e) => setSelectedMic(e.target.value)}
                style={{
                  width: '100%',
                  padding: '9px 11px',
                  fontSize: 14,
                  border: '1px solid #d1d5db',
                  borderRadius: 6,
                  background: '#fff',
                  color: '#111827',
                  boxSizing: 'border-box',
                }}
              >
                {mics.length === 0 && <option value="">No microphone found</option>}
                {mics.map((d, i) => (
                  <option key={d.deviceId} value={d.deviceId}>
                    {d.label || `Microphone ${i + 1}`}
                  </option>
                ))}
              </select>
            </div>

            <div style={{ marginBottom: 24 }}>
              <label
                style={{ display: 'block', fontSize: 13, fontWeight: 500, color: '#374151', marginBottom: 6 }}
              >
                🔊 Speakers
              </label>
              <select
                value={selectedSpeaker}
                onChange={(e) => setSelectedSpeaker(e.target.value)}
                style={{
                  width: '100%',
                  padding: '9px 11px',
                  fontSize: 14,
                  border: '1px solid #d1d5db',
                  borderRadius: 6,
                  background: '#fff',
                  color: '#111827',
                  boxSizing: 'border-box',
                }}
              >
                {speakers.length === 0 && <option value="">Default speakers</option>}
                {speakers.map((d, i) => (
                  <option key={d.deviceId} value={d.deviceId}>
                    {d.label || `Speaker ${i + 1}`}
                  </option>
                ))}
              </select>
            </div>

            <button
              onClick={handleJoin}
              style={{
                width: '100%',
                padding: '11px 16px',
                fontSize: 15,
                fontWeight: 600,
                color: '#fff',
                background: '#10b981',
                border: 'none',
                borderRadius: 6,
                cursor: 'pointer',
              }}
            >
              Join Interview
            </button>

            <button
              onClick={() => setStep('id')}
              style={{
                width: '100%',
                marginTop: 10,
                padding: '8px 16px',
                fontSize: 13,
                color: '#6b7280',
                background: 'transparent',
                border: 'none',
                cursor: 'pointer',
              }}
            >
              ← Back
            </button>
          </>
        )}

        <div style={{ marginTop: 24, paddingTop: 16, borderTop: '1px solid #f3f4f6', textAlign: 'center', display: 'flex', justifyContent: 'center', gap: 20 }}>
          <a
            href="/researcher/new"
            style={{ fontSize: 12, color: '#9ca3af', textDecoration: 'none' }}
            onMouseOver={(e) => ((e.target as HTMLAnchorElement).style.color = '#6b7280')}
            onMouseOut={(e) => ((e.target as HTMLAnchorElement).style.color = '#9ca3af')}
          >
            Voice Control Room →
          </a>
          <a
            href="/whatsapp"
            style={{ fontSize: 12, color: '#9ca3af', textDecoration: 'none' }}
            onMouseOver={(e) => ((e.target as HTMLAnchorElement).style.color = '#6b7280')}
            onMouseOut={(e) => ((e.target as HTMLAnchorElement).style.color = '#9ca3af')}
          >
            WhatsApp Dashboard →
          </a>
        </div>

        <p style={{ fontSize: 11, color: '#d1d5db', marginTop: 8, textAlign: 'center' }}>
          All processing is local. Your responses stay private.
        </p>
      </div>
    </div>
  )
}

export default RespondentLanding
