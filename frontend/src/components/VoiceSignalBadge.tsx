/**
 * VoiceSignalBadge — compact per-turn signal row (Phase 45)
 *
 * Single inline row shown below each respondent bubble.
 * Always shows sentiment when available; shows notable signal chips.
 *
 * Layout:
 *   😊 +0.84  ·  35w  ·  💬 1 hes  ·  ⚠ SME review
 */

import type { VoiceMeta } from '@/types/interview'

interface Props {
  meta: VoiceMeta
}

// ─── helpers ────────────────────────────────────────────────────────────────

function sentimentEmoji(v: number): string {
  if (v > 0.5)  return '😊'
  if (v > 0.15) return '🙂'
  if (v > -0.15) return '😐'
  if (v > -0.5) return '🙁'
  return '😟'
}

function sentimentColor(v: number): string {
  if (v > 0.15)  return '#16a34a'
  if (v > -0.15) return '#6b7280'
  return '#dc2626'
}

function fmt(v: number): string {
  return (v >= 0 ? '+' : '') + v.toFixed(2)
}

// ─── main component ──────────────────────────────────────────────────────────

function VoiceSignalBadge({ meta }: Props) {
  const parts: React.ReactElement[] = []
  const sep = <span key={`s${parts.length}`} style={{ color: '#d1d5db', margin: '0 3px' }}>·</span>

  // 1. Sentiment (text valence from VADER) — always shown when available
  const tv = meta.text_valence
  if (tv !== null) {
    const color = sentimentColor(tv)
    parts.push(
      <span key="tv" title={`Text sentiment (VADER): ${fmt(tv)}`}
        style={{ color, fontWeight: 600, letterSpacing: '-0.02em' }}>
        {sentimentEmoji(tv)} {fmt(tv)}
      </span>
    )
  }

  // 2. Acoustic valence (if available and differs from text)
  const av = meta.acoustic_valence
  if (av !== null && tv !== null) {
    const div = meta.text_acoustic_divergence ?? 0
    const avColor = sentimentColor(av)
    parts.push(sep)
    parts.push(
      <span key="av" title={`Voice tone: ${fmt(av)}  divergence: ${div.toFixed(2)}`}
        style={{ color: avColor, opacity: 0.85 }}>
        🎙 {fmt(av)}
      </span>
    )
  }

  // 3. Word count — always shown (useful for gauging response depth)
  const wc = meta.message_word_count
  if (wc > 0) {
    const thin = wc <= 5
    parts.push(sep)
    parts.push(
      <span key="wc"
        title={thin ? 'Very short response' : `${wc} words`}
        style={{ color: thin ? '#b45309' : '#6b7280' }}>
        {thin ? `📏 ${wc}w` : `${wc}w`}
      </span>
    )
  }

  // 4. Hesitations — show even 1
  if (meta.hesitation_count > 0) {
    parts.push(sep)
    parts.push(
      <span key="hes"
        title={`${meta.hesitation_count} hesitation marker${meta.hesitation_count > 1 ? 's' : ''} detected`}
        style={{ color: meta.hesitation_count >= 3 ? '#b45309' : '#6b7280' }}>
        💬 {meta.hesitation_count} hes
      </span>
    )
  }

  // 5. Response latency (WhatsApp async gap)
  const lat = meta.response_latency_ms
  if (lat !== null && lat > 3_600_000) {
    const h = (lat / 3_600_000).toFixed(1)
    parts.push(sep)
    parts.push(
      <span key="lat" title="Time since last interviewer message" style={{ color: '#6b7280' }}>
        ⏳ {h}h gap
      </span>
    )
  }

  // 6. Voice signals (audio channels only)
  if (meta.pause_before_ms !== null && meta.pause_before_ms > 1500) {
    parts.push(sep)
    parts.push(
      <span key="pause" title="Pause before responding" style={{ color: '#6b7280' }}>
        ⏱ {(meta.pause_before_ms / 1000).toFixed(1)}s pause
      </span>
    )
  }

  if (meta.speaking_rate_wpm !== null) {
    if (meta.speaking_rate_wpm < 90) {
      parts.push(sep)
      parts.push(<span key="slow" style={{ color: '#6b7280' }}>🐢 {Math.round(meta.speaking_rate_wpm)} wpm</span>)
    } else if (meta.speaking_rate_wpm > 180) {
      parts.push(sep)
      parts.push(<span key="fast" style={{ color: '#6b7280' }}>⚡ {Math.round(meta.speaking_rate_wpm)} wpm</span>)
    }
  }

  if (meta.acoustic_arousal !== null && meta.acoustic_arousal > 0.4) {
    parts.push(sep)
    parts.push(<span key="arousal" style={{ color: '#b45309' }}>🔥 stressed</span>)
  }

  // 7. SME divergence flag — most prominent, goes last
  if (meta.sme_review_flag) {
    parts.push(sep)
    const reason = meta.sme_flag_reason?.split('—')[0]?.trim() ?? 'signal divergence'
    parts.push(
      <span key="sme"
        title={meta.sme_flag_reason ?? undefined}
        style={{
          color: '#92400e', background: '#fef3c7',
          padding: '0 5px', borderRadius: 8, fontWeight: 600,
        }}>
        ⚠ {reason}
      </span>
    )
  }

  // Filter out leading separators
  const visible = parts.filter((_, i) => !(i === 0 && parts[0]?.key?.toString().startsWith('s')))
  if (visible.length === 0) return null

  return (
    <div style={{
      display: 'flex',
      alignItems: 'center',
      flexWrap: 'wrap',
      gap: 0,
      marginTop: 5,
      fontSize: 10,
      lineHeight: '16px',
      opacity: 0.85,
    }}>
      {parts}
    </div>
  )
}

export default VoiceSignalBadge
