/**
 * TypeScript types for InterviewState snapshot and control room UI (Phase 37).
 */

export type TopicStatus = 'unaddressed' | 'partially_covered' | 'fully_covered'

export type UrgencyLevel = 'normal' | 'caution' | 'urgent' | 'wrap-up'

export interface TopicCoverageEntry {
  topic: string
  status: TopicStatus
  confidence: number
  turnCount: number
}

export interface InterviewStateSnapshot {
  topic_coverage: Record<string, TopicStatus>
  urgency_level: UrgencyLevel | null
  time_elapsed_mins: number
  time_allocated_mins: number
  turn_count: number
  current_topic: string | null
  conversation_summary: string
  conversation_history: Record<string, unknown>[]
  completeness_score: number
  last_user_response: string
  last_interviewer_utterance: string
  previous_topic: string | null
  topic_transition_text: string | null
  topic_confidence: Record<string, number>
  topic_turn_counts: Record<string, number>
  timestamp: number
}

export interface VoiceMeta {
  acoustic_valence: number | null
  acoustic_arousal: number | null
  text_valence: number | null
  text_acoustic_divergence: number | null
  sme_review_flag: boolean
  sme_flag_reason: string | null
  hesitation_count: number
  message_word_count: number
  speaking_rate_wpm: number | null
  pause_before_ms: number | null
  response_latency_ms: number | null
  energy_rms: number | null
}

export interface ConversationMessage {
  type: 'human' | 'ai'
  content: string
  timestamp: number
  voice_meta?: VoiceMeta
}

export interface InterviewListItem {
  id: string
  status: 'running' | 'completed' | 'stopped'
  topics: string[]
  turn_count: number
  time_elapsed_mins: number
  coverage_rate: number
}

export interface ControlRoomState {
  snapshot: InterviewStateSnapshot | null
  messages: ConversationMessage[]
  interviews: InterviewListItem[]
  activeInterviewId: string | null
  connected: boolean
  error: string | null
}
