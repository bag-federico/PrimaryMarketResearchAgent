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

export interface ConversationMessage {
  type: 'human' | 'ai'
  content: string
  timestamp: number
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
