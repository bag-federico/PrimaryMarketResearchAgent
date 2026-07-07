export interface WaSessionSummary {
  interview_id: string
  phone_masked: string
  status: string
  turn_count: number
  max_turns: number
  last_activity: string | null
  modality_last: string | null
  topic_coverage: Record<string, string>
}

export interface WaSessionDetail extends WaSessionSummary {
  transcript: Array<{ type: string; content: string; timestamp: number }>
  report_available: boolean
}
