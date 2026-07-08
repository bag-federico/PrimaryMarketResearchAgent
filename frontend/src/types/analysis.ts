export interface InterviewMeta {
  interview_id: string
  channel: 'voice' | 'whatsapp'
  status: string
  target_topics: string[]
  turn_count: number
  created_at: string
  completed_at: string | null
  respondent_ref: string | null
}

export interface ClusterResult {
  cluster_id: number
  label: string
  size: number
  representative_quotes: string[]
  summary: string
}

export interface AnalysisResult {
  analysis_id: string
  topic_focus: string
  interview_count: number
  turn_count: number
  executive_summary: string
  clusters: ClusterResult[]
  ran_with_embeddings: boolean
  llm_available?: boolean
}

// Phase 42 types

export interface TimelineBucket {
  bucket: string
  cluster_weights: Record<string, number>
}

export interface InsightScore {
  cluster_id: number
  label: string
  trend: 'emerging' | 'growing' | 'stable' | 'fading' | 'recurring'
  support_score: number
  first_seen: string
  last_seen: string
  representative_quotes: string[]
  summary: string
}

export interface TrendResult {
  run_id: string
  topic_focus: string
  time_bucket: string
  interview_count: number
  fragment_count: number
  silhouette: number
  llm_available: boolean
  timeline: TimelineBucket[]
  insights: InsightScore[]
}

export interface ClusterMatch {
  cluster_id_new: number
  cluster_id_old: number | null
  similarity: number
  status: 'new' | 'stable' | 'drifting'
}

export interface ClusterDelta {
  run_id_1: string
  run_id_2: string
  matches: ClusterMatch[]
}
