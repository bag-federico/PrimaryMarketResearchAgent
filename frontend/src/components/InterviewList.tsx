import { useEffect, useState } from 'react'
import type { InterviewListItem } from '@/types/interview'

interface InterviewListProps {
  onSelect: (id: string) => void
  activeId: string | null
}

function InterviewList({ onSelect, activeId }: InterviewListProps) {
  const [interviews, setInterviews] = useState<InterviewListItem[]>([])
  const [loading, setLoading] = useState(true)

  const fetchInterviews = async () => {
    try {
      const res = await fetch('/api/interviews')
      const data = await res.json()
      const mapped: InterviewListItem[] = data.map((item: any) => {
        const coverageEntries = Object.values(item.topic_coverage || {})
        const covered = coverageEntries.filter(s => s === 'fully_covered' || s === 'partially_covered').length
        const total = Math.max(coverageEntries.length, 1)
        return {
          id: item.id,
          status: item.status as InterviewListItem['status'],
          topics: item.topics || [],
          turn_count: item.turn_count || 0,
          time_elapsed_mins: item.time_elapsed_mins || 0,
          coverage_rate: covered / total,
        }
      })
      setInterviews(mapped)
    } catch (e) {
      console.error('Failed to fetch interviews:', e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchInterviews()
    const interval = setInterval(fetchInterviews, 10000)
    return () => clearInterval(interval)
  }, [])

  if (loading) {
    return (
      <div style={{ padding: 12, fontSize: 12, color: '#9ca3af' }}>
        Loading interviews...
      </div>
    )
  }

  if (interviews.length === 0) {
    return (
      <div style={{ padding: 12, fontSize: 12, color: '#9ca3af', fontStyle: 'italic' }}>
        No interviews found
      </div>
    )
  }

  return (
    <div>
      {interviews.map(item => {
        const isActive = item.id === activeId
        const statusColor = item.status === 'running' ? '#3b82f6' : item.status === 'stopped' ? '#f59e0b' : '#22c55e'

        return (
          <div
            key={item.id}
            onClick={() => onSelect(item.id)}
            style={{
              padding: '8px 10px',
              borderRadius: 6,
              background: isActive ? '#eff6ff' : 'transparent',
              border: isActive ? '1px solid #bfdbfe' : '1px solid transparent',
              cursor: 'pointer',
              marginBottom: 4,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: '#1f2937', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
                {item.id}
              </span>
              <span
                style={{
                  fontSize: 9,
                  padding: '1px 6px',
                  borderRadius: 6,
                  background: statusColor,
                  color: '#fff',
                  fontWeight: 600,
                  flexShrink: 0,
                  marginLeft: 6,
                }}
              >
                {item.status}
              </span>
            </div>
            <div style={{ fontSize: 10, color: '#6b7280', marginTop: 4, display: 'flex', gap: 12 }}>
              <span>{item.turn_count} turns</span>
              <span>{Math.round(item.time_elapsed_mins)} min</span>
              <span>{Math.round(item.coverage_rate * 100)}% covered</span>
            </div>
          </div>
        )
      })}
    </div>
  )
}

export default InterviewList
