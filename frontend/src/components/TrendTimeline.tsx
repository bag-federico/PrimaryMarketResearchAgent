import type { TimelineBucket } from '@/types/analysis'

interface ClusterMeta {
  cluster_id: number
  label: string
}

interface Props {
  timeline: TimelineBucket[]
  clusters: ClusterMeta[]
}

const CLUSTER_COLORS = [
  '#2563eb', '#16a34a', '#d97706', '#9333ea', '#db2777',
  '#0891b2', '#b45309', '#4f46e5', '#059669', '#e11d48',
]

function TrendTimeline({ timeline, clusters }: Props) {
  if (!timeline.length || !clusters.length) {
    return (
      <div style={{ color: '#9ca3af', fontSize: 13, padding: '16px 0', textAlign: 'center' }}>
        Not enough temporal data to render timeline.
      </div>
    )
  }

  // Find max count across all cells for normalizing bar width
  let maxCount = 1
  for (const b of timeline) {
    for (const v of Object.values(b.cluster_weights)) {
      if (v > maxCount) maxCount = v
    }
  }

  const colWidth = Math.max(60, Math.floor(480 / timeline.length))

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ borderCollapse: 'collapse', minWidth: 420, fontSize: 12 }}>
        <thead>
          <tr>
            <th
              style={{
                textAlign: 'left',
                padding: '4px 12px 4px 0',
                color: '#6b7280',
                fontWeight: 600,
                width: 160,
                whiteSpace: 'nowrap',
              }}
            >
              Cluster
            </th>
            {timeline.map((b) => (
              <th
                key={b.bucket}
                style={{
                  textAlign: 'center',
                  padding: '4px 6px',
                  color: '#6b7280',
                  fontWeight: 600,
                  width: colWidth,
                  fontSize: 11,
                  whiteSpace: 'nowrap',
                }}
              >
                {b.bucket}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {clusters.map((c, idx) => {
            const color = CLUSTER_COLORS[idx % CLUSTER_COLORS.length]
            return (
              <tr key={c.cluster_id}>
                <td
                  style={{
                    padding: '5px 12px 5px 0',
                    color: '#374151',
                    fontWeight: 500,
                    maxWidth: 160,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                    borderBottom: '1px solid #f3f4f6',
                  }}
                  title={c.label}
                >
                  <span
                    style={{
                      display: 'inline-block',
                      width: 10,
                      height: 10,
                      borderRadius: '50%',
                      background: color,
                      marginRight: 6,
                      verticalAlign: 'middle',
                      flexShrink: 0,
                    }}
                  />
                  {c.label}
                </td>
                {timeline.map((b) => {
                  const count = b.cluster_weights[String(c.cluster_id)] ?? 0
                  const pct = count > 0 ? Math.max(8, (count / maxCount) * 100) : 0
                  return (
                    <td
                      key={b.bucket}
                      style={{
                        padding: '5px 6px',
                        textAlign: 'center',
                        borderBottom: '1px solid #f3f4f6',
                      }}
                    >
                      {count > 0 ? (
                        <div
                          title={`${count} fragment${count !== 1 ? 's' : ''}`}
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            background: color,
                            opacity: 0.85,
                            borderRadius: 4,
                            height: 20,
                            width: `${pct}%`,
                            minWidth: 28,
                            color: '#fff',
                            fontSize: 10,
                            fontWeight: 700,
                          }}
                        >
                          {count}
                        </div>
                      ) : (
                        <div
                          style={{
                            display: 'inline-block',
                            width: 28,
                            height: 20,
                            background: '#f3f4f6',
                            borderRadius: 4,
                          }}
                        />
                      )}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export default TrendTimeline
