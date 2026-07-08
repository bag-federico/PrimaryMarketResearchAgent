import { Link, useLocation } from 'react-router-dom'

function ResearcherNav() {
  const { pathname } = useLocation()
  const onVoice = pathname.startsWith('/researcher')
  const onWhatsApp = pathname.startsWith('/whatsapp')
  const onAnalysis = pathname.startsWith('/analysis')

  const tab = (label: string, to: string, active: boolean) => (
    <Link
      to={to}
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        height: '100%',
        padding: '0 16px',
        fontSize: 13,
        fontWeight: active ? 600 : 500,
        color: active ? '#2563eb' : '#6b7280',
        textDecoration: 'none',
        borderBottom: active ? '2px solid #2563eb' : '2px solid transparent',
        transition: 'color 0.15s',
      }}
    >
      {label}
    </Link>
  )

  return (
    <div
      style={{
        height: 46,
        background: '#fff',
        borderBottom: '1px solid #e5e7eb',
        display: 'flex',
        alignItems: 'stretch',
        padding: '0 8px',
        flexShrink: 0,
      }}
    >
      <span
        style={{
          display: 'flex',
          alignItems: 'center',
          fontWeight: 700,
          fontSize: 14,
          color: '#111827',
          padding: '0 12px 0 8px',
          marginRight: 8,
          borderRight: '1px solid #e5e7eb',
        }}
      >
        Research Hub
      </span>
      {tab('🎙 Voice', '/researcher/new', onVoice)}
      {tab('💬 WhatsApp', '/whatsapp', onWhatsApp)}
      {tab('📊 Analysis', '/analysis', onAnalysis)}
    </div>
  )
}

export default ResearcherNav
