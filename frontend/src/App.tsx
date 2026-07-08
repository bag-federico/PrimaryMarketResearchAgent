import { Routes, Route, useParams, Navigate } from 'react-router-dom'
import RespondentLanding from './pages/RespondentLanding'
import RespondentView from './pages/RespondentView'
import ControlRoom from './pages/ControlRoom'
import WhatsAppDashboard from './pages/WhatsAppDashboard'
import AnalysisDashboard from './pages/AnalysisDashboard'

const LAST_VOICE_KEY = 'lastVoiceInterviewId'

function ControlRoomRoute() {
  const { interviewId } = useParams() as { interviewId?: string }

  if (!interviewId || interviewId === 'new') {
    // Return to last-used interview if available; otherwise create a fresh one
    const lastId = sessionStorage.getItem(LAST_VOICE_KEY)
    const id = lastId || `interview_${Date.now()}`
    return <Navigate to={`/researcher/${id}`} replace />
  }

  // Remember this ID so the Voice tab can return here
  sessionStorage.setItem(LAST_VOICE_KEY, interviewId)
  return <ControlRoom interviewId={interviewId} />
}

function App() {
  return (
    <Routes>
      <Route path="/" element={<RespondentLanding />} />
      <Route path="/interview/:id" element={<RespondentView />} />
      <Route path="/researcher" element={<ControlRoomRoute />} />
      <Route path="/researcher/:interviewId" element={<ControlRoomRoute />} />
      <Route path="/whatsapp" element={<WhatsAppDashboard />} />
      <Route path="/analysis" element={<AnalysisDashboard />} />
    </Routes>
  )
}

export default App
