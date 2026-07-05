import { Routes, Route, useParams, Navigate } from 'react-router-dom'
import RespondentLanding from './pages/RespondentLanding'
import RespondentView from './pages/RespondentView'
import ControlRoom from './pages/ControlRoom'

function ControlRoomRoute() {
  const { interviewId } = useParams() as { interviewId?: string }
  // "new" is a placeholder — redirect to a generated ID so the room is fresh
  if (!interviewId || interviewId === 'new') {
    const id = `interview_${Date.now()}`
    return <Navigate to={`/researcher/${id}`} replace />
  }
  return <ControlRoom interviewId={interviewId} />
}

function App() {
  return (
    <Routes>
      <Route path="/" element={<RespondentLanding />} />
      <Route path="/interview/:id" element={<RespondentView />} />
      <Route path="/researcher" element={<ControlRoomRoute />} />
      <Route path="/researcher/:interviewId" element={<ControlRoomRoute />} />
    </Routes>
  )
}

export default App
