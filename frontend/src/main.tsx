import { StrictMode, lazy, Suspense } from 'react'
import { MotionConfig } from 'framer-motion'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, Route, Routes } from 'react-router'
import { AppShell } from './components/layout/AppShell'
import { ErrorState, LoadingState } from './components/ui/States'
import { pages } from './data/navigation'
import Overview from './pages/Overview'
import { HistoricalReplay } from './pages/HistoricalReplay'
import { CameraPlacement } from './pages/CameraPlacement'
import { RobustnessLab } from './pages/RobustnessLab'
import { SystemInformation } from './pages/SystemInformation'
import './styles/theme.css'

const Analytics = lazy(() => import('./pages/ResearchAnalytics'))
const Gallery = import.meta.env.DEV ? lazy(() => import('./pages/DesignSystem')) : null
const Monitoring = lazy(() => import('./pages/TrafficMonitoring'))

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            {pages.map(page => <Route key={page.path} path={page.path}
              element={page.path === '/' ? <Overview /> :
                page.path === '/placement' ? <CameraPlacement /> :
                page.path === '/monitoring' ? <Suspense fallback={<LoadingState />}><Monitoring /></Suspense> :
                page.path === '/robustness' ? <RobustnessLab /> :
                page.path === '/forecasting' || page.path === '/warnings' ?
                  <HistoricalReplay key={page.path} view={page.path === '/warnings' ? 'warnings' : 'forecasting'} /> :
                page.path === '/system' ? <SystemInformation /> : <Suspense fallback={<LoadingState />}><Analytics /></Suspense>} />)}
            {import.meta.env.DEV && Gallery && <Route path="/design-system"
              element={<Suspense fallback={<LoadingState />}><Gallery /></Suspense>} />}
            <Route path="*" element={<>
              <ErrorState message="This page does not exist." />
              <Link className="text-accent underline" to="/">Return to Overview</Link>
            </>} />
          </Route>
        </Routes>
      </BrowserRouter>
    </MotionConfig>
  </StrictMode>,
)
