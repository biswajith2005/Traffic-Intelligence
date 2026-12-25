import {
  LayoutDashboard, Video, TrendingUp, Bell, MapPin, ShieldCheck, ChartColumn, Info,
} from 'lucide-react'

export const pages = [
  { path: '/', title: 'Overview', icon: LayoutDashboard, description: 'Network conditions, forecasts and alerts will appear here.' },
  { path: '/monitoring', title: 'Traffic Monitoring', icon: Video, description: 'Camera feeds and vehicle counts will appear here.' },
  { path: '/forecasting', title: 'Traffic Forecasting', icon: TrendingUp, description: 'Speed, severity and duration forecasts will appear here.' },
  { path: '/warnings', title: 'Early Warning Centre', icon: Bell, description: 'Onset risk and congestion warnings will appear here.' },
  { path: '/placement', title: 'Camera Placement', icon: MapPin, description: 'Camera candidates, costs and budget constraints will appear here.' },
  { path: '/robustness', title: 'Robustness Lab', icon: ShieldCheck, description: 'Sensor availability scenarios and coverage comparisons will appear here.' },
  { path: '/analytics', title: 'Research Analytics', icon: ChartColumn, description: 'Experimental results and model comparisons will appear here.' },
  { path: '/system', title: 'System Information', icon: Info, description: 'Service details and model versions will appear here.' },
]

export const brand = 'Traffic Intelligence'
export const groups = [
  { name: 'Operations', links: pages.slice(0, 4) },
  { name: 'Optimization', links: pages.slice(4, 6) },
  { name: 'Research', links: pages.slice(6) },
]
