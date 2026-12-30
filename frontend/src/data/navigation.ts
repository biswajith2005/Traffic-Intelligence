import {
  LayoutDashboard, Video, TrendingUp, Bell, MapPin, ShieldCheck, ChartColumn, Info,
} from 'lucide-react'

export const pages = [
  { path: '/', title: 'Overview', icon: LayoutDashboard },
  { path: '/monitoring', title: 'Traffic Monitoring', icon: Video },
  { path: '/forecasting', title: 'Traffic Forecasting', icon: TrendingUp },
  { path: '/warnings', title: 'Early Warning Centre', icon: Bell },
  { path: '/placement', title: 'Camera Placement', icon: MapPin },
  { path: '/robustness', title: 'Robustness Lab', icon: ShieldCheck },
  { path: '/analytics', title: 'Research Analytics', icon: ChartColumn },
  { path: '/system', title: 'System Information', icon: Info },
]

export const brand = 'Traffic Intelligence'
export const groups = [
  { name: 'Operations', links: pages.slice(0, 4) },
  { name: 'Optimization', links: pages.slice(4, 6) },
  { name: 'Research', links: pages.slice(6) },
]
