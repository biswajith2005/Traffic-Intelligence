import type { SpeedPrediction, WarningStatus } from '../../types/forecast'

export type Layer = 'availability' | 'congestion' | 'placement'
export type Congestion = 'Low' | 'Medium' | 'Severe' | 'Unknown'
export type Placement = 'Candidate' | 'Selected' | 'Unselected'
export interface Site {
  id: string
  lat: number
  lon: number
  enabled: boolean
  failed?: boolean
  observation?: { timestamp: string; mph: number | null }
  prediction?: { step: SpeedPrediction; fallback: boolean; warning: WarningStatus }
  congestion?: Congestion
  placement?: Placement
  importance?: number
}
export function hasInput(site: Site) {
  return site.enabled && site.observation?.mph !== null
}

export function measurement(site: Site) {
  if (site.placement === 'Unselected') return 'Unselected'
  if (site.failed) return 'Simulated failure'
  const mph = site.observation?.mph
  return mph == null ? 'Unavailable' : mph.toFixed(2) + ' mph'
}
export type Coordinates = [longitude: number, latitude: number]
export type ViewStatus = 'loading' | 'ready' | 'tiles-unavailable' | 'unsupported'
export type Filters = { enabled: boolean; hidden: boolean; savedOnly: boolean }
