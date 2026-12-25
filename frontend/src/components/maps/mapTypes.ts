export type Layer = 'availability' | 'congestion' | 'placement'
export type Congestion = 'Low' | 'Medium' | 'Severe' | 'Unknown'
export type Placement = 'Candidate' | 'Selected' | 'Unselected'
export interface Site {
  id: string
  lat: number
  lon: number
  enabled: boolean
  congestion?: Congestion
  placement?: Placement
}
export type Coordinates = [longitude: number, latitude: number]
export type ViewStatus = 'loading' | 'ready' | 'tiles-unavailable' | 'unsupported'
export type Filters = { enabled: boolean; hidden: boolean; savedOnly: boolean }
