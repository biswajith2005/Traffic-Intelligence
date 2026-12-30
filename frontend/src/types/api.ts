export interface ApiErrorBody {
  detail?: string | { loc: (string | number)[], msg: string, type: string }[]
}

export interface Health {
  status: 'ok' | 'degraded'
  sensors_ready: boolean
  artifacts_ready: boolean
}

export interface SystemInfo {
  placement_ready: boolean
  forecasting_ready: boolean
  api_version: string
  mode: 'metadata_only' | 'historical_replay'
  dataset: 'METR-LA'
  sensor_count: number
  freeze_commit: string | null
  verified_files: number
  issues: { path: string; reason: 'missing' | 'unreadable' | 'checksum_mismatch' | 'invalid_metadata' }[]
  video_features_present: boolean
  simulated_network_present: boolean
}

export interface SensorCatalog {
  dataset: 'METR-LA'
  count: number
  sensors: { index: number; sensor_id: string; latitude: number; longitude: number }[]
}

export interface ReplayMetadata {
  dataset: 'METR-LA'
  split: 'validation'
  clock: 'dataset'
  speed_unit: 'mph'
  window_count: number
  history_steps: number
  interval_minutes: number
  first_origin: string
  last_origin: string
  sensor_ids: string[]
}

export interface ReplayFrame {
  window_index: number
  origin: string
  sensor_ids: string[]
  timestamps: string[]
  speeds_mph: (number | null)[][]
  observation_mask: boolean[][]
}
