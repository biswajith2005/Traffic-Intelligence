export interface ApiErrorBody {
  detail?: string | { loc: (string | number)[], msg: string, type: string }[]
}

export interface Health {
  status: 'ok' | 'degraded'
  sensors_ready: boolean
  artifacts_ready: boolean
}

export interface SystemInfo {
  api_version: string
  mode: 'metadata_only'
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
