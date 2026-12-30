export type WarningStatus = 'early_warning' | 'already_severe' | 'no_warning' | 'insufficient_data'

export interface SpeedPrediction {
  horizon_minutes: number
  timestamp: string
  mph: number | null
  severity: 'Low' | 'Medium' | 'High' | 'Unknown'
  severity_code: -1 | 0 | 1 | 2
  speed_ratio: number | null
  severity_valid: boolean
  clipped_for_severity: boolean
}

interface Estimate {
  source: string
  uncertainty: string
  prediction_valid: boolean
}

interface Onset extends Estimate {
  horizon_minutes: 30
  current_state: string
  state_source: 'observed' | 'estimated' | 'unknown'
  current_high_probability: number | null
  conditional_onset_probability: number | null
  joint_onset_probability: number | null
}

export interface SensorForecast {
  sensor_id: string
  availability: 'observed' | 'missing' | 'hidden'
  observed_mph: number | null
  speeds: SpeedPrediction[]
  calibrated: Onset & { conditional_valid: boolean }
  raw_warning: Onset & {
    variant: 'raw'
    warning_score: number | null
    threshold: number | null
    warning_status: WarningStatus
  }
  duration: Estimate & {
    observed_severity: string
    congestion_status: 'observed_low' | 'observed_active' | 'estimated_active' | 'estimated_inactive' | 'unknown'
    congestion_probability: number | null
    conditional_minutes: number | null
    conditional_recovery: string | null
    state_valid: boolean
  }
}

export interface ForecastResponse {
  placement: import('../services/placement').PlacementSpec | null
  window_index: number
  origin: string
  dataset: 'METR-LA'
  split: 'validation'
  speed_source: 'gru_attention_dropout' | 'historical_average'
  fallback: boolean
  warning_cutoff: number
  sensors: SensorForecast[]
}
