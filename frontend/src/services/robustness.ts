import { requestApi, requestJson } from './api'
import type { Algorithm } from './placement'

export const failures = {
  single: 'Single site', multiple: 'Multiple sites', important: 'Most important',
  fixed25: '25% outage', fixed50: '50% outage', fixed75: '75% outage', fixed100: '100% outage',
  dropout: 'Random dropout', intermittent: 'Intermittent',
}
export const scenarios = { intact: 'No failures', ...failures }
export type Failure = keyof typeof failures
export type Scenario = keyof typeof scenarios
export type Group = 'overall' | 'visible' | 'hidden'
export interface Experiment {
  budget: number; start: number; windows: number; seeds: number[]; scenarios: Failure[]
  multiple: number; dropout_pct: number; burst_pct: number; burst_steps: number
}

export const metrics = {
  sensor_origins: 'Sensor origins', observed_origins: 'Visible readings',
  speed_targets: 'Genuine speed targets', speed_predictions: 'Scored speed forecasts',
  speed_coverage: 'Speed coverage', mae_mph: 'MAE · mph', rmse_mph: 'RMSE · mph',
  severity_macro_f1: 'Severity macro F1', high_targets: 'High targets', high_recall: 'High recall',
  known_outcomes: 'Known outcomes', positive_events: 'Onset windows', warning_predictions: 'Decisions on known outcomes',
  warning_coverage: 'Decision coverage', warning_precision: 'Warning precision', warning_recall: 'Warning recall',
  hits: 'Correct alerts', false_alarms: 'False alarms', false_already_high: 'False alarms on High',
  false_per_1000: 'False alarms / 1,000 known', unresolved_alerts: 'Alerts with unknown outcome',
  episodes: 'Evaluable episodes', detected: 'Detected episodes', episode_recall: 'Episode recall',
  mean_lead_minutes: 'Mean lead · min', median_lead_minutes: 'Median lead · min', duplicates: 'Repeated alerts',
  completed: 'Completed durations', censored: 'Censored', unknown_duration: 'Unknown active durations',
  duration_predictions: 'Scored durations', duration_coverage: 'Duration coverage', duration_mae_minutes: 'Duration MAE · min',
}
export type Metric = keyof typeof metrics
export type Score = Record<Metric, number | null> & {group: Group}
export interface Run {
  algorithm: Algorithm; scenario: Scenario; seed: number; selected_ids: string[]
  online_bits: string[]; failed_site_steps: number; fallback_windows: number; scores: Score[]
}
export interface Report {
  experiment: Experiment; sensor_ids: string[]; first_history: string; first_origin: string
  last_origin: string; last_speed_target: string; runs: Run[]
}
export interface Job {
  id: string; state: 'running' | 'completed' | 'failed'; completed: number; total: number; report: Report | null
}

export function startExperiment(spec: Experiment) {
  return requestJson<Job>('/robustness/jobs', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec),
  })
}

export function pollJob(id: string, signal: AbortSignal) {
  return requestJson<Job>(`/robustness/jobs/${id}`, { signal })
}

export async function exportExperiment(id: string, format: 'csv' | 'json') {
  const response = await requestApi(`/robustness/jobs/${id}/export/${format}`, {
    headers: { Accept: format === 'csv' ? 'text/csv' : 'application/json' },
  })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(await response.blob())
  link.download = 'validation-' + id + '.' + format
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
