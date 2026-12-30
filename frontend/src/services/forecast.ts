import type { ReplayFrame } from '../types/api'
import type { ForecastResponse } from '../types/forecast'
import { requestApi, requestJson } from './api'
import type { Deployment } from '../hooks/workspace'
import type { PlacementSpec } from './placement'

function options(index: number, signal: AbortSignal, placement?: PlacementSpec, availability?: boolean[][], accept = 'application/json') {
  return { method: 'POST', signal, headers: { 'Content-Type': 'application/json', Accept: accept },
    body: JSON.stringify({ window_index: index, placement: availability ? undefined : placement, availability }) }
}

export async function loadForecast(frame: ReplayFrame, signal: AbortSignal, plan?: Deployment, mask?: boolean[][]) {
  const enabled = mask?.at(-1) ?? plan?.availability
  const data = await requestJson<ForecastResponse>('/forecast', options(frame.window_index, signal, plan?.spec, mask))
  if (data.dataset !== 'METR-LA' || data.split !== 'validation' ||
      data.window_index !== frame.window_index || data.origin !== frame.origin ||
      data.sensors.length !== frame.sensor_ids.length ||
      data.sensors.some((s, i) => s.sensor_id !== frame.sensor_ids[i] ||
        (enabled && (s.availability === 'hidden') !== !enabled[i]) ||
        s.observed_mph !== frame.speeds_mph.at(-1)![i] ||
        s.raw_warning.variant !== 'raw' || s.speeds.length !== 6 ||
        s.speeds.some((step, h) => step.horizon_minutes !== 5 * (h + 1) ||
          Date.parse(step.timestamp + 'Z') !== Date.parse(frame.origin + 'Z') + step.horizon_minutes * 60000))) {
    throw new Error('Forecast and replay differ')
  }
  return data
}

export async function downloadForecast(index: number, format: 'json' | 'csv', placement?: PlacementSpec, mask?: boolean[][]) {
  const mime = format === 'csv' ? 'text/csv' : 'application/json'
  const response = await requestApi(`/forecast/export/${format}`, options(index, AbortSignal.timeout(15000), placement, mask, mime))
  if (!response.headers.get('Content-Type')?.startsWith(mime)) throw new Error('Invalid download')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(await response.blob())
  link.download = 'metr-la-validation-' + index + '.' + format
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
