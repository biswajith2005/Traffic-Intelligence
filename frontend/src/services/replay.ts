import type { ReplayFrame, ReplayMetadata } from '../types/api'
import { requestJson } from './api'
import { getSensors } from './metadata'
import type { Deployment } from '../hooks/workspace'

// A fixed reference avoids browser timezone and daylight-saving shifts in dataset-clock math.
const clock = (timestamp: string) => Date.parse(timestamp + 'Z')

export async function loadReplay(signal: AbortSignal) {
  const [metadata, catalog] = await Promise.all([
    requestJson<ReplayMetadata>('/replay/metadata', { signal }),
    getSensors(signal),
  ])
  const sensors = catalog.sensors
  if (metadata.split !== 'validation' || metadata.dataset !== 'METR-LA' ||
      catalog.dataset !== metadata.dataset || metadata.speed_unit !== 'mph' ||
      metadata.clock !== 'dataset' || metadata.history_steps !== 12 ||
      metadata.interval_minutes !== 5 || metadata.window_count !== 3411 ||
      clock(metadata.last_origin) - clock(metadata.first_origin) !==
        (metadata.window_count - 1) * metadata.interval_minutes * 60000 ||
      sensors.length !== 207 || metadata.sensor_ids.length !== sensors.length ||
      new Set(metadata.sensor_ids).size !== sensors.length ||
      sensors.some((s, i) => s.index !== i || s.sensor_id !== metadata.sensor_ids[i])) {
    throw new Error('Incompatible validation catalog')
  }
  return { metadata, sensors }
}

export async function loadFrame(metadata: ReplayMetadata, index: number, signal: AbortSignal, plan?: Deployment, mask?: boolean[][]) {
  const frame = await requestJson<ReplayFrame>('/replay/frame', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ window_index: index, placement: plan?.spec }),
  })
  const { sensor_ids, history_steps, interval_minutes } = metadata
  const interval = interval_minutes * 60000
  const origin = clock(metadata.first_origin) + interval * index
  if (frame.window_index !== index || frame.sensor_ids.length !== sensor_ids.length ||
      frame.sensor_ids.some((id, i) => id !== sensor_ids[i]) ||
      frame.origin !== frame.timestamps.at(-1) || frame.timestamps.length !== history_steps ||
      frame.speeds_mph.length !== history_steps || frame.observation_mask.length !== history_steps ||
      frame.timestamps.some((time, t) => {
        const mask = frame.observation_mask[t]
        const row = frame.speeds_mph[t]
        return clock(time) !== origin - (history_steps - 1 - t) * interval ||
          row.length !== sensor_ids.length || mask.length !== sensor_ids.length ||
          row.some((v, i) => typeof mask[i] !== 'boolean' || (plan && !plan.availability[i] && mask[i]) ||
            (mask[i] ? v === null || !Number.isFinite(v) || v <= 0 : v !== null))
      })) throw new Error('Invalid validation frame')
  mask?.forEach((row, t) => row.forEach((online, i) => {
    if (!online) {
      frame.observation_mask[t][i] = false
      frame.speeds_mph[t][i] = null
    }
  }))
  return frame
}
