import type { Health, SensorCatalog, SystemInfo } from '../types/api'
import { requestJson } from './api'

function requestSignal(parent: AbortSignal) {
  return AbortSignal.any([parent, AbortSignal.timeout(10000)])
}

export async function getSystem(parent: AbortSignal) {
  const signal = requestSignal(parent)
  const [health, info] = await Promise.all([
    requestJson<Health>('/health', { signal }),
    requestJson<SystemInfo>('/system', { signal }),
  ])
  if (!['metadata_only', 'historical_replay'].includes(info.mode) || info.dataset !== 'METR-LA' || !Array.isArray(info.issues) ||
      !['ok', 'degraded'].includes(health.status)) {
    throw new Error('Incompatible metadata service')
  }
  return { health, info }
}

export function getSensors(parent: AbortSignal) {
  return requestJson<SensorCatalog>('/sensors', { signal: requestSignal(parent) })
}
