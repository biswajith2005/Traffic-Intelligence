import type { SensorCatalog } from '../types/api'
import { requestJson } from './api'

export const algorithms = { greedy: 'Greedy cost-benefit', uniform: 'Uniform spatial', random: 'Seeded random' }
export type Algorithm = keyof typeof algorithms
export interface PlacementSpec { budget: number; algorithm: Algorithm; seed: number }
export interface Candidates {
  costs: 'simulated_first_year_units'
  installation: number
  maintenance: number
  candidates: (SensorCatalog['sensors'][number] & { training_observations: number; importance: number })[]
}
export interface PlacementPlan {
  spec: PlacementSpec
  selected_ids: string[]
  availability: boolean[]
  comparison: {
    algorithm: Algorithm; count: number; installation: number; maintenance: number
    total: number; remaining: number; coverage: number; weighted_coverage: number
  }[]
}

export async function getCandidates(signal: AbortSignal) {
  const data = await requestJson<Candidates>('/placement/candidates', { signal })
  if (data.candidates.length !== 207 || data.candidates.some((s, i) => s.index !== i) ||
      new Set(data.candidates.map(s => s.sensor_id)).size !== 207 ||
      data.costs !== 'simulated_first_year_units') throw new Error('Invalid candidate catalog')
  return data
}

export async function optimize(spec: PlacementSpec, data: Candidates, signal: AbortSignal) {
  const plan = await requestJson<PlacementPlan>('/placement/optimize', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(spec),
  })
  const ids = data.candidates.filter(s => plan.availability[s.index]).map(s => s.sensor_id)
  if (plan.spec.algorithm !== spec.algorithm || plan.spec.budget !== spec.budget || plan.spec.seed !== spec.seed ||
      plan.availability.length !== data.candidates.length || ids.length !== plan.selected_ids.length ||
      ids.some((id, i) => id !== plan.selected_ids[i]) ||
      !plan.comparison.some(m => m.algorithm === spec.algorithm && m.count === ids.length) ||
      plan.comparison.some(m => m.total > spec.budget)) throw new Error('Invalid placement result')
  return plan
}
