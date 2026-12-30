import { useState, type RefObject } from 'react'
import { useOutletContext } from 'react-router'
import { locations } from '../data/validation.json'
import { algorithms, type PlacementPlan } from '../services/placement'
import { scenarios, type Experiment, type Report, type Run, type Scenario } from '../services/robustness'

export type Deployment = Pick<PlacementPlan, 'spec' | 'availability' | 'selected_ids'>
type Schedule = { start: number; scenario: Scenario; bits: string[] }
interface Workspace {
  index: number
  sensor: number
  lead: number
  plan?: Deployment
  failure?: Schedule
  lab?: { id: string; experiment: Experiment }
}
const storage = 'traffic.workspace.v1'
const initial = { index: 0, sensor: 0, lead: 0 }
const inRange = (n: number, max: number) => Number.isInteger(n) && n >= 0 && n <= max

function validate({ index, sensor, lead, plan, failure, lab }: Workspace) {
  if (!inRange(index, 3410) || !inRange(sensor, locations.length - 1) || !inRange(lead, 5))
    throw new Error('Invalid replay position')
  if (plan) {
    const { spec, availability, selected_ids } = plan
    const ids = locations.filter((_, i) => availability[i]).map(s => s.id)
    if (!Object.hasOwn(algorithms, spec.algorithm) || !inRange(spec.seed, 4294967295) ||
        !inRange(spec.budget, 20700) || availability.length !== locations.length ||
        availability.some(v => typeof v !== 'boolean') || ids.length !== selected_ids.length ||
        ids.some((id, i) => id !== selected_ids[i])) throw new Error('Invalid deployment')
  }
  if (failure) {
    const { bits, start, scenario } = failure
    const end = start + bits.length - 12
    if (!plan || !Array.isArray(bits) || bits.length > 83 ||
        !Object.hasOwn(scenarios, scenario) || !inRange(start, 3410) ||
        index < start || index > end || end > 3410 ||
        bits.some(row => typeof row !== 'string' || !/^[01]{207}$/.test(row) ||
          plan.availability.some((deployed, i) => !deployed && row[i] === '1')))
      throw new Error('Invalid availability schedule')
  }
  if (lab) {
    const { experiment: spec } = lab
    if (!/^[a-f0-9]{32}$/.test(lab.id) || !Array.isArray(spec.seeds) || !Array.isArray(spec.scenarios) ||
        !inRange(spec.start, 3410) || !inRange(spec.windows - 1, 71) || spec.start + spec.windows > 3411 ||
        !inRange(spec.budget, 20700) || spec.seeds.some(n => !inRange(n, 4294967295)) ||
        spec.scenarios.some(key => !Object.hasOwn(scenarios, key))) throw new Error('Invalid job')
  }
}

function restore(): Workspace {
  try {
    const saved = JSON.parse(sessionStorage.getItem(storage) ?? 'null')
    if (saved) {
      validate(saved)
      return saved
    }
  } catch { /* Discard obsolete or unavailable session data. */ }
  return { ...initial }
}

export function useSession() {
  return useState(() => ({ current: restore() }))[0]
}

export function usePosition() {
  return useOutletContext<RefObject<Workspace>>()
}

export function remember(ref: RefObject<Workspace>, patch: Partial<Workspace>) {
  ref.current = { ...ref.current, ...patch }
  try { sessionStorage.setItem(storage, JSON.stringify(ref.current)) } catch { /* In-memory navigation remains available. */ }
}

export function deploymentFor(report: Report, run: Run, step: number) {
  const { budget, start, windows } = report.experiment
  if (report.sensor_ids.length !== locations.length || locations.some((s,i) => s.id !== report.sensor_ids[i]) ||
      run.online_bits.length !== windows + 11) throw new Error('Schedule differs from replay')
  const index = start + Math.max(0, step - 11)
  const plan = {
    spec: { budget, algorithm: run.algorithm, seed: run.seed },
    availability: report.sensor_ids.map(id => run.selected_ids.includes(id)),
    selected_ids: run.selected_ids,
  }
  const failure = { start, scenario: run.scenario, bits: run.online_bits }
  validate({ ...initial, index, plan, failure })
  return { index, plan, failure }
}

export function availabilityAt(index: number, schedule?: Schedule) {
  if (!schedule) return
  const offset = index - schedule.start
  const rows = schedule.bits.slice(offset, offset + 12)
  if (offset < 0 || rows.length !== 12) throw new Error('Outside the experiment window')
  return rows.map(row => Array.from(row, bit => bit === '1'))
}
