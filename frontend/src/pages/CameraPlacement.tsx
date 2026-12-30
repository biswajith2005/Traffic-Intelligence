import { useEffect, useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { useNavigate } from 'react-router'
import { NetworkMap } from '../components/maps/NetworkMap'
import type { Site } from '../components/maps/mapTypes'
import { Button } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { ErrorState, LoadingState } from '../components/ui/States'
import { remember, usePosition } from '../hooks/workspace'
import { algorithms, getCandidates, optimize, type Algorithm, type Candidates, type PlacementPlan } from '../services/placement'
import './placement.css'

const units = (n: number) => n.toLocaleString('en-US')
const share = (n: number) => (100 * n).toFixed(2) + '%'
const notes = {
  greedy: 'Prioritizes training congestion weight per unit spent.',
  uniform: 'Starts near the centre, then spreads sites by distance.',
  random: 'Packs sites in a repeatable random order using the displayed seed.',
}

function Comparison({ plan }: { plan: PlacementPlan }) {
  return <Panel className="plan-comparison">
    <div>
      <h2>Weighted coverage</h2>
      <p>Share of training congestion weight at selected sites. This measures placement coverage, not forecast accuracy.</p>
    </div>
    <div className="plan-bars">
      {plan.comparison.map(m => <div key={m.algorithm} data-active={m.algorithm === plan.spec.algorithm}>
        <span>{algorithms[m.algorithm]}</span>
        <div><div style={{ width: share(m.weighted_coverage) }} /></div>
        <code>{share(m.weighted_coverage)}</code>
      </div>)}
    </div>
  </Panel>
}

export function CameraPlacement() {
  const position = usePosition()
  const navigate = useNavigate()
  const applied = position.current.plan
  const seed = applied?.spec.seed ?? 42
  const [algorithm, choose] = useState<Algorithm>(applied?.spec.algorithm ?? 'greedy')
  const [amount, setAmount] = useState(String(applied?.spec.budget ?? 5200))
  const [data, setData] = useState<Candidates>()
  const [plan, setPlan] = useState<PlacementPlan>()
  const [failed, setFailed] = useState(false)
  const [attempt, retry] = useState(0)
  const budget = Number(amount)
  const price = data ? data.installation + data.maintenance : 0
  const max = price * (data?.candidates.length ?? 0)
  const valid = !!amount && Number.isInteger(budget) && budget >= 0 && budget <= max
  const ready = valid && plan?.spec.budget === budget && plan.spec.algorithm === algorithm

  useEffect(() => {
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(15000)])
    setFailed(false)
    const timer = setTimeout(async () => {
      try {
        if (!data) {
          const catalog = await getCandidates(signal)
          if (!controller.signal.aborted) setData(catalog)
        } else if (valid) {
          const result = await optimize({ budget, algorithm, seed }, data, signal)
          if (!controller.signal.aborted) setPlan(result)
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      }
    }, data ? 180 : 0)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [data, valid, algorithm, budget, attempt, seed])

  function apply(selection?: PlacementPlan) {
    const deployment = selection && {
      spec: selection.spec, selected_ids: selection.selected_ids, availability: selection.availability,
    }
    remember(position, { plan: deployment, failure: undefined })
    navigate('/forecasting')
  }

  const error = <ErrorState message="Placement unavailable. Check the verified training inputs and API."
    retry={() => retry(n => n + 1)} />
  if (!data || !plan) return <Panel>{failed ? error : <LoadingState message="Loading simulated camera candidates…" />}</Panel>

  const summary = plan.comparison.find(m => m.algorithm === plan.spec.algorithm)!
  const sites: Site[] = data.candidates.map(({ sensor_id, latitude, longitude, index, importance }) => ({
    id: sensor_id, lat: latitude, lon: longitude, importance,
    enabled: plan.availability[index], placement: plan.availability[index] ? 'Selected' : 'Unselected',
  }))
  return <div className="placement-page">
    <Panel className="plan-editor">
      <div className="row spread">
        <h2>First-year budget</h2>
        <input type="number" min={0} max={max} step={1} aria-label="Budget in simulated units"
          value={amount} aria-invalid={!valid} onChange={e => setAmount(e.target.value)} />
      </div>
      <input type="range" min={0} max={max} step={1} value={budget}
        aria-label="Camera budget" onChange={e => setAmount(e.target.value)} />
      <div className="row spread plan-scale"><span>0</span><span>{units(max)} simulated units</span></div>
      {!valid && <p role="alert">Enter a whole number from 0 to {units(max)}.</p>}
      <label>Selection algorithm
        <select value={algorithm} onChange={e => choose(e.target.value as Algorithm)}>
          {Object.entries(algorithms).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
      </label>
      <p>{notes[algorithm]} · Seed {seed}</p>
      {position.current.failure && <p>Applying a new plan clears the current failure schedule.</p>}
      <div role="status">
        <div className="plan-count">
          <div><small>Sites selected</small><strong>{summary.count}<span> / {sites.length}</span></strong></div>
          <div><small>Site coverage</small><strong>{share(summary.coverage)}</strong></div>
        </div>
        <dl>
          <dt>Installation · {data.installation} per site</dt><dd>{units(summary.installation)}</dd>
          <dt>Maintenance · {data.maintenance} per site</dt><dd>{units(summary.maintenance)}</dd>
          <dt>Total units</dt><dd>{units(summary.total)}</dd>
          <dt>Unspent</dt><dd>{units(summary.remaining)}</dd>
        </dl>
        {!ready && <p>Showing previous preview · {algorithms[plan.spec.algorithm]} · {units(plan.spec.budget)} units</p>}
        {ready && !summary.count && <p>No selected sensors. Speed falls back to Historical Average and warnings abstain.</p>}
      </div>
      {failed && error}
      <Button primary disabled={!ready || failed} onClick={() => apply(plan)}>Apply &amp; forecast <ArrowRight size={16} /></Button>
      {applied && <div className="active-plan">
        <p>Applied · {algorithms[applied.spec.algorithm]} · {units(applied.spec.budget)} units</p>
        <button onClick={() => apply()}>Clear plan and restore all inputs</button>
      </div>}
    </Panel>
    <NetworkMap sites={sites} onInspect={id => remember(position, {sensor: sites.findIndex(s => s.id === id)})} />
    <Comparison plan={plan} />
    <p className="plan-note">Simulation only · One candidate per METR-LA sensor. Costs are illustrative.
      Valid training readings contribute 0 for Low, ½ for Medium and 1 for High, averaged per site.
      All methods use the same budget and site count. Selected sensors can still have missing observations.</p>
  </div>
}
