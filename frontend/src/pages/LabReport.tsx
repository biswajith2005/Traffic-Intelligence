import { useState } from 'react'
import { useNavigate } from 'react-router'
import { deploymentFor, remember, usePosition } from '../hooks/workspace'
import { Download } from 'lucide-react'
import { Panel } from '../components/ui/Display'
import { algorithms, type Algorithm } from '../services/placement'
import { exportExperiment, metrics, scenarios, type Group, type Metric, type Report,
  type Run, type Scenario, type Score } from '../services/robustness'

const methods = Object.keys(algorithms) as Algorithm[]
const sections: Record<string, Metric[]> = {
  'Speed & severity': ['mae_mph','rmse_mph','severity_macro_f1','high_recall','speed_coverage',
    'sensor_origins','observed_origins','speed_targets','speed_predictions','high_targets'],
  'Early warnings': ['warning_precision','warning_recall','false_alarms','false_per_1000','false_already_high',
    'hits','known_outcomes','positive_events','warning_predictions','warning_coverage','unresolved_alerts'],
  'Severe episodes': ['episodes','detected','episode_recall','mean_lead_minutes','median_lead_minutes','duplicates'],
  'Remaining duration': ['duration_mae_minutes','duration_coverage','duration_predictions','completed','censored','unknown_duration'],
}
const stamp = (time: string) => time.slice(0,16).replace('T',' ')

function describe(rows: Score[], key: Metric) {
  const values = rows.map(s => s[key]).filter((n): n is number => n !== null)
  const n = values.length
  if (!n) return '—'
  const mean = values.reduce((a,b) => a+b, 0) / n
  const sd = n > 1 ? Math.sqrt(values.reduce((s,v) => s + (v-mean)**2, 0) / (n-1)) : 0
  const format = (v: number) => /recall|precision|coverage|f1/.test(key)
    ? (v * 100).toFixed(1) + '%' : v.toLocaleString('en-US', { maximumFractionDigits: 2 })
  return format(mean) + (n > 1 ? ' ± ' + format(sd) : '') + (n < rows.length ? ' (' + n + ')' : '')
}

function Schedule({ report, runs, resultSeed }: { report: Report; runs: Run[]; resultSeed: string }) {
  const position = usePosition()
  const navigate = useNavigate()
  const [error, setError] = useState(false)
  const plan = position.current.plan
  const [method, setMethod] = useState<Algorithm>(plan?.spec.algorithm ?? 'greedy')
  const [step, setStep] = useState(11)
  const [previewSeed, setSeed] = useState(plan && report.experiment.seeds.includes(plan.spec.seed) ? plan.spec.seed : report.experiment.seeds[0])
  const seed = resultSeed === 'all' ? previewSeed : Number(resultSeed)
  const run = runs.find(r => r.algorithm === method && r.seed === seed)!
  const bits = run.online_bits[step]
  const failed = report.sensor_ids.filter((id, i) => bits[i] === '0' && run.selected_ids.includes(id))
  const date = new Date(Date.parse(report.first_history + 'Z') + step * 300000)
  return <Panel className="lab-schedule">
    <div className="row spread"><h2>Availability schedule</h2>
      <button className="flow-link" onClick={() => {
        try {
          remember(position, deploymentFor(report, run, step))
          navigate('/')
        } catch { setError(true) }
      }}>Replay this run →</button>
    </div>
    {error && <p role="alert">This schedule does not match the validation network.</p>}
    <p>{scenarios[run.scenario]} · Apply this deployment to replay, forecasts and warnings. Playback starts at the chosen origin or, for history steps, the first origin.</p>
    <div className="lab-filters">
      <select aria-label="Schedule placement" value={method} onChange={e => setMethod(e.target.value as Algorithm)}>
        {methods.map(m => <option key={m} value={m}>{algorithms[m]}</option>)}</select>
      <select aria-label="Schedule seed" disabled={resultSeed !== 'all'} value={seed} onChange={e => setSeed(Number(e.target.value))}>
        {report.experiment.seeds.map(n => <option key={n} value={n}>Seed {n}</option>)}</select>
    </div>
    <p>{stamp(date.toISOString())} · {step < 11 ? 'Input history' : 'Origin ' + (step - 10)} · {run.selected_ids.length - failed.length} online · {failed.length} failed · {207 - run.selected_ids.length} unselected</p>
    <input type="range" aria-label="Schedule step" min={0} max={run.online_bits.length - 1} value={step}
      onChange={e => setStep(e.target.valueAsNumber)} />
    <details><summary>Failed sensor IDs</summary><code>{failed.join(', ') || 'None'}</code></details>
    <p>Across the run · {run.failed_site_steps} failed site-steps · {run.fallback_windows} Historical Average windows</p>
  </Panel>
}

export function LabReport({ id, report }: { id?: string; report: Report }) {
  const spec = report.experiment
  const active = usePosition().current.failure?.scenario
  const [scenario, setScenario] = useState<Scenario>(active && (active === 'intact' || spec.scenarios.includes(active)) ? active : spec.scenarios[0])
  const [group, setGroup] = useState<Group>('overall')
  const [seed, setSeed] = useState('all')
  const [failed, setFailed] = useState(false)
  const runs = report.runs.filter(r => r.scenario === scenario)
  const scores = (method: Algorithm, mode: Scenario) => report.runs.filter(r =>
    r.scenario === mode && r.algorithm === method && (seed === 'all' || r.seed === Number(seed)))
    .map(r => r.scores.find(s => s.group === group)!)
  const results = methods.map(m => scores(m, scenario))
  const bars = methods.map((m,i) => {
    const mean = (rows: Score[]) => {
      const x = rows.flatMap(s => s.mae_mph === null ? [] : [s.mae_mph])
      return x.length ? x.reduce((a,b) => a + b) / x.length : null
    }
    return { m, current:mean(results[i]), base:mean(scores(m, 'intact')) }
  })
  const max = Math.max(1, ...bars.flatMap(b => [b.current ?? 0, b.base ?? 0]))
  async function save(format: 'csv' | 'json') {
    setFailed(false)
    if (!id) return
    try { await exportExperiment(id, format) } catch { setFailed(true) }
  }
  return <>
    <Panel className="lab-results">
      <div className="row spread">
        <h2>Validation comparison</h2>
        {id && <div className="exports">{(['csv','json'] as const).map(kind =>
          <button key={kind} onClick={() => save(kind)}><Download size={14} />{kind.toUpperCase()}</button>)}</div>}
      </div>
      {failed && <p role="alert">Export unavailable. Check whether the job has expired.</p>}
      <p>{stamp(report.first_origin)} – {stamp(report.last_origin)} · {spec.windows} origins · {spec.budget.toLocaleString('en-US')} units · {runs[0].selected_ids.length} deployed · {report.runs.length} runs</p>
      <div className="lab-filters">
        <select aria-label="Result scenario" value={scenario} onChange={e => setScenario(e.target.value as Scenario)}>
          {(['intact', ...spec.scenarios] as Scenario[]).map(k => <option key={k} value={k}>{scenarios[k]}</option>)}</select>
        <select aria-label="Location group" value={group} onChange={e => setGroup(e.target.value as Group)}>
          <option value="overall">Overall network</option><option value="visible">Visible sites</option>
          <option value="hidden">Hidden sites</option></select>
        <select aria-label="Result seed" value={seed} onChange={e => setSeed(e.target.value)}>
          <option value="all">All {spec.seeds.length} seeds</option>
          {spec.seeds.map(n => <option key={n} value={n}>Seed {n}</option>)}</select>
      </div>
      <h3>Speed MAE · mph</h3>
      <p>Blue shows this scenario. Grey shows the same deployment without failures. Lower is better.</p>
      <div className="lab-bars">{bars.map(({m,current,base}) =>
        <div key={m}><span>{algorithms[m]}</span>
          <div>{[current,base].map((v,i) => <div key={i}>
            <i style={{width: ((v ?? 0) / max * 100) + '%'}} /><code>{v?.toFixed(2) ?? '—'}</code>
          </div>)}</div>
        </div>)}</div>
      <p>Across seeds, values show the mean ± sample SD. Parentheses give contributing seeds when incomplete. A dash means no evaluable sample.</p>
      <p>Visible means selected and online at the origin. Readings may still be missing. Hidden includes failed and unselected sites. Group membership varies across runs.</p>
      <p className="scroll-help">Scroll the table sideways to compare all three algorithms.</p>
      <div className="lab-scroll" tabIndex={0} role="region" aria-label="Comparison metrics">
        <table><thead><tr><th>Metric</th><th>Greedy</th><th>Uniform</th><th>Random</th></tr></thead>
          {Object.entries(sections).map(([title, keys]) => <tbody key={title}>
            <tr><th scope="rowgroup" colSpan={4}>{title}</th></tr>
            {keys.map(key => <tr key={key}><th scope="row">{metrics[key]}</th>
              {results.map((rows,i) => <td key={methods[i]}>{describe(rows, key)}</td>)}</tr>)}
          </tbody>)}
        </table>
      </div>
      <p>Six horizons pooled. Missed onsets include abstentions. Episode lead uses the earliest valid alert per bounded episode. Duration errors use completed recoveries only.</p>
    </Panel>
    <Schedule report={report} runs={runs} resultSeed={seed} />
  </>
}
