import { useEffect, useState, type FormEvent } from 'react'
import { ArrowRight, FlaskConical } from 'lucide-react'
import { Button } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { remember, usePosition } from '../hooks/workspace'
import { failures, scenarios, pollJob, startExperiment, type Experiment, type Failure, type Job } from '../services/robustness'
import { Link } from 'react-router'
import { LabReport } from './LabReport'
import './lab.css'

const choices = Object.keys(failures) as Failure[]

export function RobustnessLab() {
  const position = usePosition()
  const [id, setId] = useState(position.current.lab?.id)
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const [spec, setSpec] = useState<Experiment>(() => position.current.lab?.experiment ?? ({
    budget: position.current.plan?.spec.budget ?? 5200, start: position.current.index,
    windows: Math.min(12, 3411 - position.current.index), seeds: [42, 43, 44],
    scenarios: ['fixed50'], multiple: 2, dropout_pct: 25, burst_pct: 4, burst_steps: 8,
  }))
  const [seedText, setSeedText] = useState(() => spec.seeds.join(', '))
  const seeds = seedText.split(',').map(part => /^\d+$/.test(part.trim()) ? Number(part) : NaN)
  const runs = (spec.scenarios.length + 1) * 3 * seeds.length
  const workload = runs * spec.windows
  const invalid = seeds.length < 2 || seeds.length > 5 || seeds.some(s => !Number.isInteger(s) || s > 4294967295) ||
    new Set(seeds).size !== seeds.length ? 'Enter 2 to 5 distinct unsigned 32-bit seeds.' :
    !spec.scenarios.length ? 'Choose at least one failure mode.' :
    spec.start + spec.windows > 3411 ? 'Window ends outside validation. Reduce the start or length.' :
    workload > 2160 ? 'Reduce the windows, seeds or scenarios to stay within 2,160 evaluations.' : ''
  const busy = starting || (!!id && !error && (!job || job.state === 'running'))
  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    let timer: number
    async function check(key: string) {
      try {
        const next = await pollJob(key, controller.signal)
        if (controller.signal.aborted) return
        setJob(next)
        if (next.state === 'running') timer = window.setTimeout(() => check(key), 750)
        if (next.state === 'failed') setError('Experiment failed. Check backend logs and retry.')
      } catch {
        if (!controller.signal.aborted) setError('Job unavailable or expired. Check the backend and rerun.')
      }
    }
    check(id)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [id])

  async function submit(e: FormEvent) {
    e.preventDefault()
    if (invalid || busy) return
    setStarting(true)
    setError('')
    try {
      const experiment = { ...spec, seeds,
        multiple:spec.scenarios.includes('multiple') ? spec.multiple : 2,
        dropout_pct:spec.scenarios.includes('dropout') ? spec.dropout_pct : 25,
        burst_pct:spec.scenarios.includes('intermittent') ? spec.burst_pct : 4,
        burst_steps:spec.scenarios.includes('intermittent') ? spec.burst_steps : 8 }
      const next = await startExperiment(experiment)
      remember(position, { lab: { id:next.id, experiment } })
      setJob(next)
      setId(next.id)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not start experiment')
    } finally { setStarting(false) }
  }

  function number(field: keyof Omit<Experiment, 'seeds' | 'scenarios'>, label: string, min: number, max: number) {
    return <label>{label}<input type="number" required min={min} max={max} step={1}
      value={Number.isFinite(spec[field]) ? spec[field] : ''}
      onChange={e => setSpec({ ...spec, [field]:e.target.valueAsNumber })} /></label>
  }

  return <div className="lab">
    <Panel className="lab-config">
      <form onSubmit={submit}>
        <fieldset disabled={busy}>
          <div className="row spread"><h2>Experiment setup</h2>
            <button type="button" onClick={() => setSpec({ ...spec,
              budget:position.current.plan?.spec.budget ?? 5200, start:position.current.index,
              windows:Math.min(spec.windows || 12, 3411 - position.current.index),
            })}>Use replay settings</button>
          </div>
          <p>Compare all three placements on identical METR-LA validation origins. Your applied plan stays unchanged.</p>
          {position.current.failure && <p>Replay · {scenarios[position.current.failure.scenario]} · Seed {position.current.plan?.spec.seed}.
            Use replay settings copies the current budget and start index. Choose the experiment scenarios below.</p>}
          <div className="lab-fields">
            {number('budget', 'Budget · units', 0, 20700)}
            <label>Seeds<input value={seedText} onChange={e => setSeedText(e.target.value)} required /></label>
            {number('start', 'Start index · from 0', 0, 3410)}
            {number('windows', 'Origins · 1–72', 1, 72)}
          </div>
          <div className="row spread"><h3>Failure modes</h3>
            <button type="button" onClick={() => setSpec({ ...spec, scenarios: spec.scenarios.length === choices.length ? [] : choices })}>
              {spec.scenarios.length === choices.length ? 'Clear all' : 'Select all'}</button>
          </div>
          <div className="lab-checks">{choices.map(key => <label key={key}>
            <input type="checkbox" checked={spec.scenarios.includes(key)}
              onChange={e => setSpec({ ...spec, scenarios:e.target.checked ?
                [...spec.scenarios, key] : spec.scenarios.filter(item => item !== key) })} />
            {failures[key]}</label>)}</div>
          <div className="lab-fields">
            {spec.scenarios.includes('multiple') && number('multiple', 'Failed sites', 2, 207)}
            {spec.scenarios.includes('dropout') && number('dropout_pct', 'Dropout % / step', 1, 99)}
            {spec.scenarios.includes('intermittent') && <>
              {number('burst_pct', 'Burst start %', 1, 99)}
              {number('burst_steps', 'Burst steps', 1, 24)}</>}
          </div>
          <p>Failures affect deployed sites only. Includes a no-failure reference for each seed. One step is five minutes.</p>
          {invalid ? <p role="alert">{invalid}</p> :
            <strong>{runs} runs · {Number.isFinite(workload) ? workload.toLocaleString('en-US') : '—'} origin evaluations</strong>}
          <Button primary type="submit" disabled={!!invalid || busy}>Run experiment <ArrowRight size={16} /></Button>
        </fieldset>
      </form>
    </Panel>
    <div className="lab-output">
      {error && <Panel role="alert">{error}</Panel>}
      {busy ? <Panel role="status"><h2>Evaluating frozen models</h2>
        {job && !starting && <><progress max={job.total} value={job.completed} />
          <p>{job.completed} of {job.total} runs complete</p></>}</Panel> :
        job?.report ? <LabReport key={job.id} id={job.id} report={job.report} /> :
          <Panel className="lab-intro">
            <FlaskConical size={29} />
            <h2>Compare network resilience</h2>
            <Link className="flow-link" to="/analytics?study=failures">Explore saved validation runs →</Link>
            <p>Run a paired simulation to see how losing camera inputs affects forecasts, warning lead time and recovery estimates.</p>
            <ol>
              <li>Greedy cost-benefit <span>Training congestion weights</span></li>
              <li>Uniform spatial <span>Geographic spread</span></li>
              <li>Seeded random <span>Random site selection</span></li>
            </ol>
            <p>All 207 locations retain their genuine targets. Results include visible and hidden sites, counts and seed variation.</p>
          </Panel>}
    </div>
  </div>
}
