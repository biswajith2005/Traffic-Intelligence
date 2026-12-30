import { useState, type ReactNode } from 'react'
import { Download } from 'lucide-react'
import { NetworkMap } from '../components/maps/NetworkMap'
import type { Site } from '../components/maps/mapTypes'
import { Panel, SeverityIndicator } from '../components/ui/Display'
import { downloadForecast } from '../services/forecast'
import { availabilityAt, usePosition } from '../hooks/workspace'
import { Link } from 'react-router'
import type { ForecastResponse, SensorForecast, WarningStatus } from '../types/forecast'
import './forecast.css'

const statuses = {
  early_warning: 'Early warning', already_severe: 'Already severe',
  no_warning: 'No warning', insufficient_data: 'Insufficient data',
}
const priority = Object.keys(statuses) as WarningStatus[]
const percent = (p: number | null) => p === null ? 'Unavailable' : (p * 100).toFixed(2) + '%'
const clock = (stamp: string) => stamp.slice(11, 16)
const score = (value: number | null) => value === null ? '—' : value.toFixed(5)

function ExportButtons({ index }: { index: number }) {
  const position = usePosition()
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  async function save(format: 'csv' | 'json') {
    setBusy(true)
    setFailed(false)
    try { await downloadForecast(index, format, position.current.plan?.spec, availabilityAt(index, position.current.failure)) }
    catch { setFailed(true) }
    finally { setBusy(false) }
  }
  return <div className="exports">
    {failed && <span role="alert">Download failed</span>}
    {(['csv', 'json'] as const).map(format =>
      <button key={format} disabled={busy} onClick={() => save(format)}
        title="Export all sensors and six horizons for this frame">
        <Download size={14} />{format.toUpperCase()}
      </button>)}
  </div>
}

function WarningDecision({ row, cutoff }: { row: SensorForecast; cutoff: number }) {
  const w = row.raw_warning
  return <section className="decision">
    <small>30 min onset decision</small>
    <h3>{statuses[w.warning_status]}</h3>
    {w.warning_score === null ? <p>{w.warning_status === 'already_severe'
      ? 'High congestion is already observed. New onset does not apply.'
      : 'No usable network history. The system abstained.'}</p> :
      <p>Raw {w.source} score <strong title={String(w.warning_score)}>{score(w.warning_score)}</strong>
        {' · '}<span className="whitespace-nowrap">Warn at ≥ {cutoff}</span></p>}
  </section>
}

function Details({ row }: { row: SensorForecast }) {
  const p = row.calibrated
  const d = row.duration
  const low = d.congestion_status === 'observed_low'
  const unknown = d.state_valid && d.observed_severity === 'Unknown'
  return <div className="forecast-details">
    <Panel>
      <h2>Calibrated risk</h2>
      <p>High congestion within 30 minutes. Warning decisions use a separate raw score.</p>
      <dl>
        <dt>High now · {p.state_source}</dt><dd>{percent(p.current_high_probability)}</dd>
        <dt>Onset if currently Low or Medium</dt>
        <dd>{p.current_state === 'High' ? 'Not applicable' : percent(p.conditional_onset_probability)}</dd>
        <dt>Joint onset risk</dt><dd>{percent(p.joint_onset_probability)}</dd>
      </dl>
    </Panel>
    <Panel>
      <h2>Remaining duration</h2>
      <p>Time until Low, conditional on current Medium or High congestion.</p>
      <dl>
        <dt>Medium or High now</dt><dd>{percent(d.congestion_probability)}</dd>
        <dt>Conditional estimate</dt><dd>{d.conditional_minutes == null
          ? low ? 'Not applicable' : 'Unavailable' : d.conditional_minutes.toFixed(1) + ' min'}</dd>
        <dt>Recovery time</dt><dd>{d.conditional_recovery?.replace('T', ' ') ?? '—'}</dd>
      </dl>
      {unknown && <p>Current congestion is uncertain. Duration applies only if active.</p>}
    </Panel>
  </div>
}

interface Selection {
  forecast: ForecastResponse
  sensor: number
  selectSensor: (index: number) => void
}

function WarningList({ forecast, sensor, selectSensor }: Selection) {
  const [filter, setFilter] = useState<WarningStatus | 'all'>('all')
  const rows = forecast.sensors.map((row, i) => ({ ...row.raw_warning, id: row.sensor_id, i }))
  const shown = rows.filter(r => filter === 'all' || r.warning_status === filter)
    .sort((a, b) => priority.indexOf(a.warning_status) - priority.indexOf(b.warning_status) ||
      (b.warning_score ?? -1) - (a.warning_score ?? -1))
  return <Panel className="warning-list">
    <div className="row spread"><h2>Network decisions</h2>
      <select aria-label="Filter decisions" value={filter}
        onChange={e => setFilter(e.target.value as typeof filter)}>
        <option value="all">All sensors ({rows.length})</option>
        {priority.map(s => <option key={s} value={s}>{statuses[s]} ({rows.filter(r => r.warning_status === s).length})</option>)}
      </select>
    </div>
    <div className="decision-counts">{priority.map(s =>
      <div key={s}><strong>{rows.filter(r => r.warning_status === s).length}</strong>{statuses[s]}</div>)}</div>
    <div className="warning-scroll">
      <table aria-label="Sensor warning decisions">
        <thead><tr><th>Sensor</th><th>Status</th><th>Basis</th><th>Raw score</th></tr></thead>
        <tbody>{shown.map(r => <tr key={r.id} data-active={r.i === sensor}>
          <td><button aria-pressed={r.i === sensor} onClick={() => selectSensor(r.i)}>{r.id}</button></td>
          <td>{statuses[r.warning_status]}</td><td>{r.warning_score === null ? '—' : r.source}</td>
          <td><code>{score(r.warning_score)}</code></td>
        </tr>)}</tbody>
      </table>
      {!shown.length && <p>No sensors match this decision at the selected time.</p>}
    </div>
  </Panel>
}

interface Props extends Selection {
  view: 'forecasting' | 'warnings'
  sites: Site[]
  controls: ReactNode
  lead: number
  selectLead: (index: number) => void
  inspect: (id: string) => void
}

export function ForecastWorkspace(props: Props) {
  const { view, forecast, sites, controls, sensor, lead, selectSensor, selectLead, inspect } = props
  const row = forecast.sensors[sensor]
  const step = row.speeds[lead]
  const warnings = view === 'warnings'
  return <div className="forecast-workspace">
    <div className="row spread">
      <div><h2>{warnings ? 'Severe congestion onset' : forecast.fallback ? 'Historical Average' : 'GRU with Masked Attention'}</h2>
        <p>METR-LA validation · {warnings ? 'Next 30 minutes' : 'Six horizons in mph'}</p>
      </div>
      <ExportButtons index={forecast.window_index} />
    </div>
    {controls}
    {forecast.fallback && <Panel className="outage" role="status">No visible network history. Speed and severity use Historical Average. Risk, duration and warnings are unavailable.</Panel>}
    <div className="forecast-grid">
      {warnings ? <WarningList {...props} /> :
        <NetworkMap sites={sites} activeId={row.sensor_id} onInspect={inspect}
          toolbar={<div className="map-lead">+{step.horizon_minutes} min · {step.timestamp.slice(0,16).replace('T',' ')} · {forecast.fallback ? 'Historical Average' : 'Predicted severity'}</div>} />}
      <Panel className="sensor-focus">
        <label>Sensor
          <select value={sensor} onChange={e => selectSensor(Number(e.target.value))}>
            {forecast.sensors.map((s, i) => <option key={s.sensor_id} value={i}>{s.sensor_id}</option>)}
          </select>
        </label>
        <p>{row.availability === 'hidden' && (sites[sensor].failed ? 'Simulated failure · ' : 'Unselected · ')}{row.observed_mph == null ? (forecast.fallback ? 'Observation unavailable' : 'Current state uncertain · Estimated from visible history') :
          'Observed · ' + row.observed_mph.toFixed(2) + ' mph · ' + row.calibrated.current_state}</p>
        {warnings ? <>
          <WarningDecision row={row} cutoff={forecast.warning_cutoff} />
          <h3>How to read this decision</h3>
          <p>Observed Low or Medium uses the raw conditional score. A missing reading uses the joint score, which accounts for possible High congestion now.</p>
          <p>The threshold applies at each origin. Repeated warnings may refer to one episode.</p>
        </> : <>
          <div className="lead-grid lead-heading"><span>Lead</span><span>Time</span><span>mph</span><span>Severity</span></div>
          {row.speeds.map((s, i) => <button className="lead-grid" key={s.timestamp}
            aria-pressed={lead === i} onClick={() => selectLead(i)}>
            <span>+{s.horizon_minutes}m</span><span>{clock(s.timestamp)}</span><span>{s.mph?.toFixed(2) ?? '—'}</span>
            {s.severity === 'Unknown' ? <span>Unknown</span> :
              <SeverityIndicator level={s.severity === 'High' ? 'Severe' : s.severity} />}
          </button>)}
          {row.speeds.some(s => s.clipped_for_severity) && <p>Negative model speeds are shown as returned. Severity uses a zero floor.</p>}
          <WarningDecision row={row} cutoff={forecast.warning_cutoff} />
        </>}
        <Link className="flow-link" to={warnings ? '/forecasting' : '/warnings'}>
          {warnings ? 'Inspect six forecasts' : 'Review warning decisions'} →
        </Link>
      </Panel>
    </div>
    <Details row={row} />
  </div>
}
