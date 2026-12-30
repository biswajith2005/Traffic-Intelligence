import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react'
import { NetworkMap } from '../components/maps/NetworkMap'
import { IconButton } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { ErrorState, LoadingState } from '../components/ui/States'
import { useReplay } from '../hooks/useReplay'
import { NetworkOverview } from './NetworkOverview'
import { remember, usePosition } from '../hooks/workspace'
import { scenarios } from '../services/robustness'
import { useState } from 'react'
import { Link } from 'react-router'
import { algorithms } from '../services/placement'
import { ForecastWorkspace } from './ForecastWorkspace'
import './replay.css'

function formatTime(stamp: string) {
  return stamp.slice(0, 16).replace('T', ' ')
}

type View = 'map' | 'forecasting' | 'warnings' | 'overview'

export function HistoricalReplay({ view = 'map' }: { view?: View }) {
  const position = usePosition()
  const [revision, reset] = useState(0)
  return <Replay key={revision} view={view} clear={() => {
    remember(position, { failure: undefined })
    reset(revision + 1)
  }} />
}

function Replay({ view, clear }: { view: View; clear: () => void }) {
  const requireForecast = view === 'forecasting' || view === 'warnings'
  const { catalog, frame, forecast, position, index, first, last, pending, failed, playing, speed,
    seek, toggle, setSpeed, retry, reset } = useReplay(requireForecast)
  const [sensor, chooseSensor] = useState(() => position.current.sensor)
  const [lead, chooseLead] = useState(() => position.current.lead)
  function selectSensor(i: number) {
    remember(position, { sensor: i })
    chooseSensor(i)
  }
  function selectLead(i: number) {
    remember(position, { lead: i })
    chooseLead(i)
  }
  if (!catalog || !frame) return <Panel>
    {failed ? <ErrorState message={!requireForecast ? 'Historical replay unavailable.' : 'Forecast unavailable for this replay frame.'} retry={retry} /> :
      <LoadingState message={!requireForecast ? 'Loading historical METR-LA observations…' : 'Loading frozen predictions…'} />}
    {failed && <div className="row mt-4">
      <Link className="flow-link" to="/system">Check system status</Link>
      <Link className="flow-link" to="/analytics">View saved validation results</Link>
      {position.current.failure && <button className="flow-link" onClick={clear}>Clear schedule</button>}
    </div>}
  </Panel>

  const { metadata, sensors } = catalog
  const { plan, failure } = position.current
  const online = failure?.bits[frame.window_index - first + 11]
  const t = metadata.history_steps - 1
  const sites = sensors.map(({ sensor_id, latitude, longitude }, i) => {
    const row = forecast?.sensors[i]
    const step = row?.speeds[lead]
    return {
      id: sensor_id, lat: latitude, lon: longitude, enabled: plan?.availability[i] ?? true,
      failed: plan?.availability[i] && online?.[i] === '0',
      placement: plan && (plan.availability[i] ? 'Selected' as const : 'Unselected' as const),
      observation: { timestamp: frame.origin, mph: frame.observation_mask[t][i] ? frame.speeds_mph[t][i] : null },
      prediction: step && row && forecast ? { step, fallback: forecast.fallback, warning: row.raw_warning.warning_status } : undefined,
      congestion: step?.severity === 'High' ? 'Severe' as const : step?.severity,
    }
  })
  const inspect = (id: string) => selectSensor(metadata.sensor_ids.indexOf(id))
  const controls = <>
    {plan && <div className="plan-strip">
      <span>Simulated placement · {algorithms[plan.spec.algorithm]} · {plan.selected_ids.length} / 207 selected · {plan.spec.budget.toLocaleString('en-US')} units</span>
      {failure && <span>{scenarios[failure.scenario]} · Seed {plan.spec.seed} · {sites.filter(s => s.failed).length} failed now · <button className="flow-link" onClick={clear}>Clear schedule</button></span>}
      <Link to="/placement">Edit placement</Link>
    </div>}
    <div className="replay-controls" role="group" aria-label="Replay controls">
    <div className="replay-clock">
      <small>Dataset time · 5 min steps</small>
      <time dateTime={frame.origin}>{formatTime(frame.origin)}</time>
    </div>
    <div className="transport">
      <IconButton label="Reset replay" title="Return to start" onClick={reset}><RotateCcw /></IconButton>
      <IconButton label="Previous frame" disabled={index === first} onClick={() => seek(index - 1)}><SkipBack /></IconButton>
      <IconButton label={playing ? 'Pause replay' : 'Play replay'} className="playback"
        disabled={!playing && (index === last || pending)} onClick={toggle}>
        {playing ? <Pause /> : <Play />}
      </IconButton>
      <IconButton label="Next frame" disabled={index === last} onClick={() => seek(index + 1)}><SkipForward /></IconButton>
      <select aria-label="Playback speed" value={speed} onChange={e => setSpeed(Number(e.target.value))}>
        {[0.5, 1, 2, 4].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
      </select>
    </div>
    <div className="timeline">
      <input type="range" min={first} max={last} disabled={first === last} step={1} value={index} aria-label="Replay timeline"
        aria-valuetext={'Frame ' + (index - first + 1) + ' of ' + (last - first + 1)}
        onChange={e => seek(e.currentTarget.valueAsNumber)} />
      <div><span>{failure ? 'Run start' : metadata.first_origin.slice(0, 10)}</span>
        <span>{failed ? 'Paused' : pending ? 'Seeking ' + (index - first + 1) : (index - first + 1) + ' / ' + (last - first + 1)}</span>
        <span>{failure ? 'Run end' : metadata.last_origin.slice(0, 10)}</span></div>
    </div>
    {failed && <ErrorState message="Frame unavailable. Showing the last loaded time." retry={retry} />}
    </div>
  </>

  if (view === 'overview') return <NetworkOverview
    {...{sites, controls, sensor, lead, selectLead, selectSensor, inspect, forecast}} />

  if (view !== 'map' && forecast) return <ForecastWorkspace
    {...{view, forecast, sites, controls, sensor, lead, selectSensor, selectLead, inspect}} />

  return <div className="replay">
    <NetworkMap sites={sites} activeId={sites[sensor].id} historical toolbar={controls} onInspect={inspect} />
    {forecast?.fallback && <p role="status">No usable history. Historical Average supplies speed and severity only.</p>}
    <p>Historical validation measurements in mph · No live feed · At 1×, playback waits one second between frames.</p>
  </div>
}
