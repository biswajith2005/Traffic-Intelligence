import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react'
import { NetworkMap } from '../components/maps/NetworkMap'
import { IconButton } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { ErrorState, LoadingState } from '../components/ui/States'
import { useReplay } from '../hooks/useReplay'
import { useState } from 'react'
import { Link } from 'react-router'
import { algorithms } from '../services/placement'
import { ForecastWorkspace } from './ForecastWorkspace'
import './replay.css'

function formatTime(stamp: string) {
  return stamp.slice(0, 16).replace('T', ' ')
}

export function HistoricalReplay({ view = 'map' }: { view?: 'map' | 'forecasting' | 'warnings' }) {
  const { catalog, frame, forecast, position, index, last, pending, failed, playing, speed,
    seek, toggle, setSpeed, retry, reset } = useReplay(view !== 'map')
  const [sensor, chooseSensor] = useState(() => position.current.sensor)
  const [lead, chooseLead] = useState(() => position.current.lead)
  function selectSensor(i: number) {
    position.current.sensor = i
    chooseSensor(i)
  }
  function selectLead(i: number) {
    position.current.lead = i
    chooseLead(i)
  }
  if (!catalog || !frame) return <Panel>
    {failed ? <ErrorState message={view === 'map' ? 'Historical replay unavailable.' : 'Forecast unavailable for this replay frame.'} retry={retry} /> :
      <LoadingState message={view === 'map' ? 'Loading historical METR-LA observations…' : 'Loading frozen predictions…'} />}
  </Panel>

  const { metadata, sensors } = catalog
  const plan = position.current.plan
  const t = metadata.history_steps - 1
  const sites = sensors.map(({ sensor_id, latitude, longitude }, i) => {
    const row = forecast?.sensors[i]
    const step = row?.speeds[lead]
    return {
      id: sensor_id, lat: latitude, lon: longitude, enabled: plan?.availability[i] ?? true,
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
      <Link to="/placement">Edit placement</Link>
    </div>}
    <div className="replay-controls" role="group" aria-label="Replay controls">
    <div className="replay-clock">
      <small>Dataset time · 5 min steps</small>
      <time dateTime={frame.origin}>{formatTime(frame.origin)}</time>
    </div>
    <div className="transport">
      <IconButton label="Reset replay" title="Return to start" onClick={reset}><RotateCcw /></IconButton>
      <IconButton label="Previous frame" disabled={!index} onClick={() => seek(index - 1)}><SkipBack /></IconButton>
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
      <input type="range" min={0} max={last} step={1} value={index} aria-label="Replay timeline"
        aria-valuetext={'Frame ' + (index + 1) + ' of ' + (last + 1)}
        onChange={e => seek(e.currentTarget.valueAsNumber)} />
      <div><span>{metadata.first_origin.slice(0, 10)}</span>
        <span>{failed ? 'Paused' : pending ? 'Seeking ' + (index + 1) : (index + 1) + ' / ' + (last + 1)}</span>
        <span>{metadata.last_origin.slice(0, 10)}</span></div>
    </div>
    {failed && <ErrorState message="Frame unavailable. Showing the last loaded time." retry={retry} />}
    </div>
  </>

  if (view !== 'map' && forecast) return <ForecastWorkspace
    {...{view, forecast, sites, controls, sensor, lead, selectSensor, selectLead, inspect}} />

  return <div className="replay">
    <NetworkMap sites={sites} toolbar={controls} onInspect={inspect} />
    {forecast?.fallback && <p role="status">No usable history. Historical Average supplies speed and severity only.</p>}
    <p>Historical validation measurements in mph · No live feed · At 1×, playback waits one second between frames.</p>
  </div>
}
