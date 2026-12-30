import { useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import { Aperture, ArrowUpRight, Bell, Gauge, Radio, TrendingUp } from 'lucide-react'
import { NetworkMap } from '../components/maps/NetworkMap'
import { measurement, type Site } from '../components/maps/mapTypes'
import { Dial } from '../components/charts/Coverage'
import { MetricCard, Panel } from '../components/ui/Display'
import { SegmentedControl } from '../components/ui/Controls'
import { sources, videoUrl } from '../services/vision'
import type { ForecastResponse } from '../types/forecast'
import './overview.css'

const horizons = ['5m','10m','15m','20m','25m','30m']
const workflow = [
  ['/?mode=replay', 'Explore the map', 'Choose a validation time and inspect a sensor.'],
  ['/placement', 'Apply a budget', 'Compare simulated placements and apply a plan.'],
  ['/forecasting', 'Inspect the forecast', 'Choose a horizon and check estimated severity.'],
  ['/warnings', 'Review onset risk', 'Check the warning score and its source.'],
  ['/analytics?study=failures', 'Replay a failure', 'Choose a saved schedule and replay the run.'],
  ['/robustness', 'Test another scenario', 'Use the replay settings to compare deployments.'],
]

function Walkthrough() {
  const [video, setVideo] = useState<string | null>()
  useEffect(() => {
    const controller = new AbortController()
    sources(controller.signal).then(list => {
      if (!controller.signal.aborted) setVideo(list.find(s => s.status === 'available')?.camera_id ?? null)
    }).catch(() => { if (!controller.signal.aborted) setVideo(null) })
    return () => controller.abort()
  }, [])
  return <div className="dashboard tour">
    <Panel>
      <h2>Walk through a scenario</h2>
      <ol>{workflow.map(([to, action, detail]) => <li key={to}>
        <Link to={to}><strong>{action} <ArrowUpRight size={15} /></strong>{detail}</Link>
      </li>)}</ol>
    </Panel>
    <Panel>
      <Link to="/monitoring" className="row spread"><h2>Recorded video</h2><ArrowUpRight size={18} /></Link>
      {video ? <video controls playsInline muted preload="metadata" src={videoUrl(video)}
        onLoadedMetadata={event => {
          const player = event.currentTarget
          if (Number.isFinite(player.duration)) player.currentTime = player.duration / 2
        }}
        aria-label={'Recorded footage ' + video} onError={() => setVideo(null)} /> :
        <p role="status">{video === null ? 'Video preview unavailable' : 'Checking video sources…'}</p>}
      <p>{video && video + ' · '}Independent footage. Video analytics use their own clock and do not feed these forecasts.</p>
    </Panel>
  </div>
}

interface Props {
  sites: Site[]
  controls: ReactNode
  sensor: number
  lead: number
  selectSensor: (i: number) => void
  selectLead: (i: number) => void
  inspect: (id: string) => void
  forecast?: ForecastResponse
}

export function NetworkOverview({ sites, controls, sensor, lead, selectSensor, selectLead, inspect, forecast }: Props) {
  const site = sites[sensor]
  const readings = sites.flatMap(s => s.observation?.mph == null ? [] : [s.observation.mph])
  const enabled = sites.filter(s => s.enabled && !s.failed).length
  const mean = readings.length ? (readings.reduce((sum,v) => sum + v, 0) / readings.length).toFixed(1) : '—'
  const decisions = forecast?.sensors.filter(s => s.raw_warning.warning_status !== 'insufficient_data')
  const alerts = decisions?.length ? decisions.filter(s => s.raw_warning.warning_status === 'early_warning').length : '—'
  const severe = forecast?.sensors.filter(s => s.speeds[lead].severity === 'High').length
  const step = site.prediction?.step
  const metrics = [
    { icon: Radio, label: 'Observed sensors', value: readings.length, unit: '/ ' + sites.length },
    { icon: Gauge, label: 'Mean observed speed', value: mean, unit: 'mph' },
    { icon: TrendingUp, label: 'Predicted High · +' + horizons[lead], value: severe ?? '—', unit: 'sites' },
    { icon: Bell, label: 'Early warnings · 30m', value: alerts, unit: 'sites' },
  ]
  return <div className="overview operations">
    <div className="row spread context-line">
      <span>METR-LA · Historical validation replay</span>
      <a className="flow-link" href="#walkthrough">Demo guide ↓</a>
    </div>
    {controls}
    {!forecast ? <p role="status">Forecasts unavailable. Historical readings remain available. <Link className="flow-link" to="/forecasting">Retry in forecasts</Link></p> :
      forecast.fallback && <p role="status">No visible history. Historical Average supplies speed and severity. Warning decisions are unavailable.</p>}
    <Panel className="summary" aria-label="Current frame summary">
      {metrics.map(({icon: Icon, ...m}) => <div key={m.label}><Icon size={18} /><MetricCard {...m} /></div>)}
    </Panel>
    <div className="dashboard">
      <NetworkMap sites={sites} activeId={site.id} historical onInspect={inspect} />
      <div className="focus-column">
        <section className="dial-pane">
          <div className="row spread"><h2>Observation coverage</h2><Aperture size={20} /></div>
          <Dial enabled={readings.length} caption="observed" />
          <div className="row spread"><span>{enabled} enabled · {enabled - readings.length} missing</span>
            <Link to="/placement">Edit plan →</Link>
          </div>
        </section>
        <Panel className="spotlight">
          <label className="row spread">Sensor
            <select value={sensor} onChange={e => selectSensor(Number(e.target.value))}>
              {sites.map((s,i) => <option key={s.id} value={i}>{s.id}</option>)}
            </select>
          </label>
          <div className="row spread"><span>Observed now</span><code>{measurement(site)}</code></div>
          <SegmentedControl label="Forecast horizon" options={horizons} value={horizons[lead]}
            onChange={s => selectLead(horizons.indexOf(s))} />
          <div className="row spread"><span>{forecast?.fallback ? 'Historical mean' : 'Forecast'} +{horizons[lead]}</span>
            <code>{step?.mph == null ? 'Unavailable' : step.mph.toFixed(2) + ' mph · ' + step.severity}</code>
          </div>
          <div className="row spread">
            <Link className="flow-link" to="/forecasting">View forecast →</Link>
            <Link className="flow-link" to="/warnings">View warnings →</Link>
          </div>
        </Panel>
      </div>
    </div>
    <section id="walkthrough" aria-label="Demo guide"><Walkthrough /></section>
  </div>
}
