import { useEffect, useState } from 'react'
import { Activity, Crosshair, Gauge, ScanLine, Info, Play } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import reportUrl from '../../../outputs/system_integration/phase5/validation.json?url'
import { ErrorState, LoadingState } from '../components/ui/States'
import type { Report } from '../services/robustness'
import { LabReport } from './LabReport'
import './lab.css'
import { locations, presets } from '../data/validation.json'
import { Panel, MetricCard } from '../components/ui/Display'
import { Tooltip } from '../components/ui/Overlays'
import { Coverage } from '../components/charts/Coverage'
import { Comparison } from '../components/charts/Comparison'
import { SensorMap } from '../components/maps/SensorMap'
import { getSensors } from '../services/metadata'
import './overview.css'

export default function ResearchAnalytics() {
  const [params] = useSearchParams()
  const placement = params.get('study') === 'failures'
  return <div className="overview">
    <div className="study-tabs">
      <Link aria-current={!placement ? 'page' : undefined} to="/analytics">Forecast models</Link>
      <Link aria-current={placement ? 'page' : undefined} to="/analytics?study=failures">Placement &amp; failures</Link>
      <Link className="open-replay" to="/?mode=replay"><Play size={14} />Historical replay</Link>
    </div>
    {placement ? <PlacementStudy /> : <ValidationSnapshot />}
  </div>
}

function PlacementStudy() {
  const [attempt, retry] = useState(0)
  const [report, setReport] = useState<Report | null>()
  useEffect(() => {
    const controller = new AbortController()
    async function read() {
      try {
        const response = await fetch(reportUrl, { signal: controller.signal })
        if (!response.ok) throw new Error()
        const data: Report & { dataset: string } = await response.json()
        if (data.dataset !== 'METR-LA validation' || data.sensor_ids.length !== locations.length ||
            locations.some((s,i) => s.id !== data.sensor_ids[i]) || !data.runs.length) throw new Error()
        if (!controller.signal.aborted) setReport(data)
      } catch {
        if (!controller.signal.aborted) setReport(null)
      }
    }
    read()
    return () => controller.abort()
  }, [attempt])
  if (report === undefined) return <LoadingState message="Opening saved validation report…" />
  if (!report) return <Panel><ErrorState message="Saved placement study unavailable."
    retry={() => { setReport(undefined); retry(n => n + 1) }} /></Panel>
  return <>
    <p className="study-note">Saved METR-LA validation experiment · {report.experiment.windows} consecutive origins, seeds {report.experiment.seeds.join(', ')}.
      This short window illustrates scenario trade-offs. Replay a schedule to inspect individual predictions.</p>
    <div className="lab saved-lab"><LabReport report={report} /></div>
    <footer>Source · Phase 5 validation.json · Simulated first-year costs and failures · Independent of your current deployment</footer>
  </>
}

function ValidationSnapshot() {
  const [index, setIndex] = useState(1)
  const [sites, setSites] = useState<typeof locations | null>()
  useEffect(() => {
    const controller = new AbortController()
    getSensors(controller.signal).then(({ dataset, count, sensors }) => {
      if (dataset !== 'METR-LA' || count !== locations.length || sensors.length !== count) {
        throw new Error('Unexpected sensor catalog')
      }
      const aligned = sensors.map(({ index, sensor_id, latitude, longitude }, i) => {
        const site = locations[i]
        if (index !== i || sensor_id !== site.id || latitude !== site.lat || longitude !== site.lon) {
          throw new Error('Sensor metadata differs from the saved validation snapshot')
        }
        return { id: sensor_id, lat: latitude, lon: longitude, visible: site.visible }
      })
      if (!controller.signal.aborted) setSites(aligned)
    }).catch(() => {
      if (!controller.signal.aborted) setSites(null)
    })
    return () => controller.abort()
  }, [])
  const preset = presets[index]
  const enabled = locations.filter(site => site.visible[index]).length
  const proposed = preset.metrics.find(m => m.model === 'Dropout')!
  const values = [
    { icon: Gauge, label: 'Mean absolute error', value: proposed.mae.toFixed(2), unit: 'mph' },
    { icon: Activity, label: 'Root mean square error', value: proposed.rmse.toFixed(2), unit: 'mph' },
    { icon: ScanLine, label: 'Severity accuracy', value: (proposed.accuracy * 100).toFixed(1), unit: '%' },
    { icon: Crosshair, label: 'High congestion recall', value: (proposed.recall * 100).toFixed(1), unit: '%' },
  ]
  return <>
    <section className="overview-top">
      <div className="row">
        <h2>{enabled ? 'Dropout attention' : 'Historical fallback'}</h2>
        <Tooltip text="Metrics across all locations and six horizons. Hidden inputs retain their genuine evaluation targets.">
          <button className="info" aria-label="About these metrics"><Info size={16} /></button>
        </Tooltip>
      </div>
      <span className="technical">METR-LA · Validation · Seed 42</span>
    </section>
    <Panel className="summary" aria-label="Validation metrics" aria-live="polite">
      {values.map(({ icon: Icon, ...metric }) => <div key={metric.label}>
        <Icon size={19} aria-hidden /><MetricCard {...metric} />
      </div>)}
    </Panel>
    <div className="dashboard">
      <SensorMap preset={index} locations={sites ?? locations} />
      <Coverage enabled={enabled} index={index} change={setIndex} />
      <Comparison metrics={preset.metrics} />
    </div>
    <footer>Saved validation results · Simulated input masks · Seed 42 · No live camera data
      <span role="status">{sites === null ? ' · Using bundled sensor coordinates' :
        sites && ' · Sensor coordinates from API'}</span>
    </footer>
  </>
}
