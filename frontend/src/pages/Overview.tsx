import { useEffect, useState } from 'react'
import { Activity, Crosshair, Gauge, ScanLine, Info, Play } from 'lucide-react'
import { Link, useSearchParams } from 'react-router'
import { HistoricalReplay } from './HistoricalReplay'
import { locations, presets } from '../data/validation.json'
import { Panel, MetricCard } from '../components/ui/Display'
import { Tooltip } from '../components/ui/Overlays'
import { Coverage } from '../components/charts/Coverage'
import { Comparison } from '../components/charts/Comparison'
import { SensorMap } from '../components/maps/SensorMap'
import { getSensors } from '../services/metadata'
import './overview.css'

export default function Overview() {
  const [params] = useSearchParams()
  return params.get('mode') === 'replay' ? <HistoricalReplay /> : <ValidationSnapshot />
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
  return <div className="overview">
    <section className="overview-top">
      <div className="row">
        <h2>{enabled ? 'Dropout attention' : 'Historical fallback'}</h2>
        <Tooltip text="Metrics across all locations and six horizons. Hidden inputs retain their genuine evaluation targets.">
          <button className="info" aria-label="About these metrics"><Info size={16} /></button>
        </Tooltip>
      </div>
      <Link className="open-replay" to="/?mode=replay"><Play size={14} />Historical replay</Link>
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
  </div>
}
