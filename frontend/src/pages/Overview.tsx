import { useState } from 'react'
import { Activity, Crosshair, Gauge, ScanLine, Info } from 'lucide-react'
import { locations, presets } from '../data/validation.json'
import { Panel, MetricCard } from '../components/ui/Display'
import { Tooltip } from '../components/ui/Overlays'
import { Coverage } from '../components/charts/Coverage'
import { Comparison } from '../components/charts/Comparison'
import { SensorMap } from '../components/maps/SensorMap'
import './overview.css'

export default function Overview() {
  const [index, setIndex] = useState(1)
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
      <span className="technical">METR-LA · 5–30 min</span>
    </section>
    <Panel className="summary" aria-label="Validation metrics" aria-live="polite">
      {values.map(({ icon: Icon, ...metric }) => <div key={metric.label}>
        <Icon size={19} aria-hidden /><MetricCard {...metric} />
      </div>)}
    </Panel>
    <div className="dashboard">
      <SensorMap preset={index} />
      <Coverage enabled={enabled} index={index} change={setIndex} />
      <Comparison metrics={preset.metrics} />
    </div>
    <footer>Saved validation results · Simulated input masks · Seed 42 · No live camera data</footer>
  </div>
}