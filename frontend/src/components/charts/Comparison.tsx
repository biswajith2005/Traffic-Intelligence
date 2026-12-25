import { useState } from 'react'
import { Check } from 'lucide-react'
import type { presets } from '../../data/validation.json'
import { Panel } from '../ui/Display'
import { SegmentedControl } from '../ui/Controls'

type Metrics = typeof presets[number]['metrics']
const labels: Record<string,string> = { Historical: 'Historical average', Control: 'Original attention', Dropout: 'Dropout attention' }
const horizons = [5, 10, 15, 20, 25, 30]

export function Comparison({ metrics }: { metrics: Metrics }) {
  const [metric, setMetric] = useState<'MAE' | 'RMSE'>('MAE')
  const [minute, setMinute] = useState<number | null>(null)
  const [muted, setMuted] = useState<string[]>([])
  const lines = [...metrics].reverse().map(row => ({
    key: row.model, series: metric === 'MAE' ? row.maeSeries : row.rmseSeries,
    aggregate: metric === 'MAE' ? row.mae : row.rmse,
  }))
  const all = lines.flatMap(l => l.series)
  const floor = Math.floor(Math.min(...all))
  const step = Math.max(.25, Math.ceil((Math.max(...all) - floor)) / 4)
  const x = (i: number) => i * 20
  const y = (n: number) => (1 - (n - floor) / (step * 4)) * 100
  return <>
    <Panel className="chart-pane">
      <div className="row spread">
        <h2>Forecast error</h2>
        <SegmentedControl label="Error metric" options={['MAE', 'RMSE'] as const} value={metric} onChange={setMetric} />
      </div>
      <div className="plot" role="group" aria-label={metric + ' in mph. Choose a horizon to inspect values.'}>
        {[0,1,2,3,4].map(i => <div key={i} className="grid-line" style={{bottom: i * 25 + '%'}}>
          <span>{Number((floor + step * i).toFixed(2))}</span>
        </div>)}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden>
          <defs><linearGradient id="wash" x1="0" x2="0" y1="0" y2="1">
            <stop stopColor="#607e9b" stopOpacity=".26" /><stop offset="1" stopColor="#607e9b" stopOpacity=".015" />
          </linearGradient></defs>
          {[...lines].reverse().map(({key,series}) => {
            const points = series.map((v,i) => x(i) + ',' + y(v)).join(' ')
            return muted.includes(key) ? null : <g key={key} data-model={key}>
              {key === 'Dropout' && <polygon points={`0,100 ${points} 100,100`} fill="url(#wash)" />}
              <polyline points={points} fill="none" stroke="currentColor" vectorEffect="non-scaling-stroke" />
            </g>
          })}
        </svg>
        {horizons.map((time,i) => <button key={time} aria-pressed={minute===i}
          style={{ left:x(i)+'%' }} onClick={() => setMinute(minute === i ? null : i)}
          aria-label={`Inspect ${time} minutes`}>
          {lines.map(({key,series}) => !muted.includes(key) &&
            <i key={key} data-model={key} style={{top:y(series[i])+'%'}} />)}
          <span>{time}m</span>
        </button>)}
      </div>
    </Panel>
    <Panel className="comparison">
      <h2>Model comparison</h2>
      <p>{metric} · {minute === null ? 'All horizons' : horizons[minute] + ' min'} · mph</p>
      <div className="model-list" aria-live="polite">
        {lines.map(({key,series,aggregate}) => {
          const on = !muted.includes(key)
          return <button key={key} aria-pressed={on} data-model={key}
            disabled={on && muted.length===2}
            onClick={() => setMuted(on ? [...muted,key] : muted.filter(k => k!==key))}>
            <span>{on && <Check size={13}/>}</span>{labels[key]}
            <code>{(minute === null ? aggregate : series[minute]).toFixed(2)}</code>
          </button>
        })}
      </div>
      <button className="reset-chart" disabled={minute===null && !muted.length}
        onClick={() => {setMinute(null); setMuted([])}}>Reset chart</button>
    </Panel>
  </>
}