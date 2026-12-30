import { Aperture } from 'lucide-react'
import { locations, presets } from '../../data/validation.json'
import { SegmentedControl } from '../ui/Controls'

const choices = presets.map(p => p.pct + '%')
const ticks = Array.from({ length: 81 }, (_, i) => i)

export function Dial({ enabled, caption = 'enabled' }: { enabled: number; caption?: string }) {
  const share = enabled / locations.length
  return <div className="dial">
      <svg viewBox="0 0 300 155" aria-hidden>
        {ticks.map(i => <line key={i} x1="150" y1="10" x2="150" y2="34"
          transform={`rotate(${i * 2.25 - 90} 150 150)`}
          strokeWidth="3.3" stroke={i < share * ticks.length ? '#f7f6ef' : '#65686e'} />)}
        <path d="M41 150 A109 109 0 0 1 259 150" stroke="#868b93" fill="none" />
        <circle cx={150 - 109 * Math.cos(share * Math.PI)} cy={150 - 109 * Math.sin(share * Math.PI)}
          r="5" fill="#e6edff" stroke="#242528" strokeWidth="2" />
      </svg>
      <div aria-live="polite"><strong>{(100 * share).toFixed(1)}<small>%</small></strong>
        <span>{enabled} of {locations.length} {caption}</span>
      </div>
    </div>
}

export function Coverage({ enabled, index, change }: { enabled: number; index: number; change: (i: number) => void }) {
  return <section className="dial-pane">
    <div className="row spread"><h2>Sensor coverage</h2><Aperture size={21} aria-hidden /></div>
    <Dial enabled={enabled} />
    <div className="scenario">
      <div className="row spread"><span>Simulated outage</span><code>{locations.length - enabled} hidden</code></div>
      <SegmentedControl label="Simulated outage" options={choices} value={choices[index]}
        onChange={value => change(choices.indexOf(value))} />
    </div>
  </section>
}
