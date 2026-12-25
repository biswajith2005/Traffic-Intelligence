import { useState } from 'react'
import { ArrowRight, Layers, RotateCcw } from 'lucide-react'
import { Button, IconButton, Toggle, SegmentedControl, Slider, BookmarkButton, DecorativeTile } from '../components/ui/Controls'
import { Tooltip, DropdownMenu, SearchField } from '../components/ui/Overlays'
import { Skeleton, ProgressButton, HoldToConfirm } from '../components/ui/Feedback'
import { EmptyState, ErrorState, LoadingState } from '../components/ui/States'
import { StatusBadge, DataProvenanceBadge, SeverityIndicator, Panel, MetricCard, SectionHeader, DataTable } from '../components/ui/Display'
import './gallery.css'

const palette = ['canvas','panel','raised','line','ink','muted','accent','forecast','low','medium','severe']
const modes = ['observed','estimated','historical replay','simulated','unavailable','placeholder'] as const
const levels = ['Low','Medium','Severe'] as const
const rows = ['A','B'].map(id => ({ id: 'DEMO–' + id, value: '—' }))

function ActionSamples() {
  const [progress, setProgress] = useState<'idle' | 'working' | 'success' | 'failure'>('idle')
  const [percent, setPercent] = useState(0)
  const [done, setDone] = useState(false)
  const [choice, setChoice] = useState('Default')
  const [pressed, setPressed] = useState(false)
  const [error, setError] = useState(true)
  const items = ['Default','Compact','Wide'].map(label => ({ label, action: () => setChoice(label) }))
  return <Panel className="samples">
    <div><h3>Pointer & press</h3><div className="row">
      <Button primary magnetic onClick={() => setPressed(!pressed)}>{pressed ? 'Selected' : 'Select sample'}<ArrowRight size={16}/></Button>
      <Button disabled>Disabled</Button>
      <Tooltip text="Reset sample"><IconButton label="Reset sample" onClick={() => setPressed(false)}><RotateCcw /></IconButton></Tooltip>
    </div>
    <DecorativeTile><Layers /> Move across this surface</DecorativeTile></div>
    <div><h3>Confirmation</h3>
      <HoldToConfirm label="Hold to clear sample" onConfirm={() => setDone(true)} />
      <p role="status">{done ? 'Sample cleared.' : 'Release to cancel. Keyboard users can press Enter twice or Escape to cancel.'}</p>
      {done && <Button onClick={() => setDone(false)}>Reset</Button>}
    </div>
    <div><h3>Menu & search</h3><div className="row">
      <DropdownMenu label="Sample size" items={items} />
      <SearchField items={items} label="Search sizes" />
    </div><p aria-live="polite">Selected size · {choice}</p></div>
    <div><h3>Processing</h3>
      <div className="row"><ProgressButton label="Start demo" state={progress}
        percent={percent || undefined} onStart={() => setProgress(progress === 'success' ? 'idle' : 'working')} />
        <Button onClick={() => setProgress('failure')}>Show failure</Button>
        <Button onClick={() => setProgress('success')}>Show success</Button>
      </div>
      <Slider label="Demo progress" value={percent} min={0} max={100}
        onChange={value => { setPercent(value); setProgress('working') }} />
      <p>Manual fixture. Zero displays indeterminate progress.</p>
    </div>
    <div><h3>Empty & loading</h3><EmptyState message="Choose a source to begin." /><LoadingState /></div>
    <div><h3>Error & recovery</h3>
      {error ? <ErrorState message="Sample could not load." retry={() => setError(false)} />
        : <Button onClick={() => setError(true)}>Show error</Button>}
    </div>
  </Panel>
}

export default function DesignSystem() {
  const [loading, setLoading] = useState(false)
  const [saved, setSaved] = useState(false)
  const [horizon, setHorizon] = useState('15 min')
  return <div className="gallery">
    <div className="intro"><div className="eyebrow">Development only</div>
      <h2>Interface library</h2>
      <p>Demonstration fixtures only. No measurements, forecasts or live feeds.</p>
    </div>
    <Panel className="specimen">
      <SectionHeader title="Forecast inspector" note="Sample layout">
        <SegmentedControl label="Horizon" options={['5 min','15 min','30 min']} value={horizon} onChange={setHorizon} />
      </SectionHeader>
      <div className="metrics">
        <MetricCard label="Forecast horizon" value={horizon.split(' ')[0]} unit="min" />
        <MetricCard label="Speed estimate" value="—" unit="mph" />
        <MetricCard label="Time to recovery" value="—" unit="min" />
      </div>
      <Skeleton loading={loading}>
        <DataTable caption="Fixture locations" rows={rows} rowKey={r => r.id} columns={[
          { label: 'Sensor', cell: r => <code>{r.id}</code> },
          { label: 'Source', cell: () => <DataProvenanceBadge mode="placeholder" /> },
          { label: 'Speed', cell: r => r.value },
        ]} />
      </Skeleton>
      <div className="row spread"><Toggle label="Loading preview" value={loading} onChange={setLoading} />
        <div className="row"><span>{saved ? 'Saved' : 'Bookmark sample'}</span>
          <BookmarkButton label="Bookmark sample" value={saved} onChange={setSaved} /></div>
      </div>
    </Panel>
    <SectionHeader title="Interactions" note="Try the controls with a pointer or keyboard." />
    <ActionSamples />
    <SectionHeader title="Data language" />
    <Panel className="language">
      <h3>Provenance</h3><div className="row">{modes.map(m => <DataProvenanceBadge key={m} mode={m} />)}</div>
      <h3>Congestion scale</h3><div className="row">{levels.map(level => <SeverityIndicator key={level} level={level} />)}</div>
      <h3>Interface status</h3><div><StatusBadge>Demo only</StatusBadge></div>
    </Panel>
    <SectionHeader title="Foundations" />
    <Panel className="foundations">
      <h3>Material palette</h3>
      <div className="palette">{palette.map(key => <div key={key}>
        <i style={{ background: 'var(--color-' + key + ')' }} />{key}
      </div>)}</div>
      <h3>Typography</h3>
      <div className="display">Manrope</div><h2>Section heading</h2><p>Body text and annotations</p>
      <code>IBM Plex Mono · 0123456789</code>
      <h3>Spacing & corners</h3>
      <div className="row">{[4,8,12,16,24].map(n => <div key={n} className="geometry" style={{ borderRadius:n }}>
        <i style={{ width:n }} />{n}px</div>)}</div>
    </Panel>
  </div>
}