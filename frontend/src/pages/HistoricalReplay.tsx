import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react'
import { NetworkMap } from '../components/maps/NetworkMap'
import { IconButton } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { ErrorState, LoadingState } from '../components/ui/States'
import { useReplay } from '../hooks/useReplay'
import './replay.css'

function formatTime(stamp: string) {
  return stamp.slice(0, 16).replace('T', ' ')
}

export function HistoricalReplay() {
  const { catalog, frame, index, last, pending, failed, playing, speed,
    seek, toggle, setSpeed, retry, reset } = useReplay()
  if (!catalog || !frame) return <Panel>
    {failed ? <ErrorState message="Historical replay unavailable." retry={retry} /> :
      <LoadingState message="Loading historical METR-LA observations…" />}
  </Panel>

  const { metadata, sensors } = catalog
  const t = metadata.history_steps - 1
  const sites = sensors.map(({ sensor_id, latitude, longitude }, i) => ({
    id: sensor_id, lat: latitude, lon: longitude, enabled: true,
    observation: { timestamp: frame.origin, mph: frame.observation_mask[t][i] ? frame.speeds_mph[t][i] : null },
  }))
  const controls = <div className="replay-controls" role="group" aria-label="Replay controls">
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

  return <div className="replay">
    <NetworkMap sites={sites} toolbar={controls} />
    <p>Historical validation measurements in mph · No live feed · At 1×, playback waits one second between frames.</p>
  </div>
}
