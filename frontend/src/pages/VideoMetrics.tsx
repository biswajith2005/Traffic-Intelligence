import { Panel } from '../components/ui/Display'
import type { CameraObservation } from '../services/vision'

const decimal = (n: number | null, unit: string) => n === null ? 'Unavailable' : n.toFixed(2) + ' ' + unit

export function VideoMetrics({ observation: o }: { observation: CameraObservation }) {
  const counts = Object.values(o.congestion_frames)
  const level = counts.filter(n => n === Math.max(...counts)).length > 1 ? 'Tie' : o.heuristic_congestion
  return <Panel className="video-metrics">
    <div className="row spread">
      <h2>{o.provenance === 'recorded' ? 'Recorded window' : 'Processed clip'}</h2>
      <code>{o.frames.toLocaleString('en-US')} frames</code>
    </div>
    <p>{o.start_seconds.toFixed(2)} – {o.end_seconds.toFixed(2)} s · Original video clock</p>
    <div className="video-totals">
      <div>Line crossings<strong>{o.total_crossings}</strong></div>
      <div>Mean vehicles / frame<strong>{o.mean_vehicles.toFixed(2)}</strong></div>
    </div>
    <h3>Crossings by vehicle class</h3>
    {Object.entries(o.crossings).map(([label, count]) => <div key={label} className="vision-bar">
      <span>{label}</span><div><i style={{width: 100 * count / Math.max(1,o.total_crossings) + '%'}} /></div>
      <code>{count}</code></div>)}
    <dl>
      <dt>Peak vehicles / frame</dt><dd>{o.peak_vehicles}</dd>
      <dt>Estimated occupancy</dt><dd>{decimal(o.occupancy_estimate_pct, '%')}</dd>
      <dt>Mean image speed</dt><dd>{decimal(o.mean_speed_px_s, 'px/s')}</dd>
      <dt>Median image speed</dt><dd>{decimal(o.median_speed_px_s, 'px/s')}</dd>
      <dt>Speed samples</dt><dd>{o.speed_samples.toLocaleString('en-US')}</dd>
      <dt>Queue observations</dt><dd>{o.queue_observations ?? 'Unavailable'}</dd>
      <dt>Peak queue estimate</dt><dd>{o.max_queue_vehicles === null ? 'Unavailable' :
        o.max_queue_vehicles + ' veh · ' + decimal(o.max_queue_pixels, 'px')}</dd>
    </dl>
    <p>Speed is image displacement in pixels per second{o.motion_compensated ? ' with approximate camera-motion correction' : ' without motion correction'}. No physical speed calibration.</p>
    <div className="row spread"><h3>Congestion heuristic</h3><strong>{level}</strong></div>
    <div className="vision-levels">{Object.entries(o.congestion_frames).map(([k,v]) =>
      <i key={k} data-level={k} style={{flexGrow:v}} />)}</div>
    <div className="row spread">{Object.entries(o.congestion_frames).map(([k,v]) =>
      <small key={k}>{k} · {v}</small>)}</div>
    <p>Frame counts use relative occupancy thresholds within the recording or processed clip. These labels are independent of METR-LA severity.</p>
  </Panel>
}
