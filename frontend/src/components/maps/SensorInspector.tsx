import { X } from 'lucide-react'
import { BookmarkButton, IconButton } from '../ui/Controls'
import type { Site } from './mapTypes'

interface Props {
  site: Site
  saved: boolean
  onSave: (saved: boolean) => void
  close: () => void
}

export function SensorInspector({ site, saved, onSave, close }: Props) {
  return <section className="map-sheet inspector" aria-label="Sensor inspection">
    <div className="inspector-head">
      <h3>Sensor <code>{site.id}</code></h3>
      <BookmarkButton label={'Bookmark sensor ' + site.id} value={saved} onChange={onSave} />
      <IconButton label="Close inspection" onClick={close} autoFocus><X /></IconButton>
    </div>
    <p>METR-LA · Simulated camera candidate</p>
    <dl>
      <dt>Latitude</dt><dd>{site.lat.toFixed(5)}°</dd>
      <dt>Longitude</dt><dd>{site.lon.toFixed(5)}°</dd>
      <dt>Configured input</dt><dd>{site.enabled ? 'Enabled' : 'Hidden'}</dd>
      <dt>Measurement</dt><dd>Unavailable</dd>
      <dt>Forecast</dt><dd>Unavailable</dd>
      <dt>Severity</dt><dd>{site.congestion ?? 'Unknown'}</dd>
    </dl>
  </section>
}