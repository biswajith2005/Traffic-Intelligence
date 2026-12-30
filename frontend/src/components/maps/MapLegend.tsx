import type { Layer, Site } from './mapTypes'
import { hasInput } from './mapTypes'

export function MapLegend({ layer, sites, displayed }: { layer: Layer; sites: Site[]; displayed: number }) {
  const enabled = sites.filter(s => layer === 'placement' ? s.enabled : hasInput(s)).length
  const replay = !!sites[0]?.observation
  const prediction = sites[0]?.prediction
  return <div className="map-legend">
    {layer === 'availability' ? <>
      <span><i />{enabled} {replay ? 'observed' : 'enabled'}</span>
      <span><i className="ring" />{sites.length - enabled} {replay ? 'unavailable' : 'hidden'}</span>
    </> : layer === 'congestion' ? <>
      <span><i style={{ background: 'var(--color-low)' }} />Low</span>
      <span><i style={{ background: 'var(--color-medium)' }} />Medium</span>
      <span><i style={{ background: 'var(--color-severe)' }} />High · arc shows share</span>
      {prediction && <span>+{prediction.step.horizon_minutes} min · {prediction.fallback ? 'Historical Average' : 'Forecast'}</span>}
    </> : <>
      <span><i style={{borderRadius: 2}} />{enabled} selected</span>
      <span><i className="ring" />{sites.length - enabled} unselected</span>
      <span>Arc shows selected share</span>
    </>}
    <span title={replay ? 'Genuine readings at the selected time' : 'Availability is configured. Actual observations may be missing.'}>
      {displayed !== sites.length ? displayed + ' shown' : replay ? 'Validation data' : 'Configured inputs'}
    </span>
  </div>
}

export function Attribution() {
  return <div className="geo-credit">
    <a href="https://openfreemap.org/" target="_blank" rel="noreferrer">OpenFreeMap</a>{' '}
    <a href="https://openmaptiles.org/" target="_blank" rel="noreferrer">© OpenMapTiles</a>{' '}
    Data from <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a>
  </div>
}
