import type { Layer, Site } from './mapTypes'

export function MapLegend({ layer, sites, displayed }: { layer: Layer; sites: Site[]; displayed: number }) {
  const enabled = sites.filter(site => site.enabled).length
  return <div className="map-legend">
    {layer === 'availability' ? <>
      <span><i />{enabled} enabled</span>
      <span><i className="ring" />{sites.length - enabled} hidden</span>
    </> : <span>{layer === 'congestion' ? 'Low · Medium · Severe · Unknown' : 'Candidate · Selected · Unselected'}</span>}
    <span title="Availability is configured. Actual observations may be missing.">{displayed === sites.length ? 'Configured inputs' : displayed + ' shown'}</span>
  </div>
}

export function Attribution() {
  return <div className="geo-credit">
    <a href="https://openfreemap.org/" target="_blank" rel="noreferrer">OpenFreeMap</a>{' '}
    <a href="https://openmaptiles.org/" target="_blank" rel="noreferrer">© OpenMapTiles</a>{' '}
    Data from <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a>
  </div>
}