import { Expand, Layers, LocateFixed, Minus, Plus, RotateCcw, Search, Shrink, X } from 'lucide-react'
import { IconButton } from '../ui/Controls'
import { duration } from './mapConfig'
import type { Map as MapLibreMap } from 'maplibre-gl'
import type { Filters, Layer, Site } from './mapTypes'

interface Actions {
  expanded: boolean
  expand: () => void
  browse: () => void
  layers: () => void
}

export function MapControls({ expanded, expand, browse, layers }: Actions) {
  return <div className="map-actions">
    <IconButton label="Browse sensors" title="Search sensor IDs" onClick={browse}><Search /></IconButton>
    <IconButton label="Map layers" title="Map layers" onClick={layers}><Layers /></IconButton>
    <IconButton label={expanded ? 'Exit fullscreen' : 'Fullscreen map'} title={expanded ? 'Exit fullscreen' : 'Fullscreen map'}
      onClick={expand}>{expanded ? <Shrink /> : <Expand />}</IconButton>
  </div>
}

export function ZoomControls({ map, fit, reset }: { map: MapLibreMap; fit: () => void; reset: () => void }) {
  return <div className="zoom-tools">
    <IconButton label="Zoom in" title="Zoom in" onClick={() => map.zoomIn({duration:duration(270)})}><Plus /></IconButton>
    <IconButton label="Zoom out" title="Zoom out" onClick={() => map.zoomOut({duration:duration(270)})}><Minus /></IconButton>
    <IconButton label="Fit network" title="Fit network" onClick={fit}><LocateFixed /></IconButton>
    <IconButton label="Reset map" title="Reset view and filters" onClick={reset}><RotateCcw /></IconButton>
  </div>
}

interface Options {
  filters: Filters
  change: (f: Filters) => void
  layer: Layer
  setLayer: (l: Layer) => void
  sites: Site[]
  close: () => void
}

export function LayerMenu({ filters, change, layer, setLayer, sites, close }: Options) {
  const congestion = sites.some(s => s.congestion !== undefined)
  const placement = sites.some(s => s.placement !== undefined)
  const replay = !!sites[0]?.observation
  return <section className="map-sheet layer-menu">
    <div className="row spread"><h3>Map layers</h3>
      <IconButton label="Close layers" onClick={close} autoFocus><X /></IconButton>
    </div>
    <label>Display
      <select value={layer} onChange={e => setLayer(e.target.value as Layer)}>
        <option value="availability">{replay ? 'Observation availability' : 'Configured availability'}</option>
        <option disabled={!congestion} value="congestion">{sites[0]?.prediction ? 'Forecast severity' : 'Congestion'}</option>
        <option disabled={!placement} value="placement">Placement</option>
      </select>
    </label>
    {([['enabled',layer === 'placement' ? 'Selected' : replay ? 'Observed' : 'Enabled inputs'],
      ['hidden',layer === 'placement' ? 'Unselected' : replay ? 'Unavailable' : 'Simulated unavailable'],
      ['savedOnly','Only bookmarks']] as const).map(([key,label]) =>
      <label key={key}><input type="checkbox" checked={filters[key]}
        onChange={e => change({ ...filters, [key]:e.target.checked })} />{label}</label>)}
    {!congestion && <p>Congestion · No sensor feed connected</p>}
    {!placement && <p>Placement · No plan connected</p>}
  </section>
}
