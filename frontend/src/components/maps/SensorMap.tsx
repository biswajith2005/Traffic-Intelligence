import { useState } from 'react'
import { List, Map, MapPin } from 'lucide-react'
import { locations } from '../../data/validation.json'
import { BookmarkButton, IconButton } from '../ui/Controls'
import { Tooltip } from '../ui/Overlays'

const sites = locations.map(site => ({
  ...site, x: 50 + (site.lon + 118.5368) * 1978, y: 32 + (34.22164 - site.lat) * 1880,
}))

function Diagram({ selected, preset, choose }: { selected: number; preset: number; choose: (i: number) => void }) {
  const center = sites[selected]
  return <div className="diagram">
    <svg viewBox="0 0 800 400" preserveAspectRatio="none" aria-hidden>
      {sites.map((site,i) => <g key={site.id} transform={`translate(${site.x},${site.y})`}
        onClick={() => choose(i)} className="sensor">
        <title>{site.id}</title>
        <circle r="9" fill="transparent" />
        <circle r="4.6" className={site.visible[preset] ? 'visible-dot' : 'hidden-dot'} />
      </g>)}
    </svg>
    <div className={center.y < 75 ? 'pin lower' : 'pin'} style={{ left: center.x / 8 + '%', top: center.y / 4 + '%' }}>
      <MapPin size={18} />
    </div>
  </div>
}

export function SensorMap({ preset }: { preset: number }) {
  const [selected, choose] = useState(0)
  const [list, showList] = useState(false)
  const [query, filter] = useState('')
  const [saved, save] = useState<number[]>([])
  const current = sites[selected]
  const match = sites.map((_,i) => i).filter(i => sites[i].id.includes(query.trim()))
    .sort((a,b) => Number(saved.includes(b)) - Number(saved.includes(a)))
  const label = list ? 'Show sensor map' : 'Browse sensors'
  return <section className="atlas">
    <div className="row spread">
      <div><h2>Sensor network</h2><p className="technical">Los Angeles · Schematic</p></div>
      <div className="row map-actions">
        <span><i />Visible</span><span><i />Hidden</span>
        <Tooltip text={label}><IconButton label={label} onClick={() => showList(!list)}>
          {list ? <Map /> : <List />}
        </IconButton></Tooltip>
      </div>
    </div>
    {list ? <div className="sensor-list">
      <input type="search" placeholder="Find sensor ID" aria-label="Find sensor ID" value={query}
        onChange={e => filter(e.target.value)} />
      <div>{match.map(i => <button key={i} onClick={() => {choose(i); showList(false); filter('')}}>
        <code>{sites[i].id}</code>{saved.includes(i) && <span>Saved</span>}
        <span>{sites[i].visible[preset] ? 'Visible' : 'Hidden'}</span>
      </button>)}{!match.length && <p>No matching sensors</p>}</div>
    </div> : <div className="map-body">
      <Diagram selected={selected} preset={preset} choose={choose} />
      <div className="inspect">
        <div aria-live="polite"><code>{current.id}</code><small>{current.visible[preset] ? 'Visible' : 'Hidden'}</small></div>
        <BookmarkButton label={'Bookmark sensor ' + current.id} value={saved.includes(selected)}
          onChange={checked => save(checked ? [...saved,selected] : saved.filter(i => i !== selected))} />
      </div>
    </div>}
  </section>
}