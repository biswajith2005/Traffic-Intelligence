import { useLayoutEffect, useReducer } from 'react'
import { Bookmark } from 'lucide-react'
import type { Map as MapLibreMap } from 'maplibre-gl'
import { coordinates } from './mapConfig'
import type { Layer, Site } from './mapTypes'
import { hasInput, measurement } from './mapTypes'

interface Group { x: number; y: number; sites: Site[] }

// Cluster in projected pixels so overlapping sites remain a selectable group even at maximum zoom.
function groupSites(map: MapLibreMap, sites: Site[], selected?: string) {
  const groups: Group[] = []
  const radius = map.getZoom() < 12 ? 33 : 23
  for (const site of sites) {
    const { x, y } = map.project(coordinates(site))
    const near = groups.find(g => Math.hypot(x - g.x, y - g.y) < radius)
    if (!near) {
      groups.push({ x, y, sites: [site] })
      continue
    }
    near.sites.push(site)
    near.x += (x - near.x) / near.sites.length
    near.y += (y - near.y) / near.sites.length
  }
  // Moving centroids can converge. Merge any colliding labels before painting.
  for (let i = 0; i < groups.length; i++) {
    const a = groups[i]
    for (let j = i + 1; j < groups.length; j++) {
      const b = groups[j]
      const distance = Math.hypot(a.x - b.x, a.y - b.y)
      if (distance >= (a.sites.length > 1 || b.sites.length > 1 ? 33 : 22)) continue
      const weight = b.sites.length / (a.sites.length + b.sites.length)
      a.x += (b.x - a.x) * weight
      a.y += (b.y - a.y) * weight
      a.sites.push(...b.sites)
      groups.splice(j--, 1)
    }
  }
  return groups.map(group => {
    const active = group.sites.find(site => site.id === selected)
    if (active) {
      const { x, y } = map.project(coordinates(active))
      return { ...group, x, y }
    }
    return group
  })
}

interface Props {
  map: MapLibreMap
  sites: Site[]
  saved: string[]
  selected?: string
  layer: Layer
  onPick: (group: Site[]) => void
}

export function SensorLayers({ map, sites, saved, selected, layer, onPick }: Props) {
  const [, refresh] = useReducer(n => n + 1, 0)
  useLayoutEffect(() => {
    map.on('move', refresh)
    map.on('resize', refresh)
    return () => {
      map.off('move', refresh)
      map.off('resize', refresh)
    }
  }, [map])
  const groups = groupSites(map, sites, selected)
  return <div className="sensor-overlay">
    {groups.map(({x,y,sites: members}) => {
      const active = members.some(s => s.id === selected)
      const savedHere = members.some(s => saved.includes(s.id))
      const count = members.length
      const enabled = members.filter(s => layer === 'placement' ? s.enabled : hasInput(s)).length
      const site = members[0]
      const state = layer === 'congestion' ? site.congestion ?? 'Unknown' :
        layer === 'placement' ? site.placement ?? 'Unknown' : hasInput(site) ? 'Enabled' : 'Hidden'
      const risk = layer === 'congestion'
      const high = members.filter(s => s.congestion === 'Severe').length
      const label = count > 1 ? count + ' sensors · ' +
        (risk ? high + ' high' : enabled + (layer === 'placement' ? ' selected' : site.observation ? ' observed' : ' enabled'))
        : site.id + ' · ' + (layer === 'availability' && site.observation ? measurement(site) : state)
      return <button key={site.id} className="geo-point" tabIndex={-1} aria-label={label}
        data-count={count} data-enabled={enabled} data-ids={members.map(s => s.id).join(',')} data-selected={active}
        data-state={count === 1 ? state : 'Group'}
        style={{ left:x, top:y, '--share': ((risk ? high : enabled)/count)*360+'deg',
          '--cluster-color': risk ? 'var(--color-severe)' : 'var(--steel)' } as React.CSSProperties}
        onClick={() => onPick(members)}>
        <span>{count > 1 && count}</span>
        {savedHere && <Bookmark className="flag" size={15} fill="currentColor" />}
        <small>{label}</small>
      </button>
    })}
  </div>
}
