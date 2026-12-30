import { useEffect, useRef, useState, type ReactNode } from 'react'
import 'maplibre-gl/dist/maplibre-gl.css'
import './network.css'
import { LayerMenu, MapControls, ZoomControls } from './MapControls'
import { Attribution, MapLegend } from './MapLegend'
import { SensorInspector } from './SensorInspector'
import { SensorLayers } from './SensorLayers'
import { SensorSearch } from './SensorSearch'
import { fit, focusSite, readBookmarks } from './mapConfig'
import { useNetworkView } from './useNetworkView'
import type { Filters, Layer, Site } from './mapTypes'
import { hasInput } from './mapTypes'

const bookmarkKey = 'traffic.metr-la.bookmarks'
const initial: Filters = { enabled:true, hidden:true, savedOnly:false }

interface Props {
  sites: Site[]
  toolbar?: ReactNode
  onInspect?: (id: string) => void
  activeId?: string
  historical?: boolean
}

export function NetworkMap({ sites, toolbar, onInspect, activeId, historical }: Props) {
  const host = useRef<HTMLElement>(null)
  const { container, map, status, retry } = useNetworkView(sites)
  const [panel, setPanel] = useState<'search' | 'layers' | 'inspect'>()
  const [selected, select] = useState<string>()
  const [nearby, setNearby] = useState<string[]>([])
  const [saved, save] = useState(() => readBookmarks(bookmarkKey))
  const [temporary, setTemporary] = useState(false)
  const [expanded, expand] = useState(false)
  const [filters, change] = useState(initial)
  const planning = !!sites[0]?.placement && !sites[0].observation
  const defaultLayer = planning ? 'placement' : activeId && !historical ? 'congestion' : 'availability'
  const [layer, setLayer] = useState<Layer>(defaultLayer)
  const current = sites.find(s => s.id === selected)
  const shown = sites.filter(s => ((layer === 'placement' ? s.enabled : hasInput(s)) ? filters.enabled : filters.hidden) &&
    (!filters.savedOnly || saved.includes(s.id)))
  const offline = status === 'unsupported' || status === 'tiles-unavailable'

  function bookmark(id: string, value: boolean) {
    if (!value && filters.savedOnly) change({ ...filters, savedOnly:false })
    const next = value ? [...saved,id] : saved.filter(key => key !== id)
    save(next)
    try { localStorage.setItem(bookmarkKey, JSON.stringify(next)) }
    catch { setTemporary(true) }
  }

  function close() {
    setPanel(undefined)
    select(undefined)
    host.current?.querySelector<HTMLButtonElement>(panel === 'layers' ?
      '[aria-label="Map layers"]' : '[aria-label="Browse sensors"]')?.focus({ preventScroll:true })
  }

  function showSensor(site: Site) {
    select(site.id)
    onInspect?.(site.id)
    setPanel('inspect')
    if (!shown.includes(site)) change(initial)
    if (map) focusSite(map, site)
  }

  const previousId = useRef(activeId)
  useEffect(() => {
    if (activeId === previousId.current) return
    previousId.current = activeId
    if (!activeId || activeId === selected) return
    const site = sites.find(s => s.id === activeId)
    if (!site) return
    select(undefined)
    setPanel(undefined)
    if (!shown.includes(site)) change(initial)
    if (map) focusSite(map, site)
  }, [activeId, selected, map, sites, shown])

  function pick(group: Site[]) {
    if (!map) return
    if (group.length === 1) return showSensor(group[0])
    if (map.getZoom() >= 16) {
      setNearby(group.map(site => site.id))
      setPanel('search')
    } else {
      select(undefined)
      setPanel(undefined)
      fit(map, group)
    }
  }

  function reset(clear = false) {
    setPanel(undefined)
    select(undefined)
    if (clear) { change(initial); setLayer(defaultLayer) }
    if (map) fit(map, sites)
  }

  function toggleFullscreen() {
    expand(!expanded)
    if (map) requestAnimationFrame(() => {
      map.resize()
      if (current) focusSite(map, current)
      else fit(map, sites, 0)
    })
  }

  useEffect(() => {
    if (!map || !current || panel !== 'inspect') return
    let narrow = map.getContainer().clientWidth < 540
    function reposition() {
      if (!map || !current) return
      const next = map.getContainer().clientWidth < 540
      if (next !== narrow) {
        narrow = next
        focusSite(map, current)
      }
    }
    map.on('resize', reposition)
    return () => { map.off('resize', reposition) }
  }, [map, current, panel])

  useEffect(() => {
    if (!expanded) return
    const root = host.current!
    const siblings: HTMLElement[] = []
    for (let node: HTMLElement | null = root; node?.parentElement && node !== document.body; node = node.parentElement) {
      for (const sibling of node.parentElement.children) {
        if (sibling instanceof HTMLElement && sibling !== node && !sibling.inert) {
          sibling.inert = true
          siblings.push(sibling)
        }
      }
    }
    root.querySelector<HTMLButtonElement>('[aria-label="Exit fullscreen"]')?.focus()
    return () => { siblings.forEach(sibling => { sibling.inert = false }) }
  }, [expanded])

  return <section className="atlas" ref={host} data-expanded={expanded} data-status={status}
    role={expanded ? 'dialog' : 'region'} aria-modal={expanded || undefined} aria-label="Geographic sensor network"
    onKeyDown={e => {
      if (e.key !== 'Escape') return
      if (panel) close()
      else if (expanded) toggleFullscreen()
    }}>
    <div className="atlas-top">
      <div><h2>{planning ? 'Candidate map' : activeId && !historical ? 'Forecast map' : sites[0]?.observation ? 'Historical replay' : 'Sensor network'}</h2>
        <p>METR-LA · {sites.length} traffic sensors</p></div>
      <MapControls expanded={expanded} expand={toggleFullscreen}
        browse={() => { setNearby([]); setPanel('search') }}
        layers={() => { select(undefined); setPanel('layers') }} />
    </div>
    {toolbar}
    <div className="viewport" data-panel={panel}>
      <div className="map-host" ref={container} />
      {map && <>
        <SensorLayers map={map} sites={shown} saved={saved} selected={selected ?? activeId} layer={layer} onPick={pick} />
        <ZoomControls map={map} fit={() => reset()} reset={() => reset(true)} />
      </>}
      {!panel && status === 'loading' && <span className="map-notice" role="status">Loading basemap…</span>}
      {!panel && offline && <div role="status" className="map-notice">
        {map ? 'Basemap unavailable · Coordinates only' : 'Map unavailable · Browse sensors by ID'}
        <button onClick={retry}>Retry</button>
      </div>}
      {!panel && !offline && !shown.length && <button className="map-notice" onClick={() => reset(true)}>No matches · Clear filters</button>}
      {panel === 'layers' && <LayerMenu {...{ filters, change, layer, setLayer, sites, close }} />}
      {panel === 'search' && <SensorSearch nearby={!!nearby.length} close={close} saved={saved}
        sites={nearby.length ? sites.filter(s => nearby.includes(s.id)) : sites} onSelect={showSensor} />}
      {panel === 'inspect' && current && <SensorInspector site={current} saved={saved.includes(current.id)}
        onSave={value => bookmark(current.id,value)} close={close} />}
      <Attribution />
    </div>
    {offline && panel && <span role="status" className="offline-label">Basemap unavailable</span>}
    <MapLegend layer={layer} sites={sites} displayed={shown.length} />
    {temporary && <p role="status">Browser storage unavailable. Bookmarks are temporary.</p>}
  </section>
}
