import type { Map as MapLibreMap, StyleSpecification } from 'maplibre-gl'
import type { Coordinates, Site } from './mapTypes'

export const basemap = 'https://tiles.openfreemap.org/styles/positron'
export const blankStyle = (): StyleSpecification => ({
  version: 8, sources: {}, layers: [
    { id: 'canvas', type: 'background', paint: { 'background-color': '#e4e6e5' } },
  ],
})

export function coordinates({ lon, lat }: Site): Coordinates {
  return [lon, lat]
}

export function bounds(sites: Site[]): [Coordinates, Coordinates] {
  const x = sites.map(site => site.lon)
  const y = sites.map(site => site.lat)
  return [[Math.min(...x), Math.min(...y)], [Math.max(...x), Math.max(...y)]]
}

export function duration(ms: number) {
  return matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : ms
}

export function fit(map: MapLibreMap, sites: Site[], ms = 480) {
  if (!sites.length) return
  map.fitBounds(bounds(sites), {
    padding: { left: 32, top: 34, bottom: 45, right: 65 },
    duration: duration(ms), maxZoom: 17, linear: true,
  })
}

export function focusSite(map: MapLibreMap, site: Site) {
  const { clientWidth, clientHeight } = map.getContainer()
  const mobile = clientWidth < 540
  const ms = duration(740)
  const offset: [number, number] = mobile ? [-18, -Math.min(clientHeight * .31, 112)] : [96, 0]
  if (!ms) {
    // MapLibre's reduced-motion flyTo drops the offset when it jumps.
    map.jumpTo({ center: coordinates(site), zoom: Math.max(16.5, map.getZoom()) })
    map.panBy([-offset[0], -offset[1]], { duration: 0 })
    return
  }
  map.flyTo({
    center: coordinates(site), zoom: Math.max(16.5, map.getZoom()),
    offset, duration: ms,
  })
}

export function readBookmarks(key: string): string[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(key) ?? '[]')
    if (Array.isArray(stored)) return stored.filter(id => typeof id === 'string')
  } catch { /* Storage may be disabled. */ }
  return []
}