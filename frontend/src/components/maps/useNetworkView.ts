import { useEffect, useRef, useState } from 'react'
import type { Map as MapLibreMap, StyleSpecification } from 'maplibre-gl'
import { basemap, blankStyle, bounds, fit } from './mapConfig'
import type { Site, ViewStatus } from './mapTypes'

export function useNetworkView(sites: Site[]) {
  const container = useRef<HTMLDivElement>(null)
  const latest = useRef(sites)
  latest.current = sites
  const [map, setMap] = useState<MapLibreMap>()
  const [status, setStatus] = useState<ViewStatus>('loading')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let disposed = false
    let instance: MapLibreMap | undefined
    let resize: ResizeObserver | undefined
    let timeout: number
    let failed = false
    let ready = false
    const controller = new AbortController()

    function fallback() {
      if (disposed || failed) return
      failed = true
      clearTimeout(timeout)
      controller.abort()
      setStatus('tiles-unavailable')
      instance?.setStyle(blankStyle(), { diff: false })
    }

    async function mount() {
      const { Map } = await import('maplibre-gl')
      if (disposed || !container.current) return
      const view = new Map({
        container: container.current, style: blankStyle(), attributionControl: false,
        renderWorldCopies: false, minZoom: 6, maxZoom: 19, dragRotate: false,
        pitchWithRotate: false, maxPitch: 0, trackResize: false, fadeDuration: 0,
      })
      instance = view
      view.touchZoomRotate.disableRotation()
      view.getCanvas().setAttribute('aria-label', 'Sensor map. Use arrow keys to pan and plus or minus to zoom.')
      fit(view, latest.current, 0)
      setMap(view)
      resize = new ResizeObserver(() => {
        const previous = view.getBounds()
        const showingNetwork = bounds(latest.current).every(corner => previous.contains(corner))
        view.resize()
        if (showingNetwork) fit(view, latest.current, 0)
      })
      resize.observe(container.current)
      view.on('error', () => queueMicrotask(fallback))
      view.on('movestart', () => { view.getContainer().dataset.idle = 'false' })
      view.on('idle', () => {
        view.getContainer().dataset.idle = 'true'
        view.getContainer().dataset.zoom = String(view.getZoom())
      })
      timeout = window.setTimeout(fallback, 45000)
      try {
        const response = await fetch(basemap, { signal: controller.signal, credentials: 'omit' })
        if (!response.ok) throw new Error('Style unavailable')
        const style: StyleSpecification = await response.json()
        // Positron compares route number lengths on roads that sometimes lack a route number.
        for (const layer of style.layers) {
          if (layer.type === 'symbol' && layer.filter && /shield/.test(layer.id)) {
            layer.filter = ['all', ['has', 'ref_length'], layer.filter] as typeof layer.filter
          }
        }
        if (disposed || failed) return
        view.on('sourcedata', e => {
          if (e.tile?.state === 'loaded' && e.sourceId === 'openmaptiles') ready = true
        })
        view.on('idle', () => {
          if (failed || disposed || !ready) return
          clearTimeout(timeout)
          setStatus('ready')
        })
        view.setStyle(style, { diff: false })
      } catch { fallback() }
    }

    mount().catch(() => {
      if (!disposed) setStatus('unsupported')
    })
    return () => {
      disposed = true
      controller.abort()
      clearTimeout(timeout)
      resize?.disconnect()
      instance?.remove()
    }
  }, [attempt])

  function retry() {
    setMap(undefined)
    setStatus('loading')
    setAttempt(count => count + 1)
  }
  return { container, map, status, retry }
}
