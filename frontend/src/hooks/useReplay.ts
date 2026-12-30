import { useEffect, useState, type RefObject } from 'react'
import { useOutletContext } from 'react-router'
import { loadForecast } from '../services/forecast'
import type { ForecastResponse } from '../types/forecast'
import { loadFrame, loadReplay } from '../services/replay'
import type { ReplayFrame } from '../types/api'
import type { PlacementPlan } from '../services/placement'
import type { Experiment } from '../services/robustness'

export function usePosition() {
  return useOutletContext<RefObject<{
    index: number; sensor: number; lead: number; plan?: PlacementPlan
    lab?: {id: string; experiment: Experiment}
  }>>()
}

export function useReplay(requireForecast = false) {
  const position = usePosition()
  const [forecast, setForecast] = useState<ForecastResponse>()
  const [catalog, setCatalog] = useState<Awaited<ReturnType<typeof loadReplay>>>()
  const [frame, setFrame] = useState<ReplayFrame>()
  const [index, setIndex] = useState(() => position.current.index)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [failed, setFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const last = (catalog?.metadata.window_count ?? 1) - 1
  const pending = index !== frame?.window_index

  useEffect(() => {
    if (!pending) return
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10000)])
    async function fetchFrame() {
      try {
        const source = catalog ?? await loadReplay(signal)
        const plan = position.current.plan
        const result = await loadFrame(source.metadata, index, signal, plan)
        const prediction = await loadForecast(result, signal, plan).catch(error => {
          if (requireForecast) throw error
          return undefined
        })
        if (controller.signal.aborted) return
        position.current.index = index
        setForecast(prediction)
        setCatalog(source)
        setFrame(result)
        if (index === source.metadata.window_count - 1) setPlaying(false)
      } catch {
        if (!controller.signal.aborted) {
          setPlaying(false)
          setFailed(true)
        }
      }
    }
    const timer = window.setTimeout(fetchFrame, catalog && !playing ? 90 : 0)
    return () => { clearTimeout(timer); controller.abort() }
  }, [index, attempt, catalog, pending, playing, position, requireForecast])

  useEffect(() => {
    if (!playing || pending || index >= last) return
    const timer = window.setTimeout(() => setIndex(index + 1), 1000 / speed)
    return () => clearTimeout(timer)
  }, [index, last, playing, pending, speed])

  function seek(target: number) {
    setPlaying(false)
    setFailed(false)
    setIndex(Math.max(0, Math.min(last, target)))
  }

  function toggle() {
    if (playing && frame) seek(frame.window_index)
    else setPlaying(true)
  }

  function retry() {
    setFailed(false)
    setAttempt(n => n + 1)
  }

  return { catalog, frame, forecast, position, index, last, playing, speed, pending, failed,
    seek, toggle, setSpeed, retry, reset: () => { seek(0); setSpeed(1) } }
}
