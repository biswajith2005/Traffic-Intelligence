import { useEffect, useState } from 'react'
import { loadForecast } from '../services/forecast'
import type { ForecastResponse } from '../types/forecast'
import { loadFrame, loadReplay } from '../services/replay'
import type { ReplayFrame } from '../types/api'
import { availabilityAt, remember, usePosition } from './workspace'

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
  const failure = position.current.failure
  const first = failure?.start ?? 0
  const last = failure ? first + failure.bits.length - 12 : (catalog?.metadata.window_count ?? 1) - 1
  const pending = index !== frame?.window_index

  useEffect(() => {
    if (!pending) return
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10000)])
    async function fetchFrame() {
      try {
        const source = catalog ?? await loadReplay(signal)
        const plan = position.current.plan
        const mask = availabilityAt(index, failure)
        const result = await loadFrame(source.metadata, index, signal, plan, mask)
        const prediction = await loadForecast(result, signal, plan, mask).catch(error => {
          if (requireForecast) throw error
          return undefined
        })
        if (controller.signal.aborted) return
        remember(position, { index })
        setForecast(prediction)
        setCatalog(source)
        setFrame(result)
        if (index === (failure ? last : source.metadata.window_count - 1)) setPlaying(false)
      } catch {
        if (!controller.signal.aborted) {
          setPlaying(false)
          setFailed(true)
        }
      }
    }
    const timer = window.setTimeout(fetchFrame, catalog && !playing ? 90 : 0)
    return () => { clearTimeout(timer); controller.abort() }
  }, [index, attempt, catalog, pending, playing, position, requireForecast, failure, last])

  useEffect(() => {
    if (!playing || pending || index >= last) return
    const timer = window.setTimeout(() => setIndex(index + 1), 1000 / speed)
    return () => clearTimeout(timer)
  }, [index, last, playing, pending, speed])

  function seek(target: number) {
    setPlaying(false)
    setFailed(false)
    setIndex(Math.max(first, Math.min(last, target)))
  }

  function toggle() {
    if (playing && frame) seek(frame.window_index)
    else setPlaying(true)
  }

  function retry() {
    setFailed(false)
    setAttempt(n => n + 1)
  }

  return { catalog, frame, forecast, position, index, first, last, playing, speed, pending, failed,
    seek, toggle, setSpeed, retry, reset: () => { seek(first); setSpeed(1) } }
}
