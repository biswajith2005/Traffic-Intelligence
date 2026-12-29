import { useEffect, useState } from 'react'
import { loadFrame, loadReplay } from '../services/replay'
import type { ReplayFrame } from '../types/api'

export function useReplay() {
  const [catalog, setCatalog] = useState<Awaited<ReturnType<typeof loadReplay>>>()
  const [frame, setFrame] = useState<ReplayFrame>()
  const [index, setIndex] = useState(0)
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
        const result = await loadFrame(source.metadata, index, signal)
        if (controller.signal.aborted) return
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
  }, [index, attempt, catalog, pending, playing])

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

  return { catalog, frame, index, last, playing, speed, pending, failed,
    seek, toggle, setSpeed, retry, reset: () => { seek(0); setSpeed(1) } }
}
