import { useEffect, useRef, useState, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import { Button } from './Controls'

export function Skeleton({ loading, children }: { loading: boolean; children: ReactNode }) {
  return <div className="handoff" aria-busy={loading}>
    <div inert={loading} style={{ opacity: loading ? 0 : 1 }}>{children}</div>
    {loading && <span role="status" aria-label="Loading" />}
  </div>
}

type Progress = 'idle' | 'working' | 'success' | 'failure'
export function ProgressButton({ state, percent, onStart, label }: {
  state: Progress; percent?: number; onStart: () => void; label: string
}) {
  const busy = state === 'working'
  const value = percent == null ? undefined : Math.max(0, Math.min(100, percent))
  const text = { idle: label, working: value == null ? 'Processing…' : value + '%', success: 'Done', failure: 'Failed · retry' }
  return <div className="progress" aria-live="polite">
    <Button onClick={onStart} disabled={busy} primary><motion.span key={state} initial={{ opacity: .45, y: 5 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .2, ease: 'easeOut' }}>{text[state]}</motion.span></Button>
    {busy && <progress max="100" value={value} aria-label={label} />}
  </div>
}

export function HoldToConfirm({ label, onConfirm, duration = 1200 }: {
  label: string; onConfirm: () => void; duration?: number
}) {
  const timer = useRef<number | undefined>(undefined)
  const [holding, setHolding] = useState(false)
  const [armed, setArmed] = useState(false)
  function cancel() {
    clearTimeout(timer.current)
    setHolding(false)
    setArmed(false)
  }
  useEffect(() => {
    window.addEventListener('blur', cancel)
    return () => {
      clearTimeout(timer.current)
      window.removeEventListener('blur', cancel)
    }
  }, [])
  return <button className="hold" type="button" onPointerDown={e => {
    if (!e.isPrimary || e.button !== 0) return
    cancel()
    e.currentTarget.setPointerCapture(e.pointerId)
    setHolding(true)
    timer.current = window.setTimeout(() => {
      cancel()
      onConfirm()
    }, duration)
  }} onPointerMove={e => {
    if (!holding) return
    const r = e.currentTarget.getBoundingClientRect()
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) cancel()
  }} onLostPointerCapture={cancel} onPointerUp={cancel} onPointerCancel={cancel} onBlur={cancel}
    onKeyDown={e => {
      if (e.key === 'Escape') cancel()
      if (e.repeat && e.key === 'Enter') e.preventDefault()
    }}
    onClick={e => {
      if (e.detail !== 0) return
      if (armed) { cancel(); onConfirm() } else setArmed(true)
    }}>
    {holding && <motion.i initial={{ scaleX: 0 }} animate={{ scaleX: 1 }}
      transition={{ duration: duration / 1000, ease: 'linear' }} />}
    <span aria-live="polite">{armed ? 'Press again to confirm' : holding ? 'Keep holding…' : label}</span>
  </button>
}