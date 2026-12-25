import { motion, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import { useEffect, useId, useRef, type ComponentProps, type PointerEvent, type ReactNode } from 'react'
import { Bookmark } from 'lucide-react'

function usePointerEffect() {
  const lastTime = useRef(0)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const reduce = useReducedMotion()
  const target = useMotionValue(0)
  const offset = useSpring(target, { stiffness: 320, damping: 28 })
  const vertical = useSpring(0, { stiffness: 320, damping: 28 })
  function reset() {
    target.set(0)
    vertical.set(0)
    clearTimeout(timer.current)
  }
  function move(event: PointerEvent, tilt = false) {
    if (reduce || event.pointerType !== 'mouse' || !matchMedia('(hover:hover) and (pointer:fine)').matches) return
    const rect = event.currentTarget.getBoundingClientRect()
    const elapsed = Math.max(4, event.timeStamp - lastTime.current)
    lastTime.current = event.timeStamp
    const delta = tilt ? event.movementX / elapsed : (event.clientX - rect.left) / rect.width * 8 - 4
    if (tilt) {
      clearTimeout(timer.current)
      timer.current = window.setTimeout(reset, 110)
    } else {
      vertical.set((event.clientY - rect.top) / rect.height * 4 - 2)
    }
    const limit = tilt ? .85 : 4
    target.set(Math.max(-limit, Math.min(limit, delta)))
  }
  return { offset, vertical, move, reset }
}

export function DecorativeTile({ children }: { children: ReactNode }) {
  const { offset, move, reset } = usePointerEffect()
  return <div onPointerMove={e => move(e, true)} onPointerLeave={reset} onPointerCancel={reset}>
    <motion.div className="tile" style={{ rotate: offset }}>{children}</motion.div>
  </div>
}

type ButtonProps = ComponentProps<'button'>
export function Button({ primary, magnetic, children, className = '', ...props }: ButtonProps & {
  primary?: boolean; magnetic?: boolean
}) {
  const { offset, vertical, move, reset } = usePointerEffect()
  return <button type="button" className={'button ' + className}
    onPointerMove={e => magnetic && !props.disabled && move(e)} onPointerLeave={reset} onPointerCancel={reset} onBlur={reset} {...props}>
    <motion.span className={primary ? 'primary' : ''} style={{ x: offset, y: vertical }}>{children}</motion.span>
  </button>
}

export function IconButton({ label, ...props }: ButtonProps & { label: string }) {
  return <button type="button" className="icon-btn" aria-label={label} {...props} />
}

type Selection<T> = { label: string; value: T; onChange: (value: T) => void; disabled?: boolean }

export function Toggle({ label, value, onChange, disabled }: Selection<boolean>) {
  return <button type="button" className="switch" role="switch" aria-checked={value} disabled={disabled}
    onClick={() => onChange(!value)}><span><motion.i initial={false} animate={{ x: value ? 18 : 0 }}
      transition={{ type: 'spring', stiffness: 510, damping: 27 }} /></span>{label}</button>
}

export function SegmentedControl<T extends string>({ label, options, value, onChange, disabled }:
  Selection<T> & { options: readonly T[] }) {
  const group = useId()
  return <div className="segments" role="radiogroup" aria-label={label}>
    {options.map(item => <label key={item}>
      <input className="sr-only" type="radio" name={group} checked={value === item}
        disabled={disabled} onChange={() => onChange(item)} />
      {value === item && <motion.i layoutId={group} transition={{ type:'spring', stiffness: 445, damping: 35 }} />}
      <span>{item}</span>
    </label>)}
  </div>
}

export function Slider({ label, min, max, value, onChange, disabled }: Selection<number> & { min: number; max: number }) {
  return <label className="slider">{label}
    <input type="range" min={min} max={max} disabled={disabled} value={value}
      onChange={e => onChange(e.target.valueAsNumber)} /><output>{value}</output></label>
}

export function BookmarkButton({ label, value, onChange, disabled }: Selection<boolean>) {
  const id = useId()
  return <IconButton label={label} aria-pressed={value} disabled={disabled} onClick={() => onChange(!value)}>
    <Bookmark size={22} />
    <svg className="liquid" width="22" height="22" viewBox="0 0 24 24" aria-hidden>
      <clipPath id={id}><path d="M5 3H19V21L12 17L5 21Z" /></clipPath>
      <g clipPath={`url(#${id})`}><motion.path fill="currentColor" d="M-4 4 Q2 -1 9 3 T25 3 V32 H-4Z"
        initial={false} animate={{ y: value ? -4 : 23 }} transition={{ type: 'spring', stiffness: 235, damping: 19 }} /></g>
    </svg>
  </IconButton>
}