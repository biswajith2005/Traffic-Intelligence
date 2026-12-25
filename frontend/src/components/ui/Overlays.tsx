import { cloneElement, type ReactElement, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { motion, useReducedMotion } from 'framer-motion'
import { ChevronDown, Search, X } from 'lucide-react'
import { IconButton } from './Controls'

export function Tooltip({ text, children }: { text: string; children: ReactElement<{ "aria-describedby"?: string }> }) {
  const [anchor, setAnchor] = useState<DOMRect>()
  const id = useId()
  return <span className="tip-host" onMouseEnter={e => setAnchor(e.currentTarget.getBoundingClientRect())}
    onFocus={e => setAnchor(e.currentTarget.getBoundingClientRect())} onBlur={() => setAnchor(undefined)}
    onMouseLeave={() => setAnchor(undefined)} onKeyDown={e => e.key === 'Escape' && setAnchor(undefined)}>
    {cloneElement(children, { 'aria-describedby': anchor ? id : undefined })}
    {anchor && createPortal(<span id={id} role="tooltip" className="tip" style={{
      top: Math.max(8, Math.min(innerHeight - 48, anchor.top - 38)),
      left: Math.max(8, Math.min(innerWidth - 208, anchor.left)),
    }}>{text}</span>, document.body)}
  </span>
}

interface MenuItem { label: string; action: () => void }
export function DropdownMenu({ label, items }: { label: string; items: MenuItem[] }) {
  const trigger = useRef<HTMLButtonElement>(null)
  const popup = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const last = useRef(false)
  const reduced = useReducedMotion()
  function close() { setOpen(false); trigger.current?.focus() }
  useLayoutEffect(() => {
    if (!open) return
    const button = trigger.current!
    const menu = popup.current!
    function position() {
      const r = button.getBoundingClientRect()
      const above = innerHeight - r.bottom < menu.scrollHeight + 16 && r.top > innerHeight - r.bottom
      const left = Math.max(8, Math.min(innerWidth - menu.offsetWidth - 8, r.left))
      menu.style.maxHeight = (above ? r.top - 16 : innerHeight - r.bottom - 16) + 'px'
      menu.style.left = left + 'px'
      menu.style.top = (above ? r.top - menu.offsetHeight - 6 : r.bottom + 6) + 'px'
      menu.style.transformOrigin = (r.left + r.width / 2 - left) + 'px ' + (above ? 'bottom' : 'top')
    }
    position()
    const outside = (e: Event) => {
      if (!menu.contains(e.target as Node) && !button.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('focusin', outside)
    window.addEventListener('resize', position)
    window.addEventListener('scroll', position, true)
    const options = menu.querySelectorAll('button')
    options[last.current ? options.length - 1 : 0]?.focus({ preventScroll: true })
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('focusin', outside)
      window.removeEventListener('resize', position)
      window.removeEventListener('scroll', position, true)
    }
  }, [open])
  return <>
    <button type="button" className="menu-btn" ref={trigger} aria-haspopup="menu" aria-expanded={open}
      disabled={!items.length} onClick={() => { last.current = false; setOpen(!open) }}
      onKeyDown={e => {
        if (['ArrowDown','ArrowUp'].includes(e.key)) {
          e.preventDefault()
          last.current = e.key === 'ArrowUp'
          setOpen(true)
        }
      }}>{label}<ChevronDown size={16} /></button>
    {open && createPortal(<motion.div ref={popup} className="popup" role="menu" aria-label={label}
      initial={reduced ? false : { opacity: 0, scale: .90 }} animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: .18, ease: [.18,.8,.32,1] }} onKeyDown={e => {
        if (e.key === 'Escape' || e.key === 'Tab') { close(); return }
        const buttons = Array.from(e.currentTarget.querySelectorAll('button'))
        const index = buttons.indexOf(document.activeElement as HTMLButtonElement)
        const next = { ArrowUp: index - 1, ArrowDown: index + 1, Home: 0, End: -1 }[e.key]
        if (next !== undefined) { e.preventDefault(); buttons.at(next % buttons.length)?.focus() }
      }}>
      {items.map(item => <button role="menuitem" tabIndex={-1} key={item.label}
        onClick={() => { close(); item.action() }}>{item.label}</button>)}
    </motion.div>, document.body)}
  </>
}

export function SearchField({ items, label = 'Search pages' }: { items: MenuItem[]; label?: string }) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const trigger = useRef<HTMLButtonElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const results = items.filter(item => item.label.toLowerCase().includes(query.toLowerCase().trim()))
  function close() { setQuery(''); setOpen(false); trigger.current?.focus() }
  useEffect(() => { if (open) input.current?.focus() }, [open])
  return <div className="finder" onBlur={e => {
    if (!e.currentTarget.contains(e.relatedTarget)) { setOpen(false); setQuery('') }
  }} onKeyDown={e => { if (e.key === 'Escape') close()
    if (e.target instanceof HTMLButtonElement && e.target.classList.contains('result') && ['ArrowDown', 'ArrowUp'].includes(e.key)) {
      e.preventDefault()
      const next = e.key === 'ArrowDown' ? e.target.nextElementSibling : e.target.previousElementSibling
      if (next instanceof HTMLButtonElement) next.focus()
      else input.current?.focus()
    } }}>
    <IconButton ref={trigger} label={label} aria-expanded={open} onClick={() => setOpen(true)}><Search /></IconButton>
    {open && <div className="search-box">
      <div className="row"><Search size={17} /><input type="text" ref={input} aria-label={label}
        placeholder={label} value={query} onChange={e => setQuery(e.target.value)}
        onKeyDown={e => {
          if (e.key === 'Enter' && results[0]) { e.preventDefault(); close(); results[0].action() }
          if (e.key === 'ArrowDown') {
            e.preventDefault()
            e.currentTarget.closest('.search-box')?.querySelector<HTMLButtonElement>('button.result')?.focus()
          }
        }} /><IconButton label="Close search" onClick={close}><X /></IconButton></div>
      {results.map(item => <button className="result" key={item.label}
        onClick={() => { close(); item.action() }}>{item.label}</button>)}
      {!results.length && <p role="status">No matches</p>}
    </div>}
  </div>
}
