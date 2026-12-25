import type { ComponentProps, ReactNode } from 'react'
import { Database, History, Box, FlaskConical, CircleOff, Radio, SignalLow, SignalMedium, SignalHigh } from 'lucide-react'

export function Panel({ className = '', ...props }: ComponentProps<'section'>) {
  return <section className={'panel ' + className} {...props} />
}

export function SectionHeader({ title, note, children }: { title: string; note?: string; children?: ReactNode }) {
  return <div className="row spread"><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{children}</div>
}

export function MetricCard({ label, value, unit }: { label: string; value: string | number; unit?: string }) {
  return <dl className="metric"><dt>{label}</dt><dd>{value} <small>{unit}</small></dd></dl>
}

export function StatusBadge({ children }: { children: ReactNode }) {
  return <span className="status">{children}</span>
}

const sources = {
  observed: Radio, estimated: Database, 'historical replay': History,
  simulated: FlaskConical, unavailable: CircleOff, placeholder: Box,
}

export function DataProvenanceBadge({ mode }: { mode: keyof typeof sources }) {
  const Icon = sources[mode]
  return <StatusBadge><Icon size={15} aria-hidden />{mode[0].toUpperCase() + mode.slice(1)}</StatusBadge>
}

const levels = { Low: SignalLow, Medium: SignalMedium, Severe: SignalHigh }
export function SeverityIndicator({ level }: { level: keyof typeof levels }) {
  const Icon = levels[level]
  return <span className="severity"><Icon strokeWidth={3} aria-hidden data-level={level} />{level}</span>
}

interface TableProps<T> {
  caption: string
  rows: readonly T[]
  rowKey: (row: T) => string
  columns: { label: string; cell: (row: T) => ReactNode }[]
}

export function DataTable<T>({ caption, rows, rowKey, columns }: TableProps<T>) {
  return <div className="table-wrap" tabIndex={0} role="region" aria-label={caption}>
    <table><caption className="sr-only">{caption}</caption>
      <thead><tr>{columns.map(c => <th key={c.label} scope="col">{c.label}</th>)}</tr></thead>
      <tbody>{rows.map(row => <tr key={rowKey(row)}>
        {columns.map(c => <td key={c.label}>{c.cell(row)}</td>)}
      </tr>)}</tbody>
    </table>
  </div>
}