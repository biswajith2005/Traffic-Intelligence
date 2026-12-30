import { Bookmark, Search, X } from 'lucide-react'
import { useState } from 'react'
import { IconButton } from '../ui/Controls'
import type { Site } from './mapTypes'
import { measurement } from './mapTypes'

interface Props {
  sites: Site[]
  saved: string[]
  onSelect: (site: Site) => void
  close: () => void
  nearby: boolean
}

export function SensorSearch({ sites, saved, onSelect, close, nearby }: Props) {
  const [query, setQuery] = useState('')
  const results = sites.filter(s => s.id.includes(query.trim()))
    .sort((a,b) => Number(saved.includes(b.id)) - Number(saved.includes(a.id)))
  return <section className="map-sheet directory-sheet" aria-label="Sensor directory">
    <div className="finder-line"><Search size={16} />
      <input autoFocus type="search" aria-label="Find sensor ID" placeholder={nearby ? 'Nearby sensor IDs' : 'Find sensor ID'}
        value={query} onChange={event => setQuery(event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Enter' && results[0]) {
            event.preventDefault()
            onSelect(results[0])
          }
          if (event.key === 'ArrowDown') {
            event.preventDefault()
            event.currentTarget.closest('section')?.querySelector<HTMLButtonElement>('.sensor-list button')?.focus()
          }
        }} />
      <IconButton label="Show sensor map" onClick={close}><X /></IconButton>
    </div>
    <div className="sensor-list">
      {results.map(site => <button key={site.id} onClick={() => onSelect(site)}>
        <code>{site.id}</code>
        {saved.includes(site.id) && <span><Bookmark size={12} fill="currentColor" />Saved</span>}
        <span>{site.observation ? measurement(site) : site.placement ?? (site.enabled ? 'Enabled' : 'Hidden')}</span>
      </button>)}
      {!results.length && <p role="status">No matching sensors</p>}
    </div>
  </section>
}
