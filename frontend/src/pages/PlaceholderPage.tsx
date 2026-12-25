import { ArrowLeft } from 'lucide-react'
import { Link } from 'react-router'
import type { pages } from '../data/navigation'
import { Panel } from '../components/ui/Display'

export function PlaceholderPage({ page }: { page: typeof pages[number] }) {
  return <Panel className="unconnected">
    <page.icon aria-hidden size={32} strokeWidth={1.5} />
    <div><h2>Preview only</h2><p>{page.description}</p></div>
    <Link to="/"><ArrowLeft size={16} /> Back to overview</Link>
  </Panel>
}