import { useSearchParams } from 'react-router'
import { HistoricalReplay } from './HistoricalReplay'

export default function Overview() {
  const [params] = useSearchParams()
  const view = params.get('mode') === 'replay' ? 'map' : 'overview'
  return <HistoricalReplay key={view} view={view} />
}
