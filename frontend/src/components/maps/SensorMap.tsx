import { locations } from '../../data/validation.json'
import { NetworkMap } from './NetworkMap'

export function SensorMap({ preset }: { preset: number }) {
  const sites = locations.map(({ id, lat, lon, visible }) => ({ id, lat, lon, enabled: !!visible[preset] }))
  return <NetworkMap sites={sites} />
}