import { NetworkMap } from './NetworkMap'

interface Location {
  id: string
  lat: number
  lon: number
  visible: number[]
}

export function SensorMap({ preset, locations }: { preset: number; locations: Location[] }) {
  const sites = locations.map(({ id, lat, lon, visible }) => ({ id, lat, lon, enabled: !!visible[preset] }))
  return <NetworkMap sites={sites} />
}
