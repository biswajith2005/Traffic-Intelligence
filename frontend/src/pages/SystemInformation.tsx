import { useEffect, useState } from 'react'
import { DataTable, Panel, SectionHeader } from '../components/ui/Display'
import { ErrorState, LoadingState } from '../components/ui/States'
import { getSystem } from '../services/metadata'

export function SystemInformation() {
  const [attempt, retry] = useState(0)
  const [system, setSystem] = useState<Awaited<ReturnType<typeof getSystem>>>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    getSystem(controller.signal).then(result => {
      if (!controller.signal.aborted) setSystem(result)
    }).catch(() => {
      if (!controller.signal.aborted) setFailed(true)
    })
    return () => controller.abort()
  }, [attempt])

  if (failed) return <Panel><ErrorState message="System information unavailable."
    retry={() => { setFailed(false); retry(n => n + 1) }} /></Panel>
  if (!system) return <Panel><LoadingState message="Checking metadata service…" /></Panel>

  const { health, info } = system
  const rows = [
    ['Metadata API', health.status === 'ok' ? 'Ready' : 'Degraded'],
    ['Historical validation replay', info.mode === 'historical_replay' ? 'Available' : 'Unavailable'],
    ['Frozen forecasting stack', info.forecasting_ready ? 'Loaded' : 'Unavailable'],
    ['Simulated camera placement', info.placement_ready ? 'Available' : 'Unavailable'],
    [info.dataset + ' sensor locations', health.sensors_ready ? String(info.sensor_count) : 'Unavailable'],
    ['Forecasting files verified at startup', String(info.verified_files)],
    ['Freeze baseline', info.freeze_commit?.slice(0, 7) ?? 'Unavailable'],
    ['Recorded video feature table', info.video_features_present ? 'Present' : 'Missing'],
    ['Simulated corridor configuration', info.simulated_network_present ? 'Present' : 'Missing'],
  ]
  return <Panel>
    <SectionHeader title="Integration status" note="Validation replay · Training-derived placement weights">
      <code>API v{info.api_version}</code>
    </SectionHeader>
    <DataTable caption="Backend startup checks" rows={rows} rowKey={row => row[0]} columns={[
      { label: 'Component', cell: row => row[0] },
      { label: 'Status', cell: row => row[1] },
    ]} />
    {info.issues.length > 0 && <details className="mt-4">
      <summary>Artifact issues ({info.issues.length})</summary>
      {info.issues.map(issue => <p key={issue.path} className="break-all">
        <code>{issue.path}</code> — {issue.reason.replaceAll('_', ' ')}
      </p>)}
    </details>}
  </Panel>
}
