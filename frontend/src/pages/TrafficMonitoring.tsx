import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Download, ScanLine } from 'lucide-react'
import { Button } from '../components/ui/Controls'
import { Panel } from '../components/ui/Display'
import { EmptyState, ErrorState, LoadingState } from '../components/ui/States'
import { jobStatus, jobUrl, processVideo, recentJobs, recordings, sources, videoUrl,
  type CameraObservation, type Clip, type Roi, type VideoJob, type VideoSource } from '../services/vision'
import { VideoMetrics } from './VideoMetrics'
import './monitoring.css'

const pending = (job: VideoJob) => job.state !== 'completed' && job.state !== 'failed'
const message = (error: unknown) => error instanceof Error ? error.message : 'Video service unavailable'
const initial: Roi = { left: 5, top: 20, right: 95, bottom: 95 }

function Monitor({ source, jobs, running, submit }: {
  source: VideoSource; jobs: VideoJob[]; running?: VideoJob; submit: (clip: Clip) => Promise<void>
}) {
  const id = source.camera_id!
  const player = useRef<HTMLVideoElement>(null)
  const [recorded, setRecorded] = useState<CameraObservation[]>()
  const [time, setTime] = useState(0)
  const [selection, setSelection] = useState('')
  const [failed, setFailed] = useState('')
  const [mediaError, setMediaError] = useState(false)
  const [sending, setSending] = useState(false)
  const [start, setStart] = useState(id === 'Road_01' ? 1170 : 0)
  const [count, setCount] = useState(90)
  const [custom, setCustom] = useState(false)
  const [roi, setRoi] = useState(initial)
  const matching = jobs.filter(j => j.request.camera_id === id)
  const selected = matching.find(j => j.id === selection && j.state === 'completed')
  const result = selected?.observation ?? recorded?.find(o => o.start_seconds <= time && time < o.end_seconds)
  const url = selected ? jobUrl(selected.id, 'annotated') : videoUrl(id)
  const validRoi = !custom || (roi.right - roi.left >= 5 && roi.bottom - roi.top >= 5)
  const limit = source.decodable_frames ?? 0
  const validClip = start >= 0 && count > 0 && start + count <= limit
  const progress = running && running.request.camera_id === id
  const last = matching[0]

  useEffect(() => {
    const controller = new AbortController()
    recordings(id, controller.signal).then(setRecorded).catch(error => {
      if (!controller.signal.aborted) setFailed(message(error))
    })
    return () => controller.abort()
  }, [id])

  function view(key: string) {
    setMediaError(false)
    setSelection(key)
    setTime(0)
  }

  async function process(e: FormEvent) {
    e.preventDefault()
    if (running || sending || !validRoi || !validClip) return
    setFailed('')
    setSending(true)
    try { await submit({ camera_id:id, start_frame:start, frame_count:count, roi:custom ? roi : null }) }
    catch (error) { setFailed(message(error)) }
    finally { setSending(false) }
  }

  return <div className="monitor-grid">
    <div className="monitor-main">
      <Panel className="video-player">
        <div className="row spread">
          <h2>{id}</h2>
          <select aria-label="Playback version" value={selection} onChange={e => view(e.target.value)}>
            <option value="">Original footage</option>
            {matching.filter(j => j.state === 'completed').map(j =>
              <option key={j.id} value={j.id}>Annotated · {j.id.slice(0,8)}</option>)}
          </select>
        </div>
        <p>{source.filename} · {source.width} × {source.height} · {source.fps} fps</p>
        {source.status === 'available' || selected ? <div className="video-matte">
          <div style={{aspectRatio:source.width + '/' + source.height,
            width:'min(100%, ' + (source.width! / source.height! * 52) + 'vh)'}}>
            <video key={url} ref={player} src={url} controls playsInline preload="metadata"
              aria-label={selected ? 'Annotated recording' : 'Original recording'}
              onError={() => setMediaError(true)}
              onLoadedMetadata={e => {
                if (!selected && validClip) e.currentTarget.currentTime = start / source.fps!
              }}
              onTimeUpdate={e => setTime(e.currentTarget.currentTime)} />
            {!selected && custom && validRoi && <div className="roi-preview" style={{
              left:roi.left+'%',top:roi.top+'%',width:roi.right-roi.left+'%',height:roi.bottom-roi.top+'%',
            }} />}
          </div>
        </div> : <p>Source file unavailable.</p>}
        {mediaError && <p role="alert">Playback failed. Check source availability and H.264 support.</p>}
        {selected ? <div className="video-downloads">
          <button onClick={() => view('')}>Back to source</button>
          {(['annotated','features','report'] as const).map((kind,i) =>
            <a key={kind} href={jobUrl(selected.id,kind,true)} download><Download size={14} />
              {['MP4','Frame CSV','Summary JSON'][i]}</a>)}
        </div> : <div className="recorded-windows">
          {recorded?.map(o => <button key={o.start_seconds} aria-pressed={result === o} onClick={() => {
            if (player.current) player.current.currentTime = o.start_seconds
            setTime(o.start_seconds)
          }}>{o.start_seconds}–{o.end_seconds} s</button>)}
          <span>Video time · {time.toFixed(2)} s</span>
        </div>}
        {failed && <p role="alert">{failed}</p>}
      </Panel>

      <Panel className="video-editor">
        <div className="row spread"><h2>Process original footage</h2><code>YOLO11n · ByteTrack</code></div>
        <form onSubmit={process}>
          <div className="clip-fields">
            <label>Start frame · from 0<input type="number" min={0} max={limit-1} required
              value={Number.isNaN(start) ? '' : start} onChange={e => setStart(e.target.valueAsNumber)} /></label>
            <label>Frame count<input type="number" min={1} max={limit} required
              value={Number.isNaN(count) ? '' : count} onChange={e => setCount(e.target.valueAsNumber)} /></label>
            <button type="button" disabled={!!selected || mediaError || source.status !== 'available'}
              onClick={() => setStart(Math.min(limit-1, Math.floor(time * source.fps!)))}>Use playhead</button>
          </div>
          <label className="roi-choice">Region of interest
            <select aria-label="Region of interest" value={custom ? 'rectangle' : 'default'} onChange={e => {
              setCustom(e.target.value === 'rectangle')
              if (selected) view('')
            }}>
              <option value="default">{id === 'Road_01' ? 'Registered road polygons' : 'Full image'}</option>
              <option value="rectangle">Custom rectangle</option>
            </select></label>
          {custom && <div className="clip-fields roi-fields">
            {(Object.keys(roi) as (keyof Roi)[]).map(k => <label key={k}>{k} %
              <input type="number" required min={0} max={100} value={Number.isNaN(roi[k]) ? '' : roi[k]}
                onChange={e => setRoi({...roi,[k]:e.target.valueAsNumber})} /></label>)}
          </div>}
          {!!limit && limit !== source.frames && <p>{limit} decodable frames · {source.frames} listed in registry</p>}
          {!!limit && !validClip && <p role="alert">Choose a clip within the {limit} decodable frames.</p>}
          {!validRoi && <p role="alert">Region width and height must each span at least 5%.</p>}
          <p>{custom ? 'Coordinates are percentages from the top left. The outline affects new processing only. ' : ''}
            Lane-based queues require the Road_01 polygons and usable speed samples.</p>
          <Button primary type="submit" disabled={!!running || sending || !validClip || !validRoi || source.status !== 'available'}>
            <ScanLine size={17} />{sending ? 'Starting…' : 'Process clip'}
          </Button>
        </form>
        {running && <div role="status"><progress max={running.request.frame_count} value={running.processed} />
          <p>{running.request.camera_id} · {running.state} · {running.processed} / {running.request.frame_count} frames</p></div>}
        {!progress && last?.state === 'failed' && <p role="alert">Job {last.id.slice(0,8)} · {last.error}</p>}
        {!progress && last?.state === 'completed' && selected !== last &&
          <button className="view-output" onClick={() => view(last.id)}>View annotated clip · {last.id.slice(0,8)}</button>}
      </Panel>
    </div>
    {result ? <VideoMetrics observation={result} /> : <Panel>
      {!recorded && !failed ? <LoadingState message="Reading saved observations…" /> :
        <EmptyState title="No recorded window" message="Process a clip to generate measurements for this source." />}
    </Panel>}
  </div>
}

export default function TrafficMonitoring() {
  const [catalog, setCatalog] = useState<VideoSource[]>()
  const [jobs, setJobs] = useState<VideoJob[]>([])
  const [active, setActive] = useState('')
  const [error, setError] = useState('')
  const [retry, refresh] = useState(0)
  const running = jobs.find(pending)
  const current = catalog?.find(s => s.camera_id === active)
  useEffect(() => {
    const controller = new AbortController()
    Promise.all([sources(controller.signal),recentJobs(controller.signal)]).then(([list, history]) => {
      if (controller.signal.aborted) return
      setCatalog(list)
      setJobs(history)
      setActive(previous => previous || list.find(s => s.status === 'available')?.camera_id ||
        list.find(s => s.camera_id)?.camera_id || '')
    }).catch(err => { if (!controller.signal.aborted) setError(message(err)) })
    return () => controller.abort()
  }, [retry])

  useEffect(() => {
    if (!running || error) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const next = await jobStatus(running.id, controller.signal)
        if (!controller.signal.aborted) setJobs(old => old.map(job => job.id === next.id ? next : job))
      } catch (err) { if (!controller.signal.aborted) setError(message(err)) }
    }, 850)
    return () => { controller.abort(); clearTimeout(timer) }
  }, [running, error])

  async function submit(clip: Clip) {
    const job = await processVideo(clip)
    setJobs(old => [job, ...old].slice(0,13))
  }

  if (error) return <ErrorState message={error} retry={() => { setError(''); refresh(n => n+1) }} />
  if (!catalog) return <LoadingState message="Loading camera registry…" />
  return <div className="monitor">
    <div className="video-source">
      <label>Video source
        <select aria-label="Video source" value={active} onChange={e => setActive(e.target.value)}>
          {catalog.map(s => <option key={s.filename} value={s.camera_id ?? ''} disabled={!s.camera_id}>
            {s.camera_id ?? 'Invalid'} · {s.filename}{s.status !== 'available' && ' · unavailable'}
          </option>)}
        </select>
      </label>
      <p>{catalog.filter(s => s.status === 'available').length} available · Independent of METR-LA replay</p>
    </div>
    {current ? <Monitor key={active} source={current} jobs={jobs} running={running} submit={submit} /> :
      <EmptyState title="No registered videos" message="Check the camera registry and local footage." />}
  </div>
}
