import { apiUrl, requestJson } from './api'

export interface VideoSource {
  camera_id: string | null
  filename: string
  status: 'available' | 'missing' | 'invalid'
  width: number | null
  height: number | null
  fps: number | null
  frames: number | null
  decodable_frames: number | null
  duration_seconds: number | null
}

export interface CameraObservation {
  schema_version: 'camera.v1'
  camera_id: string
  video_filename: string
  provenance: 'recorded' | 'processed'
  clock: 'video_seconds'
  start_seconds: number
  end_seconds: number
  frames: number
  mean_vehicles: number
  peak_vehicles: number
  crossings: Record<'car' | 'motorcycle' | 'bus' | 'truck', number>
  total_crossings: number
  occupancy_estimate_pct: number
  speed_samples: number
  mean_speed_px_s: number | null
  median_speed_px_s: number | null
  motion_compensated: boolean
  queue_observations: number | null
  max_queue_vehicles: number | null
  max_queue_pixels: number | null
  congestion_frames: Record<'Low' | 'Medium' | 'High', number>
  heuristic_congestion: 'Low' | 'Medium' | 'High' | 'Tie'
}

export interface Roi { left: number; top: number; right: number; bottom: number }
export interface Clip { camera_id: string; start_frame: number; frame_count: number; roi: Roi | null }
export interface VideoJob {
  id: string
  request: Clip
  processed: number
  state: 'starting' | 'tracking' | 'reporting' | 'completed' | 'failed'
  error: string | null
  observation: CameraObservation | null
}

export const sources = (signal: AbortSignal) => requestJson<VideoSource[]>('/vision/sources', { signal })
export const recordings = (id: string, signal: AbortSignal) =>
  requestJson<CameraObservation[]>(`/vision/sources/${id}/observations`, { signal })
export const recentJobs = (signal: AbortSignal) => requestJson<VideoJob[]>('/vision/jobs', { signal })
export const jobStatus = (id: string, signal: AbortSignal) => requestJson<VideoJob>(`/vision/jobs/${id}`, { signal })
export const processVideo = (request: Clip) => requestJson<VideoJob>('/vision/jobs', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
})
export const videoUrl = (camera: string) => apiUrl(`/vision/sources/${camera}/video`)
export const jobUrl = (id: string, kind: 'features' | 'report' | 'annotated', download = false) =>
  apiUrl(`/vision/jobs/${id}/files/${kind}${download ? '?download=true' : ''}`)
