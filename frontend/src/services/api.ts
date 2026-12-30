import type { ApiErrorBody } from '../types/api'

const base = (import.meta.env.VITE_API_BASE_URL ?? '/api').replace(/\/+$/, '')

export const apiUrl = (path: `/${string}`) => base + path

export class ApiError extends Error {
  constructor(public status: number, public body: ApiErrorBody | null) {
    super(typeof body?.detail === 'string' ? body.detail : 'Request failed (HTTP ' + status + ')')
  }
}

export async function requestApi(path: `/${string}`, options: RequestInit = {}) {
  const headers = new Headers(options.headers)
  if (!headers.has('Accept')) headers.set('Accept', 'application/json')
  const response = await fetch(apiUrl(path), { ...options, headers })
  if (!response.ok) {
    throw new ApiError(response.status, await response.json().catch(() => null))
  }
  return response
}

export async function requestJson<T>(path: `/${string}`, options: RequestInit = {}): Promise<T> {
  return (await requestApi(path, options)).json()
}
