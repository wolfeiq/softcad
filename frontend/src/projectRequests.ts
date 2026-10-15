import type { HttpJob } from './store.ts'

/** The store reserves the project before fetch, including same-tick clicks. */
export async function projectResponse(job: HttpJob, operation: string, body?: unknown): Promise<Response> {
  const response = await fetch(`/export/${encodeURIComponent(job.projectId)}/${operation}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { ...job.headers, ...(body === undefined ? {} : { 'Content-Type': 'application/json' }) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    signal: job.signal,
  })
  if (!response.ok) {
    let detail = `Request failed (${response.status}). Try again.`
    try {
      const payload = await response.json()
      detail = typeof payload.detail === 'string' ? payload.detail : detail
    } catch { /* A non-JSON error still has an HTTP status. */ }
    throw new Error(detail)
  }
  job.accept(response)
  return response
}

export function requireCurrentJob(job: HttpJob) {
  if (!job.isCurrent()) throw new DOMException('The design changed or the request was cancelled.', 'AbortError')
}

export async function downloadProjectBlob(job: HttpJob, response: Response, filename: string): Promise<void> {
  const blob = await response.blob()
  requireCurrentJob(job)
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  // Let the browser consume the object URL before releasing it.
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
