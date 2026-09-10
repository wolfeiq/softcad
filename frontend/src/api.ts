import type { MaterialPreset, ProjectSummary, UndercutReport } from './types'

export async function listMaterials(): Promise<MaterialPreset[]> {
  const resp = await fetch('/materials')
  if (!resp.ok) throw new Error(`GET /materials: ${resp.status}`)
  return resp.json()
}

export interface TierEnvelope {
  key: string
  name: string
  summary: string
  low: number
  high: number
  basis: string
  caveats: string[]
}

/** The project's measured accuracy envelope per tier. Stated in the UI rather
 *  than left in the README, because a number's envelope is part of the
 *  number. */
export async function listEnvelopes(): Promise<TierEnvelope[]> {
  const resp = await fetch('/envelopes')
  if (!resp.ok) throw new Error(`GET /envelopes: ${resp.status}`)
  return resp.json()
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const resp = await fetch('/projects')
  if (!resp.ok) throw new Error(`GET /projects: ${resp.status}`)
  return resp.json()
}

export async function createProject(name: string, seed?: string): Promise<ProjectSummary> {
  const resp = await fetch('/projects', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, seed }),
  })
  if (!resp.ok) throw new Error(`POST /projects: ${resp.status}`)
  return resp.json()
}

export function wsUrl(projectId: string): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}/ws/${projectId}`
}

export function downloadUrl(path: string): string {
  return path
}

export async function checkUndercuts(projectId: string, body: unknown): Promise<UndercutReport> {
  const resp = await fetch(`/export/${projectId}/undercuts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp))
  return resp.json()
}

/** POST an export request and hand the resulting blob to the browser. */
export async function postDownload(path: string, body: unknown, filename: string): Promise<void> {
  const resp = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!resp.ok) throw new Error(await errorDetail(resp))

  const blob = await resp.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  // Revoking immediately can cancel the download in some browsers, so give
  // the click a moment to be picked up first.
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

async function errorDetail(resp: Response): Promise<string> {
  try {
    const body = await resp.json()
    return body.detail ?? `${resp.status}`
  } catch {
    return `request failed: ${resp.status}`
  }
}


export interface PickResult {
  node_id: string
  name: string
  /** False when the ray missed the part. The nearest-surface fallback still
   *  answers confidently for such a point, so the caller ignores it rather
   *  than the server inventing a refusal for a legitimate query. */
  inside: boolean
}

/** Which feature-tree node a picked point belongs to.
 *
 *  Resolved server-side: it compares the leaf geometry fields, which the
 *  browser does not have. */
export async function pickFeature(projectId: string, point: [number, number, number]): Promise<PickResult> {
  const resp = await fetch(`/projects/${projectId}/pick`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ point }),
  })
  if (!resp.ok) throw new Error(`POST /projects/${projectId}/pick: ${resp.status}`)
  return resp.json()
}

// --- Stage 1 · Describe ------------------------------------------------------

export interface DescribeOption {
  key: string
  summary?: string
  library?: string | null
  seed?: string | null
  modelled?: boolean
  supported?: boolean
  note?: string
  unit?: string
}

export interface DescribeOptions {
  morphologies: DescribeOption[]
  environments: DescribeOption[]
  fabrication: DescribeOption[]
  targets: DescribeOption[]
}

export interface TargetVerdict {
  target: string
  value: number
  unit: string
  /** reachable | out_of_reach | unmodelled | unverified */
  verdict: string
  basis: string
  /** `out_of_reach` counts: being told a design cannot get there, with the
   *  measurement behind it, is an answer. `unmodelled` does not. */
  answerable: boolean
}

export interface DescribeSummary {
  morphology: string
  environment: string
  fabrication: string
  seed: string | null
  startingPoint: string
  environmentModelled: boolean
  environmentNote: string
  fabricationNote: string
  targets: TargetVerdict[]
  answerable: number
  stated: number
}

/** Served rather than hard-coded here: two registries that must agree, in two
 *  languages. The analysis kinds already need a test to hold them together;
 *  this one the client can simply ask for. */
export async function describeOptions(): Promise<DescribeOptions> {
  const resp = await fetch('/describe/options')
  if (!resp.ok) throw new Error(`GET /describe/options: ${resp.status}`)
  return resp.json()
}

/** Judge an intent without building anything. Side-effect free on purpose —
 *  the honest answer is often "most of what you want is unmodelled here", and
 *  that should not leave a project behind. */
export async function describe(body: unknown): Promise<DescribeSummary> {
  const resp = await fetch('/describe', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!resp.ok) throw new Error((await resp.json())?.detail ?? `POST /describe: ${resp.status}`)
  return resp.json()
}

export async function createFromIntent(body: unknown): Promise<ProjectSummary> {
  const resp = await fetch('/describe/project', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!resp.ok) throw new Error(`POST /describe/project: ${resp.status}`)
  return resp.json()
}
