import type { MaterialPreset, ProjectSummary } from './types'

export async function listMaterials(): Promise<MaterialPreset[]> {
  const resp = await fetch('/materials')
  if (!resp.ok) throw new Error(`GET /materials: ${resp.status}`)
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
