import type { ComponentSelection, MeshDiagnostics } from './types'

const count = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) >= 0
const volume = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0

/** Keep incomplete observations unknown instead of inventing zero removals. */
export function readMeshDiagnostics(value: unknown): MeshDiagnostics | null {
  if (!value || typeof value !== 'object') return null
  const diagnostics = value as MeshDiagnostics
  if (diagnostics.schema_version !== 1 || !Array.isArray(diagnostics.meshes)) return null
  const meshes = diagnostics.meshes.map((entry): ComponentSelection | null => {
    if (!entry || typeof entry !== 'object' || entry.schema_version !== 1 ||
      entry.policy !== 'largest_face_connected_by_tet_count' || typeof entry.basis !== 'string' ||
      ![entry.component_count, entry.candidate_tet_count, entry.retained_tet_count, entry.discarded_tet_count].every(count) ||
      entry.component_count < 1 || entry.retained_tet_count < 1 ||
      (entry.component_count === 1) !== (entry.discarded_tet_count === 0) ||
      entry.candidate_tet_count !== entry.retained_tet_count + entry.discarded_tet_count ||
      ![entry.candidate_volume_mm3, entry.retained_volume_mm3, entry.discarded_volume_mm3].every(volume) ||
      entry.scope !== (entry.discarded_tet_count > 0 ? 'retained_component' : 'all_observed_tetrahedra')) return null
    return { ...entry }
  })
  return {
    schema_version: 1,
    meshes,
    // A contradictory aggregate flag must not erase a recorded removal.
    any_components_removed: componentsRemoved(diagnostics),
    unknown_mesh_count: Math.max(count(diagnostics.unknown_mesh_count) ? diagnostics.unknown_mesh_count : 0,
      meshes.filter(entry => entry === null).length),
  }
}

export function componentsRemoved(diagnostics: MeshDiagnostics | null | undefined): boolean {
  return diagnostics?.any_components_removed === true ||
    Array.isArray(diagnostics?.meshes) && diagnostics.meshes.some(entry =>
      typeof entry?.discarded_tet_count === 'number' && entry.discarded_tet_count > 0)
}

/** Legacy structural results still need an explicit unknown scope. */
export const STRUCTURAL_ANALYSES = new Set([
  'parameter_sweep', 'material_table', 'strain_margin', 'chamber_fill', 'convergence',
  'curl_curve', 'inverse_design', 'interface_strain', 'load_sensitivity', 'fraction_sensitivity', 'depth_envelope',
])
