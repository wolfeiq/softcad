import type { SimulationPreflight } from './types'

/** Missing, malformed or mismatched information remains unknown. */
export function readSimulationPreflight(raw: unknown, revisionId: string | null | undefined): SimulationPreflight | null {
  if (!raw || typeof raw !== 'object' || !revisionId) return null
  const value = raw as SimulationPreflight
  if (value.schema_version !== 1 || value.revision_id !== revisionId ||
    !['available', 'unknown'].includes(value.status) ||
    !Number.isFinite(value.tier1_ceiling_pa) || value.tier1_ceiling_pa <= 0 ||
    !Array.isArray(value.high_stiffness_materials) ||
    !value.high_stiffness_materials.every(material => material && typeof material.name === 'string' &&
      material.name.trim() && Number.isFinite(material.youngs_modulus_pa) && material.youngs_modulus_pa > value.tier1_ceiling_pa) ||
    !(value.declared_insert_count === null || Number.isSafeInteger(value.declared_insert_count) && value.declared_insert_count >= 0) ||
    typeof value.basis !== 'string' || !(value.reason === null || typeof value.reason === 'string')) return null
  return { ...value, high_stiffness_materials: value.high_stiffness_materials.map(material => ({ ...material })) }
}
