import type { HttpJob } from './store.ts'

export const materialNumber = (value: number | null | undefined) => typeof value === 'number' && Number.isFinite(value)
  ? (Math.abs(value) >= 1e8 || (value !== 0 && Math.abs(value) < 1e-4) ? value.toExponential(5) : value.toLocaleString(undefined, { maximumSignificantDigits: 6 })) : 'Unknown'

export type MaterialProvenance = 'unknown' | 'measured' | 'synthetic' | 'literature'
export const sourceLabel = (value: MaterialProvenance) => ({ measured: 'User-declared measurements', synthetic: 'Synthetic supplied data', literature: 'Literature supplied data', unknown: 'Supplied data (source unknown)' })[value]
export type StressUnit = 'Pa' | 'kPa' | 'MPa'
export const metadataLabels = {
  specimen_geometry: 'Specimen geometry and dimensions', equipment: 'Test equipment', calibration: 'Calibration',
  cure: 'Cure and preparation', uncertainty: 'Measurement uncertainty', source_reference: 'Source reference', notes: 'Notes',
} as const
export type BatchMetadata = Partial<Record<keyof typeof metadataLabels, string | null>> & { temperature_c?: number | null }
export interface BatchInput {
  name: string; csv: string; stress_unit: StressUnit; stretch_unit: 'ratio'; provenance: MaterialProvenance
  metadata: BatchMetadata; parent_revision_id: string | null
}
export interface BatchRow {
  row_number: number; original: Record<string, string>; stretch: number | null; stress_pa: number | null
  mode: string; specimen_id: string; included: boolean; exclusion_reason: string; errors: string[]
}
export interface BatchPreview { valid: boolean; errors: string[]; source_hash: string; rows: BatchRow[]; included_count: number; excluded_count: number }
export interface BatchSummary {
  schema_version: 1; id: string; batch_id: string; name: string; parent_revision_id: string | null; created_at: string
  source_hash: string; content_hash: string; included_count: number; excluded_count: number
}
export interface MaterialBatch extends BatchSummary {
  source: Omit<BatchInput, 'name' | 'parent_revision_id'>; rows: BatchRow[]
}
export interface FitOptions {
  model: 'neo_hookean' | 'yeoh' | 'ogden'; ogden_terms: 1 | 2 | 3; starts: number; seed: number; nu: number | null; rho_kg_m3: number | null
}
export interface FitPrediction {
  row_number: number; mode: string; specimen_id: string; stretch: number; measured_pa: number; predicted_pa: number | null; residual_pa: number | null
}
export interface MaterialFit {
  schema_version: 1; id: string; name: string; created_at: string; batch_revision_id: string; dataset_hash: string; options: FitOptions
  software_version: string; origin: 'local' | 'imported'; imported_from_hash: string | null; coefficients: Record<string, number>
  youngs_modulus_pa: number | null; modes: string[]; stretch_ranges: Record<string, [number, number]>
  diagnostics: {
    residual_pa: number | null; relative_residual: number | null; uncertainty: Record<string, number | null>; well_determined: Record<string, boolean>
    start_agreement: number | null; degenerate_terms: boolean; at_bounds: boolean; redundant_terms: boolean
    failure_reason: string | null; numerical_checks_passed: boolean
  }
  predictions: FitPrediction[]; physical_validation: 'unknown'; held_out_validation: 'not_performed'; notes: string[]; content_hash: string
}
export interface FitSummary extends Omit<MaterialFit, 'predictions' | 'notes'> { comparison_key: string; comparison_available: boolean }
export interface EvaluationRow {
  row_number: number; mode: string; specimen_id: string; included: boolean; exclusion_reason: string
  stretch: number | null; measured_pa: number | null; predicted_pa: number | null; residual_pa: number | null
  prediction_status: 'computed' | 'excluded' | 'out_of_operational_range' | 'nonfinite'; failure_reason: string | null
  training_coverage: 'in_range' | 'outside_range' | 'unseen_mode' | 'excluded'
}
export interface EvaluationStatistics {
  count: number; rmse_pa: number | null; mae_pa: number | null; bias_pa: number | null; max_abs_error_pa: number | null
  measured_rms_pa: number | null; relative_rmse: number | null; relative_rmse_reason: string | null
}
export interface MaterialEvaluation {
  schema_version: 1; id: string; name: string; created_at: string; software_version: string
  origin: 'local' | 'imported'; imported_from_hash: string | null; fit_id: string; fit_content_hash: string; source_fit_content_hash: string
  training_batch_revision_id: string; training_dataset_hash: string; evaluation_batch_revision_id: string; evaluation_dataset_hash: string
  model: FitOptions['model']; coefficients: Record<string, number>; training_provenance: MaterialProvenance; evaluation_provenance: MaterialProvenance
  rows: EvaluationRow[]
  counts: { total: number; included: number; excluded: number; predicted: number; failed: number; outside_training_range: number; unseen_mode: number }
  statistics: EvaluationStatistics; per_mode: Record<string, EvaluationStatistics>
  overlap: { same_batch_revision: boolean; same_source_hash: boolean; shared_specimen_ids: string[]; matching_included_rows: number }
  physical_validation: 'unknown'; experimental_independence: 'unknown'; notes: string[]; content_hash: string
}
export type EvaluationSummary = Omit<MaterialEvaluation, 'rows'>
export interface MaterialCatalog { catalog_revision_id: string; batches: BatchSummary[]; fits: FitSummary[]; reviewed_fit_ids: string[]; evaluations?: EvaluationSummary[] }
export interface BundlePreview { valid: boolean; errors: string[]; batch_count: number; fit_count: number; evaluation_count?: number; warnings: string[] }

export const materialPath = (projectId: string, path = '') => `/projects/${encodeURIComponent(projectId)}/materials${path}`
async function response<T>(value: Response): Promise<T> {
  if (!value.ok) {
    const body = await value.json().catch(() => null)
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Material request failed (${value.status}). Refresh the catalog and retry.`)
  }
  return value.json()
}
export async function materialRequest<T>(projectId: string, path = '', body?: unknown): Promise<T> {
  return response<T>(await fetch(materialPath(projectId, path), body === undefined ? undefined : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }))
}
export async function fitMaterialBatch(job: HttpJob, body: { name: string; batch_revision_id: string; options: FitOptions; expected_catalog_revision_id: string }) {
  const reply = await fetch(materialPath(job.projectId, '/fits'), {
    method: 'POST', headers: { ...job.headers, 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: job.signal,
  })
  if (!reply.ok) return response<{ catalog_revision_id: string; fit: MaterialFit }>(reply)
  job.accept(reply)
  const value = await reply.json() as { catalog_revision_id: string; fit: MaterialFit }
  if (!job.isCurrent()) throw new DOMException('The design changed or the fit was cancelled.', 'AbortError')
  return value
}
export async function evaluateMaterialFit(job: HttpJob, body: { name: string; fit_id: string; evaluation_batch_revision_id: string; expected_catalog_revision_id: string }) {
  const reply = await fetch(materialPath(job.projectId, '/evaluations'), {
    method: 'POST', headers: { ...job.headers, 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: job.signal,
  })
  if (!reply.ok) return response<{ catalog_revision_id: string; evaluation: MaterialEvaluation }>(reply)
  job.accept(reply)
  const value = await reply.json() as { catalog_revision_id: string; evaluation: MaterialEvaluation }
  if (!job.isCurrent()) throw new DOMException('The design changed or the evaluation was cancelled.', 'AbortError')
  return value
}
export function materialBundleUrl(projectId: string, catalogRevision: string) {
  return `${materialPath(projectId, '/bundle')}?${new URLSearchParams({ expected_catalog_revision_id: catalogRevision })}`
}
export function fitOptions(fields: Record<keyof FitOptions, string>): FitOptions {
  const integer = (key: 'starts' | 'seed' | 'ogden_terms', lo: number, hi: number) => {
    const value = Number(fields[key])
    if (!fields[key].trim() || !Number.isInteger(value) || value < lo || value > hi) throw new Error(`${key.replace('_', ' ')} must be an integer from ${lo} to ${hi}.`)
    return value
  }
  const optional = (key: 'nu' | 'rho_kg_m3') => {
    if (!fields[key].trim()) return null
    const value = Number(fields[key])
    if (!Number.isFinite(value)) throw new Error(`${key === 'nu' ? 'Poisson ratio' : 'Density'} must be finite or left unknown.`)
    if (key === 'nu' && (value <= -1 || value >= 0.5)) throw new Error('Poisson ratio must be greater than −1 and below 0.5.')
    if (key === 'rho_kg_m3' && value <= 0) throw new Error('Density must be positive or left unknown.')
    return value
  }
  if (!['neo_hookean', 'yeoh', 'ogden'].includes(fields.model)) throw new Error('Choose a supported fit model.')
  return { model: fields.model as FitOptions['model'], ogden_terms: integer('ogden_terms', 1, 3) as 1 | 2 | 3,
    starts: integer('starts', 1, 24), seed: integer('seed', 0, 2147483647), nu: optional('nu'), rho_kg_m3: optional('rho_kg_m3') }
}
