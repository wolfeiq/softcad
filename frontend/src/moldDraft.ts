import type { DraftSettings, FabricationSettings, FabricationSettingsWithDraft } from './types'
import { withDraftSettings } from './fabricationSettings.ts'

export interface DraftFields {
  axis: string
  position: string
  degrees: string
  resolution: string
  bounds: 'auto' | 'custom'
  lo: [string, string, string]
  hi: [string, string, string]
}

export function draftFields(settings: FabricationSettings | null): DraftFields {
  const saved = settings?.draft
  return { axis: saved?.axis ?? 'z', position: String(saved?.position_mm ?? 0), degrees: String(saved?.required_degrees ?? 1),
    resolution: String(saved?.resolution ?? 32), bounds: saved?.bounds_mm ? 'custom' : 'auto',
    lo: saved?.bounds_mm?.[0].map(String) as [string, string, string] ?? ['', '', ''],
    hi: saved?.bounds_mm?.[1].map(String) as [string, string, string] ?? ['', '', ''] }
}

export function buildDraftSettings(fields: DraftFields, current: FabricationSettings | null = null): FabricationSettingsWithDraft {
  const numeric = (text: string, label: string, fieldRange = false) => {
    const value = Number(text)
    if (!text.trim() || !Number.isFinite(value)) throw new Error(`${label} must be a finite number.`)
    if (fieldRange && value !== 0 && (Math.abs(value) < 2 ** -126 || Math.abs(value) > (2 - 2 ** -23) * 2 ** 127)) {
      throw new Error(`${label} must be zero or fit the field numeric range (about 1.18e-38 to 3.40e38 in magnitude).`)
    }
    return value
  }
  if (!['x', 'y', 'z'].includes(fields.axis)) throw new Error('Choose the x, y or z parting axis.')
  const position_mm = numeric(fields.position, 'Parting position', true)
  const required_degrees = numeric(fields.degrees, 'Required draft angle')
  if (required_degrees < 0 || required_degrees > 90) throw new Error('Required draft angle must be between 0 and 90 degrees.')
  const resolution = numeric(fields.resolution, 'Samples per axis')
  if (!Number.isInteger(resolution) || resolution < 8 || resolution > 64) throw new Error('Samples per axis must be a whole number from 8 to 64. This bounds the interactive sampling workload.')
  let bounds_mm: DraftSettings['bounds_mm'] = null
  if (fields.bounds === 'custom') {
    const lo = fields.lo.map((value, index) => numeric(value, `Minimum ${'xyz'[index]} bound`, true)) as [number, number, number]
    const hi = fields.hi.map((value, index) => numeric(value, `Maximum ${'xyz'[index]} bound`, true)) as [number, number, number]
    if (lo.some((value, index) => Math.fround(value) >= Math.fround(hi[index]))) throw new Error('Every maximum bound must exceed its minimum at the field’s numeric precision.')
    bounds_mm = [lo, hi]
  }
  return withDraftSettings(current, { axis: fields.axis as 'x' | 'y' | 'z', position_mm, required_degrees, resolution, bounds_mm })
}

export const sameDraftSettings = (a: FabricationSettings | null, b: FabricationSettings | null) =>
  a === b || !!a?.draft && !!b?.draft && a.draft.axis === b.draft.axis &&
  a.draft.position_mm === b.draft.position_mm && a.draft.required_degrees === b.draft.required_degrees &&
  a.draft.resolution === b.draft.resolution && JSON.stringify(a.draft.bounds_mm) === JSON.stringify(b.draft.bounds_mm)

export interface MoldDraftReport {
  kind: 'mold_draft'
  revision_id: string
  settings: FabricationSettingsWithDraft
  status: 'sampled' | 'unknown'
  statistics: { minimum_degrees: number | null; median_degrees: number | null; percentile_degrees: number | null;
    percentile: 5; fraction_below_required: number | null }
  sample_count: number
  valid_normal_count: number
  invalid_normal_count: number
  invalid_field_count: number
  parting_line_count: number
  sampled_threshold_met: boolean | null
  sampling: { resolution: number; bounds_mm: [[number, number, number], [number, number, number]]; spacing_mm: number; gradient_step_mm: number }
  qualification: { certifiable: false; physical_release: 'unknown' }
  notes: string[]
}

/** Validate identity and qualification before presenting a sampled report. */
export function readMoldDraftReport(value: unknown, revisionId: string, settings: FabricationSettings): MoldDraftReport {
  const message = 'The draft check returned incomplete or inconsistent measurements. Run the check again.'
  if (!value || typeof value !== 'object') throw new Error(message)
  const report = value as MoldDraftReport
  const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n)
  const angle = (n: unknown) => n === null || finite(n) && n >= -90 && n <= 90
  const counts = [report.sample_count, report.valid_normal_count, report.invalid_normal_count, report.invalid_field_count, report.parting_line_count]
  if (report.kind !== 'mold_draft' || report.revision_id !== revisionId || !settings.draft || !report.settings?.draft || !sameDraftSettings(report.settings, settings) ||
    !['sampled', 'unknown'].includes(report.status) || !report.statistics || report.statistics.percentile !== 5 ||
    ![report.statistics.minimum_degrees, report.statistics.median_degrees, report.statistics.percentile_degrees].every(angle) ||
    !(report.statistics.fraction_below_required === null || finite(report.statistics.fraction_below_required) && report.statistics.fraction_below_required >= 0 && report.statistics.fraction_below_required <= 1) ||
    !counts.every(n => Number.isSafeInteger(n) && n >= 0) ||
    report.valid_normal_count + report.invalid_normal_count + report.parting_line_count !== report.sample_count ||
    !(report.sampled_threshold_met === null || typeof report.sampled_threshold_met === 'boolean') ||
    report.qualification?.certifiable !== false || report.qualification.physical_release !== 'unknown' ||
    !Array.isArray(report.notes) || !report.notes.every(note => typeof note === 'string') ||
    !report.sampling || report.sampling.resolution !== settings.draft.resolution || !finite(report.sampling.spacing_mm) || report.sampling.spacing_mm <= 0 ||
    !finite(report.sampling.gradient_step_mm) || report.sampling.gradient_step_mm <= 0 || !Array.isArray(report.sampling.bounds_mm) ||
    report.sampling.bounds_mm.length !== 2 || !report.sampling.bounds_mm.every(row => Array.isArray(row) && row.length === 3 && row.every(finite))) throw new Error(message)
  const stats = [report.statistics.minimum_degrees, report.statistics.median_degrees, report.statistics.percentile_degrees, report.statistics.fraction_below_required]
  if ((report.valid_normal_count === 0 ? stats.some(value => value !== null) : stats.some(value => value === null)) ||
    report.status === 'sampled' && (report.valid_normal_count === 0 || report.invalid_normal_count > 0 || report.invalid_field_count > 0 || report.parting_line_count > 0 || report.sampled_threshold_met === null) ||
    report.status === 'unknown' && report.sampled_threshold_met !== null) throw new Error(message)
  return report
}
