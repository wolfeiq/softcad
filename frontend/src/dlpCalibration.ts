import type { DlpRecipe } from './types'

export interface DlpFields {
  printer: string; resin: string; process: string; source: string
  unit: '' | DlpRecipe['modulus_unit']; csv: string; spacing: string; measured: boolean
}
export function dlpFields(recipe?: DlpRecipe): DlpFields {
  return { printer: recipe?.printer ?? '', resin: recipe?.resin ?? '', process: recipe?.process ?? '', source: recipe?.source ?? '',
    unit: recipe?.modulus_unit ?? '', csv: recipe?.csv ?? '', spacing: recipe ? String(recipe.spacing_mm) : '', measured: !!recipe }
}
export function buildDlpRecipe(fields: DlpFields): DlpRecipe {
  for (const name of ['printer', 'resin', 'process', 'source'] as const) {
    if (!fields[name].trim() || fields[name].trim().length > 240 || /[\p{Cc}\p{Cf}\p{Cs}]/u.test(fields[name])) throw new Error(`Enter ${name} (1–240 characters, without control characters).`)
  }
  if (!['Pa', 'kPa', 'MPa'].includes(fields.unit)) throw new Error('Choose the modulus unit stated by your measurements.')
  if (!fields.measured) throw new Error('Confirm that the CSV contains measured data for this printer, resin and process.')
  if (!fields.csv.trim() || new TextEncoder().encode(fields.csv).length > 65_536) throw new Error('Provide a calibration CSV up to 64 KiB.')
  if (!/^[+]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(fields.spacing.trim()) || !Number.isFinite(Number(fields.spacing)) || Number(fields.spacing) <= 0) throw new Error('Enter a positive finite voxel pitch in mm.')
  return { printer: fields.printer.trim(), resin: fields.resin.trim(), process: fields.process.trim(), source: fields.source.trim(),
    modulus_unit: fields.unit as DlpRecipe['modulus_unit'], csv: fields.csv, provenance: 'measured_user_declared', spacing_mm: Number(fields.spacing) }
}
export function sameDlpRecipe(a?: DlpRecipe | null, b?: DlpRecipe | null): boolean {
  return !!a && !!b && (['printer', 'resin', 'process', 'source', 'modulus_unit', 'csv', 'provenance', 'spacing_mm'] as const).every(key => a[key] === b[key])
}
export interface DlpPreview {
  kind: 'dlp_calibration_preview'; revision_id: string; recipe: DlpRecipe
  calibration: { moduli_pa: number[]; levels: number[]; range_pa: [number, number]; source_sha256: string; calibration_sha256: string; physical_validation: 'unknown' }
}
export function readDlpPreview(value: unknown, recipe: DlpRecipe, revision: string): DlpPreview {
  const p = value as DlpPreview | null
  const c = p?.calibration
  if (!p || p.kind !== 'dlp_calibration_preview' || p.revision_id !== revision || !sameDlpRecipe(p.recipe, recipe) || !c ||
    !Array.isArray(c.moduli_pa) || c.moduli_pa.length < 2 || c.moduli_pa.length > 256 || !c.moduli_pa.every(n => Number.isFinite(n) && n > 0) ||
    new Set(c.moduli_pa).size !== c.moduli_pa.length || !Array.isArray(c.levels) || c.levels.length !== c.moduli_pa.length ||
    !c.levels.every(n => Number.isInteger(n) && n >= 0 && n <= 255) || !Array.isArray(c.range_pa) || c.range_pa.length !== 2 ||
    c.range_pa[0] !== Math.min(...c.moduli_pa) || c.range_pa[1] !== Math.max(...c.moduli_pa) ||
    !/^[a-f0-9]{64}$/.test(c.source_sha256) || !/^[a-f0-9]{64}$/.test(c.calibration_sha256) || c.physical_validation !== 'unknown') {
    throw new Error('The calibration preview is incomplete or belongs to different inputs. Review it again.')
  }
  return structuredClone(p)
}
