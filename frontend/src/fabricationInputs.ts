export type ShrinkageKind = 'linear' | 'volumetric'

function numberInput(raw: string, label: string): number {
  const text = raw.trim()
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text)) {
    throw new Error(`Enter a finite number for ${label}.`)
  }
  const value = Number(text)
  if (!Number.isFinite(value)) throw new Error(`Enter a finite number for ${label}.`)
  return value
}

function resolutionInput(raw: string, minimum: number): number {
  const resolution = numberInput(raw, 'sampling resolution')
  if (!Number.isSafeInteger(resolution) || resolution < minimum) {
    throw new Error(`Sampling resolution must be a whole number of at least ${minimum}.`)
  }
  return resolution
}

export function wallRequest(minimum: string, resolution: string) {
  const result: { resolution: number; process_minimum?: number } = {
    resolution: resolutionInput(resolution, 8),
  }
  if (minimum.trim()) {
    const value = numberInput(minimum, 'minimum wall thickness')
    if (value <= 0) throw new Error('Minimum wall thickness must be greater than zero, in mm, or left blank.')
    result.process_minimum = value
  }
  return result
}

export function shrinkageRequest(percent: string, kind: string, resolution: string) {
  if (kind !== 'linear' && kind !== 'volumetric') {
    throw new Error('Select linear or volumetric, as stated by your material data.')
  }
  const value = numberInput(percent, 'cure shrinkage percentage')
  if (value < 0 || value >= 100) throw new Error('Cure shrinkage must be at least 0% and less than 100%.')
  return { shrinkage: value / 100, kind, resolution: resolutionInput(resolution, 2) }
}

export interface WallReport {
  minWall: number | null
  spacing: number
  resolvableBelow: number
  measurable: boolean
  ridgeSamples: number
  resolution: number
  location: number[] | null
  caveat: string
  processMinimum?: number
  certifies?: boolean
}

export function readWallReport(value: unknown): WallReport {
  if (!value || typeof value !== 'object') throw new Error('The wall check returned an unreadable report.')
  const report = value as WallReport
  const positive = (n: unknown) => typeof n === 'number' && Number.isFinite(n) && n > 0
  if (!(report.minWall === null || (typeof report.minWall === 'number' && Number.isFinite(report.minWall) && report.minWall >= 0))
    || !positive(report.spacing) || !positive(report.resolvableBelow)
    || typeof report.measurable !== 'boolean' || typeof report.caveat !== 'string'
    || !Number.isSafeInteger(report.resolution) || report.resolution < 8
    || !Number.isSafeInteger(report.ridgeSamples) || report.ridgeSamples < 0
    || !(report.location === null || (Array.isArray(report.location) && report.location.length === 3
      && report.location.every((n) => typeof n === 'number' && Number.isFinite(n))))
    || (report.processMinimum !== undefined && !positive(report.processMinimum))
    || (report.certifies !== undefined && typeof report.certifies !== 'boolean')) {
    throw new Error('The wall check returned incomplete or non-finite measurements. Run the check again.')
  }
  return report
}

export function wallVerdict(report: WallReport): { title: string; tone: 'neutral' | 'warning' } {
  if (report.minWall === null) return { title: 'Inconclusive: no wall sample found', tone: 'warning' }
  if (!report.measurable) return { title: 'Inconclusive: wall measurement is below the sampling limit', tone: 'warning' }
  if (report.processMinimum === undefined) return { title: 'Sampled wall thickness', tone: 'neutral' }
  if (report.processMinimum < report.resolvableBelow) {
    return { title: 'Inconclusive: the requested minimum is below the sampling limit', tone: 'warning' }
  }
  if (report.minWall < report.processMinimum) return { title: 'A wall below your minimum was found', tone: 'warning' }
  if (report.certifies === true) return { title: 'No thin wall detected at sampled resolution', tone: 'neutral' }
  return { title: 'Inconclusive: this check did not establish the requested minimum', tone: 'warning' }
}

export interface FabricationDocument {
  epoch: number
  projectId: string | null
  nodes: object
  rootId: string | null
  status: string
}

/** Epoch changes reject undo immediately, even before its new nodes arrive. */
export function sameFabricationDocument(before: FabricationDocument, now: FabricationDocument): boolean {
  return before.epoch === now.epoch && before.projectId !== null && before.projectId === now.projectId
    && before.nodes === now.nodes && before.rootId === now.rootId
    && before.status === 'connected' && now.status === 'connected'
}
