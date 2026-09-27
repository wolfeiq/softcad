/** Public analysis parameters use mm for geometry and m for operating depth. */
export const SWIMMER_ANALYSES = [
  { kind: 'mass_properties', label: 'Mass & volume', question: 'How heavy is the undeformed body?' },
  { kind: 'buoyancy', label: 'Submerged buoyancy', question: 'Does it rise or sink when fully submerged?' },
  { kind: 'waterline', label: 'Surface waterline', question: 'How much body sits above the surface?' },
  { kind: 'ballast_trim', label: 'Submerged ballast', question: 'What ballast or buoyancy would make it neutral and upright?' },
  { kind: 'level_trim', label: 'Surface trim', question: 'Where could ballast reduce the tilt of a floating body?' },
  { kind: 'cavity_load', label: 'Sealed cavities at depth', question: 'What external pressure acts on the sealed cavities?' },
] as const

export type SwimmerAnalysisKind = typeof SWIMMER_ANALYSES[number]['kind']

export interface SwimmerInputs {
  water: 'fresh' | 'sea'
  flooded: boolean
  up: 'x' | 'y' | 'z'
  resolution: 'standard' | 'fine'
  depth: string
  separation: string
  station: string
}

type SwimmerRequest =
  | { kind: SwimmerAnalysisKind; params: Record<string, unknown>; error?: never }
  | { error: string; kind?: never; params?: never }

function finiteNumber(value: string): number | null {
  if (!value.trim()) return null
  const number = Number(value)
  return Number.isFinite(number) ? number : null
}

/** Keep validation and unit mapping shared by the control and its checks. */
export function buildSwimmerRequest(kind: SwimmerAnalysisKind, input: SwimmerInputs): SwimmerRequest {
  const params: Record<string, unknown> = {
    resolutions: input.resolution === 'fine' ? [96, 144] : [64, 96],
  }
  if (kind === 'mass_properties') return { kind, params }

  params.water = input.water
  if (kind === 'cavity_load') {
    const depth = finiteNumber(input.depth)
    if (depth === null || depth < 0) return { error: 'Enter a depth in metres, zero or greater. Zero means the surface.' }
    params.depth_m = depth
    return { kind, params }
  }

  params.cavities_flooded = input.flooded
  params.up = { x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] }[input.up]
  if (kind === 'ballast_trim') {
    const separation = finiteNumber(input.separation)
    if (separation === null || separation < 0) return { error: 'Enter an upright margin in millimetres, zero or greater.' }
    params.target_separation_mm = separation
  }
  if (kind === 'level_trim' && input.station.trim()) {
    const station = finiteNumber(input.station)
    if (station === null || station <= 0) return { error: 'Use a positive ballast distance in millimetres, or leave it blank for automatic placement.' }
    params.station_mm = station
  }
  return { kind, params }
}
