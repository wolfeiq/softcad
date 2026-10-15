import type { MoldRecipe } from './types'

export interface MoldFields {
  axis: MoldRecipe['axis']
  position: string
  wall: string
  offset: string
  resolution: string
  seatClearance: string
  pinRadius: string
  pinHeight: string
  pinClearance: string
  pins: [string, string][]
}

export function moldFields(recipe?: MoldRecipe): MoldFields {
  return {
    axis: recipe?.axis ?? 'z', position: String(recipe?.position_mm ?? 0), wall: String(recipe?.wall_mm ?? 8),
    offset: String(recipe?.cavity_offset_mm ?? 0.2), resolution: String(recipe?.resolution ?? 72),
    seatClearance: String(recipe?.seat_clearance_mm ?? 0.15), pinRadius: String(recipe?.pins.radius_mm ?? 2),
    pinHeight: String(recipe?.pins.height_mm ?? 8), pinClearance: String(recipe?.pins.clearance_mm ?? 0.15),
    pins: recipe?.pins.centres_uv_mm.map(([u, v]) => [String(u), String(v)]) ?? [],
  }
}

export const planeAxes = (axis: MoldRecipe['axis']): [string, string] => axis === 'x' ? ['y', 'z'] : axis === 'y' ? ['x', 'z'] : ['x', 'y']
export const pinCentres = (recipe: MoldRecipe): [number, number, number][] => recipe.pins.centres_uv_mm.map(([u, v]) =>
  recipe.axis === 'x' ? [recipe.position_mm, u, v] : recipe.axis === 'y' ? [u, recipe.position_mm, v] : [u, v, recipe.position_mm])

const coordinate = (value: number, label: string) => {
  if (!Number.isFinite(value) || value !== 0 && (Math.abs(value) < 2 ** -126 || Math.abs(value) > (2 - 2 ** -23) * 2 ** 127)) {
    throw new Error(`${label} must be zero or fit the field numeric range (about 1.18e-38 to 3.40e38 in magnitude).`)
  }
  return value
}

export function buildMoldRecipe(fields: MoldFields): MoldRecipe {
  const numeric = (text: string, label: string) => {
    if (!text.trim() || !Number.isFinite(Number(text))) throw new Error(`${label} must be a finite number.`)
    return coordinate(Number(text), label)
  }
  const positive = (text: string, label: string, allowZero = false) => {
    const value = numeric(text, label)
    if (value < 0 || !allowZero && value === 0) throw new Error(`${label} must be ${allowZero ? 'zero or positive' : 'positive'}.`)
    return value
  }
  if (!['x', 'y', 'z'].includes(fields.axis)) throw new Error('Choose the x, y or z mold parting axis.')
  const resolution = numeric(fields.resolution, 'Mold samples per axis')
  if (!Number.isInteger(resolution) || resolution < 8 || resolution > 96) throw new Error('Mold samples per axis must be an integer from 8 to 96. This is an interactive workload limit.')
  if (fields.pins.length > 32) throw new Error('At most 32 registration pins can be saved. This is an interactive workload limit.')
  const recipe: MoldRecipe = {
    axis: fields.axis, position_mm: numeric(fields.position, 'Mold parting position'), wall_mm: positive(fields.wall, 'Mold block wall'),
    cavity_offset_mm: numeric(fields.offset, 'Cavity offset'), resolution, seat_clearance_mm: positive(fields.seatClearance, 'Insert seat clearance', true),
    pins: {
      centres_uv_mm: fields.pins.map(([u, v], i) => [numeric(u, `Pin ${i + 1} ${planeAxes(fields.axis)[0]} position`), numeric(v, `Pin ${i + 1} ${planeAxes(fields.axis)[1]} position`)]),
      radius_mm: positive(fields.pinRadius, 'Pin radius'), height_mm: positive(fields.pinHeight, 'Pin height'),
      clearance_mm: positive(fields.pinClearance, 'Pin socket clearance', true),
    },
  }
  const half = coordinate(recipe.pins.height_mm / 2, 'Pin half-height')
  const socketRadius = coordinate(recipe.pins.radius_mm + recipe.pins.clearance_mm, 'Socket radius')
  const socketHalf = coordinate(half + recipe.pins.clearance_mm, 'Socket half-height')
  const normal = 'xyz'.indexOf(recipe.axis)
  for (const [index, centre] of pinCentres(recipe).entries()) {
    for (const [axis, value] of centre.entries()) {
      for (const extent of axis === normal ? [half, socketHalf] : [recipe.pins.radius_mm, socketRadius]) {
        const lo = coordinate(value - extent, `Pin ${index + 1} minimum ${'xyz'[axis]} extent`)
        const hi = coordinate(value + extent, `Pin ${index + 1} maximum ${'xyz'[axis]} extent`)
        if (!(Math.fround(lo) < Math.fround(value) && Math.fround(value) < Math.fround(hi))) {
          throw new Error(`Pin ${index + 1} dimensions cannot be resolved at this ${'xyz'[axis]} position in field numeric precision. Move it closer to the origin or increase its dimensions.`)
        }
      }
    }
  }
  return recipe
}

export const sameMoldRecipe = (a?: MoldRecipe, b?: MoldRecipe) => a === b || !!a && !!b &&
  a.axis === b.axis && a.position_mm === b.position_mm && a.wall_mm === b.wall_mm &&
  a.cavity_offset_mm === b.cavity_offset_mm && a.resolution === b.resolution && a.seat_clearance_mm === b.seat_clearance_mm &&
  a.pins.radius_mm === b.pins.radius_mm && a.pins.height_mm === b.pins.height_mm && a.pins.clearance_mm === b.pins.clearance_mm &&
  JSON.stringify(a.pins.centres_uv_mm) === JSON.stringify(b.pins.centres_uv_mm)

/** The undercut endpoint inspects the nominal part and this saved draw direction only. */
export const moldUndercutRequest = (recipe: MoldRecipe) => ({ axis: recipe.axis, value: recipe.position_mm })
