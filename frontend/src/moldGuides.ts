import type { MoldRecipe } from './types'
import { pinCentres } from './moldRecipe.ts'

export type Point3 = [number, number, number]
export interface MoldCylinderGuide {
  id: string; label: string; kind: 'pin' | 'socket' | 'sprue' | 'vent'
  center: Point3; axis: 'x' | 'y' | 'z'; radius: number; length: number
}
export interface MoldGuides {
  cylinders: MoldCylinderGuide[]
  plane: { center: Point3; axis: 'x' | 'y' | 'z'; size: [number, number] } | null
  bounds: [Point3, Point3] | null
  notes: string[]
}

/** Keep this aligned with Scene's rest/deformed choice. Side-by-side views are never rest coordinates. */
export const isNominalMoldView = (nominal: boolean, state: { comparison: unknown; animation: unknown; showSolved: boolean; solve: unknown }) =>
  nominal || (!state.comparison && !state.animation && !(state.showSolved && state.solve))

/** Construction dimensions only: these are not the computed mold's bounds or surfaces. */
export function moldGuides(recipe: MoldRecipe, vertices: Float32Array): MoldGuides {
  const cylinders: MoldCylinderGuide[] = []
  for (const [index, center] of pinCentres(recipe).entries()) {
    cylinders.push({ id: `pin-${index}`, label: `Pin ${index + 1}`, kind: 'pin', center, axis: recipe.axis, radius: recipe.pins.radius_mm, length: recipe.pins.height_mm })
    cylinders.push({ id: `socket-${index}`, label: `Socket ${index + 1}`, kind: 'socket', center, axis: recipe.axis,
      radius: recipe.pins.radius_mm + recipe.pins.clearance_mm, length: recipe.pins.height_mm + 2 * recipe.pins.clearance_mm })
  }
  for (const [index, channel] of (recipe.channels ?? []).entries()) cylinders.push({ id: channel.id,
    label: `Channel ${index + 1}${channel.label ? `: ${channel.label}` : ''}`, kind: channel.role,
    center: [...channel.center_xyz_mm], axis: channel.axis, radius: channel.radius_mm, length: channel.total_length_mm })
  const lo: Point3 = [Infinity, Infinity, Infinity], hi: Point3 = [-Infinity, -Infinity, -Infinity]
  const expand = (point: Point3) => point.forEach((value, axis) => { lo[axis] = Math.min(lo[axis], value); hi[axis] = Math.max(hi[axis], value) })
  for (let at = 0; at < vertices.length; at += 3) expand([vertices[at], vertices[at + 1], vertices[at + 2]])
  const notes: string[] = []
  const renderable = cylinders.filter(cylinder => {
    const values = [...cylinder.center, cylinder.radius, cylinder.length]
    if (values.some(value => !Number.isFinite(Math.fround(value)))) {
      notes.push(`${cylinder.label} exceeds viewport numeric range; inspect its saved dimensions.`)
      return false
    }
    const axis = 'xyz'.indexOf(cylinder.axis)
    expand(cylinder.center.map((value, i) => value - (i === axis ? cylinder.length / 2 : cylinder.radius)) as Point3)
    expand(cylinder.center.map((value, i) => value + (i === axis ? cylinder.length / 2 : cylinder.radius)) as Point3)
    return true
  })
  if ([...lo, ...hi].some(value => !Number.isFinite(value))) return { cylinders: renderable, plane: null, bounds: null, notes }
  const normal = 'xyz'.indexOf(recipe.axis)
  const transverse = [0, 1, 2].filter(axis => axis !== normal)
  const center = lo.map((value, i) => value / 2 + hi[i] / 2) as Point3
  center[normal] = recipe.position_mm
  const size = transverse.map(axis => Math.max(1, hi[axis] - lo[axis] + 2 * recipe.wall_mm)) as [number, number]
  // The plane is a finite visual guide; it is not the actual mold block boundary.
  const plane = size.every(value => Number.isFinite(Math.fround(value))) ? { center, axis: recipe.axis, size } : null
  if (!plane) notes.push('Parting-plane guide exceeds viewport numeric range; inspect the saved plane position.')
  if (plane) {
    expand(center.map((value, i) => value - (i === normal ? 0 : size[transverse.indexOf(i)] / 2)) as Point3)
    expand(center.map((value, i) => value + (i === normal ? 0 : size[transverse.indexOf(i)] / 2)) as Point3)
  }
  return { cylinders: renderable, plane, bounds: [lo, hi], notes }
}
