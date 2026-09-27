import type { FeatureNodeData } from './types'

export type Dimensions = [number, number, number]
export type DimensionGroup = 'hull' | 'cavity'

export interface GuidedSwimmer {
  hull: FeatureNodeData
  cavity: FeatureNodeData
  tail: FeatureNodeData
  material: FeatureNodeData
  hullSize: Dimensions
  cavitySize: Dimensions
}

const TAIL_SIZE: Dimensions = [26, 32, 8]
const TAIL_CENTER: Dimensions = [-49, 0, -8]
const SEED_NODES = [
  ['Box', 'Hull exterior (mm)'],
  ['Box', 'Sealed air cavity (mm)'],
  ['Boolean', 'Hollow hull'],
  ['Box', 'Tail fin (mm)'],
  ['Boolean', 'Hull and tail'],
  ['MaterialAssign', 'Ecoflex 00-30 (datasheet)'],
] as const

function vector(value: unknown): value is Dimensions {
  return Array.isArray(value) && value.length === 3
    && value.every((number) => typeof number === 'number' && Number.isFinite(number))
}

function sameVector(value: unknown, expected: Dimensions): boolean {
  return vector(value) && value.every((number, index) => number === expected[index])
}

function sameInputs(node: FeatureNodeData, expected: string[]): boolean {
  return node.inputs.length === expected.length && node.inputs.every((id, index) => id === expected[index])
}

function onlyParams(node: FeatureNodeData, expected: string[]): boolean {
  const keys = Object.keys(node.params)
  return keys.length === expected.length && expected.every((key) => keys.includes(key))
}

/** Basic geometry checks, not material strength or manufacturing limits. */
export function validateGuidedSizes(hull: Dimensions, cavity: Dimensions): string | null {
  if (![...hull, ...cavity].every((number) => Number.isFinite(number) && number > 0)) {
    return 'Enter a finite dimension greater than zero.'
  }
  const labels = ['length', 'width', 'height']
  for (let axis = 0; axis < 3; axis++) {
    if (cavity[axis] >= hull[axis]) {
      return 'Air cavity ' + labels[axis] + ' must be smaller than hull ' + labels[axis] + ' to keep a closed wall.'
    }
  }

  // The guided editor keeps the starter fin fixed. Require actual overlap
  // with the shell, rather than choosing an arbitrary dimension minimum.
  const low = hull.map((size, axis) => Math.max(-size / 2, TAIL_CENTER[axis] - TAIL_SIZE[axis] / 2))
  const high = hull.map((size, axis) => Math.min(size / 2, TAIL_CENTER[axis] + TAIL_SIZE[axis] / 2))
  if (low.some((value, axis) => value >= high[axis])) {
    return 'These dimensions disconnect the tail from the hull. Keep them joined, or reposition the tail in Advanced CAD.'
  }
  if (low.every((value, axis) => value >= -cavity[axis] / 2 && high[axis] <= cavity[axis] / 2)) {
    return 'These dimensions leave the tail inside the air cavity without touching the hull. Reposition it in Advanced CAD.'
  }
  return null
}

/** Only the exact swimmer starter graph has the meaning these controls claim.
 * Dimensions and material may change; other edits belong in Advanced CAD. */
export function recognizeGuidedSwimmer(
  nodes: Record<string, FeatureNodeData>, order: string[], rootId: string | null,
): { model: GuidedSwimmer | null; reason: string | null } {
  const otherDesign = 'This design uses a different shape or feature setup. You can check its flotation, or open Advanced CAD to edit it.'
  if (order.length !== 6 || new Set(order).size !== 6 || Object.keys(nodes).length !== 6) {
    return { model: null, reason: otherDesign }
  }
  const ordered = order.map((id) => nodes[id])
  if (ordered.some((node, index) => !node || node.id !== order[index]
      || node.type !== SEED_NODES[index][0] || node.name !== SEED_NODES[index][1])) {
    return { model: null, reason: otherDesign }
  }
  const [hull, cavity, shell, tail, body, material] = ordered
  if (rootId !== material.id
      || !sameInputs(hull, []) || !sameInputs(cavity, []) || !sameInputs(tail, [])
      || !sameInputs(shell, [hull.id, cavity.id]) || !sameInputs(body, [shell.id, tail.id])
      || !sameInputs(material, [body.id]) || shell.params.op !== 'subtract' || body.params.op !== 'union'
      || !onlyParams(hull, ['size', 'center']) || !onlyParams(cavity, ['size', 'center'])
      || !onlyParams(tail, ['size', 'center']) || !onlyParams(shell, ['op']) || !onlyParams(body, ['op'])
      || !onlyParams(material, ['preset']) || typeof material.params.preset !== 'string' || !material.params.preset) {
    return { model: null, reason: otherDesign }
  }
  if (!sameVector(hull.params.center, [0, 0, 0]) || !sameVector(cavity.params.center, [0, 0, 0])
      || !sameVector(tail.params.size, TAIL_SIZE) || !sameVector(tail.params.center, TAIL_CENTER)) {
    return { model: null, reason: 'The hull, cavity or tail has been repositioned or reshaped. Use Advanced CAD to edit this design; you can still check its flotation.' }
  }
  if (!vector(hull.params.size) || !vector(cavity.params.size)) {
    return { model: null, reason: 'The dimensions need attention in Advanced CAD before using the guided editor.' }
  }
  const reason = validateGuidedSizes(hull.params.size, cavity.params.size)
  if (reason) return { model: null, reason }
  return { model: { hull, cavity, tail, material, hullSize: hull.params.size, cavitySize: cavity.params.size }, reason: null }
}

export function dimensionEdit(model: GuidedSwimmer, group: DimensionGroup, axis: number, raw: string):
  { size: Dimensions; error: null } | { size: null; error: string } {
  const value = raw.trim() ? Number(raw) : NaN
  if (!Number.isFinite(value) || value <= 0) return { size: null, error: 'Enter a finite dimension greater than zero.' }
  if (!Number.isInteger(axis) || axis < 0 || axis > 2) return { size: null, error: 'Unknown dimension.' }
  const size: Dimensions = [...(group === 'hull' ? model.hullSize : model.cavitySize)]
  size[axis] = value
  const error = validateGuidedSizes(group === 'hull' ? size : model.hullSize,
    group === 'cavity' ? size : model.cavitySize)
  return error ? { size: null, error } : { size, error: null }
}

export function wallThicknesses(model: GuidedSwimmer): Dimensions {
  return model.hullSize.map((size, axis) => (size - model.cavitySize[axis]) / 2) as Dimensions
}
