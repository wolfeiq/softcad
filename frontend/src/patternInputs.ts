import type { FeatureNodeData, OccurrenceStep, ParamValue } from './types'

export type PatternKind = 'LinearPattern' | 'CircularPattern'
export const PATTERN_WORK_LIMIT = 64
const FLOAT_MIN = 2 ** -126
const FLOAT_MAX = (2 - 2 ** -23) * 2 ** 127
export const isPattern = (type: string): type is PatternKind => type === 'LinearPattern' || type === 'CircularPattern'
const metadataTypes = new Set(['FixedSupport', 'AppliedLoad', 'AppliedPressure', 'Gravity', 'ObstacleContact', 'SelfContact', 'RigidInclusion'])
export const patternDefaults = (kind: PatternKind): Record<string, ParamValue> => kind === 'LinearPattern'
  ? { count: 3, direction: [1, 0, 0], spacing: 20 }
  : { count: 4, center: [0, 0, 0], axis: 'z' }

function representable(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && (value === 0 || (Math.abs(value) >= FLOAT_MIN && Math.abs(value) <= FLOAT_MAX))
}

export function patternParamIssue(kind: PatternKind, params: Record<string, ParamValue>): string | null {
  const { count } = params
  if (typeof count !== 'number' || !Number.isSafeInteger(count) || count < 1) return 'Copy count must be a whole number of at least 1, including the original.'
  const vector = params[kind === 'LinearPattern' ? 'direction' : 'center']
  if (!Array.isArray(vector) || vector.length !== 3 || !vector.every(representable)) return 'Enter three finite coordinates. Nonzero values must fit the field numeric range (about 1.18e-38 to 3.40e38 in magnitude).'
  if (kind === 'CircularPattern') return ['x', 'y', 'z'].includes(String(params.axis)) ? null : 'Choose the x, y or z rotation axis.'
  if (vector.every(value => value === 0)) return 'Direction must have at least one nonzero component.'
  if (!representable(params.spacing)) return 'Spacing must be finite and fit the field numeric range (zero and negative spacing are allowed).'
  if (!representable(params.spacing * (count - 1))) return 'The furthest copy offset is outside the field numeric range. Reduce count or change spacing.'
  return null
}

export function patternSourceIssue(nodes: Record<string, FeatureNodeData>, inputId: string): string | null {
  const seen = new Set<string>()
  const visit = (id: string): string | null => {
    if (seen.has(id)) return null
    seen.add(id)
    const node = nodes[id]
    if (!node) return 'Choose an existing input feature.'
    if (metadataTypes.has(node.type)) return `The input contains ${node.name || node.type} (${node.type}). Copying supports, loads, contacts or rigid inclusions is not supported yet. Pattern the geometry first, then add these features afterward.`
    for (const child of node.inputs) { const issue = visit(child); if (issue) return issue }
    return null
  }
  return visit(inputId)
}

/** Count each evaluation edge, including reused sources; do not enumerate copies. */
export function patternGraphIssue(nodes: Record<string, FeatureNodeData>): string | null {
  const memo = new Map<string, { work: number; patterned: boolean }>()
  const cost = (id: string, ancestors: Set<string>): { work: number; patterned: boolean } => {
    if (memo.has(id)) return memo.get(id)!
    const node = nodes[id]
    if (!node || ancestors.has(id)) return { work: Infinity, patterned: false }
    const next = new Set(ancestors).add(id)
    const children = node.inputs.map(child => cost(child, next))
    const source = children.length ? children.reduce((sum, child) => sum + child.work, 0) : 1
    const result = { work: isPattern(node.type) ? Number(node.params.count) * source : source,
      patterned: isPattern(node.type) || children.some(child => child.patterned) }
    memo.set(id, result)
    return result
  }
  for (const node of Object.values(nodes)) {
    const result = cost(node.id, new Set())
    if (result.patterned && result.work > PATTERN_WORK_LIMIT) return `This would exceed the interactive pattern limit of ${PATTERN_WORK_LIMIT} expanded leaf evaluations. Nested counts multiply; combined or reused inputs add work. Reduce this count or a surrounding pattern count. This is a conservative resource limit, not a physical accuracy or memory guarantee.`
  }
  return null
}

export function occurrencePathIssue(nodes: Record<string, FeatureNodeData>, rootId: string | null, leafId: string, path: unknown): string | null {
  if (!Array.isArray(path) || !path.every(step => step && typeof step.pattern_id === 'string' && Number.isSafeInteger(step.index) && step.index >= 0)) return 'The saved occurrence path is invalid.'
  for (const step of path as OccurrenceStep[]) {
    const pattern = nodes[step.pattern_id]
    if (!pattern || !isPattern(pattern.type) || step.index >= Number(pattern.params.count)) return 'A saved copy no longer exists after the pattern changed.'
  }
  const reaches = (id: string, position: number, seen: Set<string>): boolean => {
    if (seen.has(id)) return false
    const node = nodes[id]
    if (!node) return false
    if (id === leafId && !node.inputs.length) return position === path.length
    const next = new Set(seen).add(id)
    if (isPattern(node.type)) {
      const step = path[position] as OccurrenceStep | undefined
      return step?.pattern_id === id && node.inputs.some(child => reaches(child, position + 1, next))
    }
    return node.inputs.some(child => reaches(child, position, next))
  }
  return rootId && reaches(rootId, 0, new Set()) ? null : 'The saved occurrence path no longer reaches this source in the current output.'
}
