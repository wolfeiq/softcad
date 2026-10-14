import type { AnalysisSeries, FeatureNodeData } from './types'

export interface RodInputs {
  axis: string
  segments: string
  maxSteps: string
}

// api/ws.py:ROD_SEGMENTS and _run_rod; sim/rod.py requires three nodes
// to bend, so the smallest valid discretization has two segments.
export const DEFAULT_ROD_INPUTS: RodInputs = { axis: 'z', segments: '24', maxSteps: '400' }

export function buildRodRequest(input: RodInputs): {
  params?: { axis: 'x' | 'y' | 'z'; segments: number; max_steps: number }
  error?: string
} {
  if (input.axis !== 'x' && input.axis !== 'y' && input.axis !== 'z') {
    return { error: 'Choose the straight length axis: X, Y or Z.' }
  }
  const segments = Number(input.segments)
  if (!input.segments.trim() || !Number.isSafeInteger(segments) || segments < 2) {
    return { error: 'Use a whole number of at least 2 segments. A rod needs three nodes to bend.' }
  }
  const steps = Number(input.maxSteps)
  if (!input.maxSteps.trim() || !Number.isSafeInteger(steps) || steps < 1) {
    return { error: 'Maximum solver steps must be a positive whole number.' }
  }
  return { params: { axis: input.axis, segments, max_steps: steps } }
}

/** Match the document's root traversal: rolled-back/unconnected loads do
 * not drive this model. Rod physics supports only these three BC types. */
export function rodSetupIssue(nodes: Record<string, FeatureNodeData>, rootId: string | null): string | null {
  if (!rootId) return 'Open or create a model first.'
  const visited = new Set<string>()
  const stack = [rootId]
  const types = new Set<string>()
  while (stack.length) {
    const id = stack.pop()!
    if (visited.has(id)) continue
    visited.add(id)
    const node = nodes[id]
    if (!node) return 'The model contains a missing feature. Check its feature tree before solving.'
    types.add(node.type)
    stack.push(...node.inputs)
  }
  const unsupported = ['AppliedPressure', 'ObstacleContact', 'SelfContact'].filter((type) => types.has(type))
  if (unsupported.length) {
    return `Rod mode cannot apply ${unsupported.join(', ')}. Use a 3D solve for these boundary conditions; they must not be silently ignored.`
  }
  if (!types.has('FixedSupport')) return 'Add a Fixed support covering at least two centreline nodes, using Materials & loads.'
  if (!types.has('AppliedLoad') && !types.has('Gravity')) return 'Add an Applied load or Gravity using Materials & loads. Chamber pressure is not supported by rod mode.'
  return null
}

export interface RodPlot {
  paths: { name: string; points: string }[]
  width: number
  height: number
  left: number
  right: number
  top: number
  bottom: number
  xMax: number
  yMax: number
}

/** Linear axes, anchored at zero, each curve's own arc coordinates. Refuse
 * malformed samples instead of connecting across a missing/nonfinite result. */
export function rodPlot(series: AnalysisSeries[]): { plot?: RodPlot; error?: string } {
  if (!series.length) return { error: 'No centreline samples were returned.' }
  let xMax = 0
  let yMax = 0
  for (const entry of series) {
    if (entry.xs.length !== entry.ys.length || entry.xs.length < 2) {
      return { error: 'The centreline samples are incomplete; the curve cannot be drawn.' }
    }
    for (let i = 0; i < entry.xs.length; i += 1) {
      const x = entry.xs[i]
      const y = entry.ys[i]
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || (i > 0 && x <= entry.xs[i - 1])) {
        return { error: 'The centreline contains invalid arc lengths or deflections; the curve cannot be drawn.' }
      }
      xMax = Math.max(xMax, x)
      yMax = Math.max(yMax, y)
    }
  }
  const width = 400
  const height = 230
  const left = 54
  const right = 382
  const top = 24
  const bottom = 178
  return { plot: {
    width, height, left, right, top, bottom, xMax, yMax,
    paths: series.map((entry) => ({
      name: entry.name,
      points: entry.xs.map((x, i) => `${left + (x / xMax) * (right - left)},${bottom - (yMax ? entry.ys[i] / yMax : 0) * (bottom - top)}`).join(' '),
    })),
  } }
}
