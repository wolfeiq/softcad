/// <reference types="node" />
import assert from 'node:assert/strict'
import { buildRodRequest, DEFAULT_ROD_INPUTS, rodPlot, rodSetupIssue } from './rodInputs.ts'
import type { FeatureNodeData } from './types'

assert.deepEqual(buildRodRequest(DEFAULT_ROD_INPUTS).params, { axis: 'z', segments: 24, max_steps: 400 })
assert.deepEqual(buildRodRequest({ axis: 'x', segments: '2', maxSteps: '1' }).params, { axis: 'x', segments: 2, max_steps: 1 })
for (const bad of ['', ' ', 'NaN', 'Infinity', '-Infinity', '0', '-1', '2.5', '1e999', '9007199254740992']) {
  assert.ok(buildRodRequest({ ...DEFAULT_ROD_INPUTS, segments: bad }).error)
  assert.ok(buildRodRequest({ ...DEFAULT_ROD_INPUTS, maxSteps: bad }).error)
}
assert.ok(buildRodRequest({ ...DEFAULT_ROD_INPUTS, segments: '1' }).error)
assert.ok(buildRodRequest({ ...DEFAULT_ROD_INPUTS, axis: 'unknown' }).error)

const node = (id: string, type: string, inputs: string[] = []): FeatureNodeData => ({ id, type, inputs, name: id, params: {} })
const nodes = {
  box: node('box', 'Box'),
  clamp: node('clamp', 'FixedSupport', ['box']),
  load: node('load', 'AppliedLoad', ['clamp']),
  pressure: node('pressure', 'AppliedPressure', ['load']),
}
assert.equal(rodSetupIssue(nodes, 'load'), null, 'an unconnected pressure must not disqualify the active model')
assert.match(rodSetupIssue(nodes, 'pressure') ?? '', /cannot apply AppliedPressure/)
assert.match(rodSetupIssue(nodes, 'clamp') ?? '', /Applied load or Gravity/)
assert.match(rodSetupIssue(nodes, 'box') ?? '', /Fixed support/)
assert.ok(rodSetupIssue(nodes, null))
assert.match(rodSetupIssue(nodes, 'missing') ?? '', /missing feature/)
for (const unsupported of ['ObstacleContact', 'SelfContact']) {
  assert.match(rodSetupIssue({ ...nodes, extra: node('extra', unsupported, ['load']) }, 'extra') ?? '', /cannot apply/)
}
assert.equal(rodSetupIssue({ ...nodes, weight: node('weight', 'Gravity', ['clamp']) }, 'weight'), null)

const linear = rodPlot([{ name: 'line', xs: [0, 5, 10], ys: [0, 2, 4] }]).plot!
const points = linear.paths[0].points.split(' ').map((point) => point.split(',').map(Number))
assert.equal(points[1][0], (linear.left + linear.right) / 2)
assert.equal(points[1][1], (linear.top + linear.bottom) / 2, 'midpoint must be linear, not logarithmic')
const zero = rodPlot([{ name: 'rest', xs: [0, 10], ys: [0, 0] }]).plot!
assert.equal(zero.yMax, 0)
assert.ok(zero.paths[0].points.split(' ').every((point) => Number(point.split(',')[1]) === zero.bottom))
const ownXs = rodPlot([{ name: 'a', xs: [0, 10], ys: [0, 4] }, { name: 'b', xs: [0, 5], ys: [0, 2] }]).plot!
assert.equal(Number(ownXs.paths[1].points.split(' ')[1].split(',')[0]), (ownXs.left + ownXs.right) / 2)
for (const series of [
  [], [{ name: 'short', xs: [0], ys: [0] }], [{ name: 'mismatch', xs: [0, 1], ys: [0] }],
  [{ name: 'nan', xs: [0, 1], ys: [0, NaN] }], [{ name: 'infinite', xs: [0, Infinity], ys: [0, 1] }],
  [{ name: 'backwards', xs: [1, 0], ys: [0, 1] }], [{ name: 'coincident', xs: [0, 0], ys: [0, 1] }],
  [{ name: 'negative', xs: [0, 1], ys: [0, -1] }],
]) assert.ok(rodPlot(series).error)
const huge = rodPlot([{ name: 'finite extremes', xs: [0, 1e308], ys: [0, 1e308] }]).plot!
assert.doesNotMatch(huge.paths[0].points, /NaN|Infinity/)
console.log('rod inputs, applicability and linear chart: passed')
