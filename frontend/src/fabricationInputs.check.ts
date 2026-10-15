/// <reference types="node" />
import assert from 'node:assert/strict'
import { readWallReport, sameFabricationDocument, shrinkageRequest, wallRequest, wallVerdict } from './fabricationInputs.ts'

assert.deepEqual(wallRequest('', '64'), { resolution: 64 }, 'blank means measure only, not an invented process limit')
assert.deepEqual(wallRequest(' 0.25 ', '80'), { resolution: 80, process_minimum: 0.25 })
for (const value of ['0', '-1', 'NaN', 'Infinity', '-Infinity', '1e999', '0x10']) {
  assert.throws(() => wallRequest(value, '64'), `reject invalid minimum ${value}`)
}
for (const value of ['', ' ', '7', '8.5', '-8', 'NaN', '1e999']) assert.throws(() => wallRequest('1', value))
assert.deepEqual(shrinkageRequest('3', 'volumetric', '96'), { shrinkage: 0.03, kind: 'volumetric', resolution: 96 })
assert.equal(shrinkageRequest('0.1', 'linear', '96').shrinkage, 0.001, 'percent is converted exactly once')
assert.equal(shrinkageRequest('0', 'linear', '96').shrinkage, 0, 'zero is an explicit valid input')
for (const value of ['', ' ', '-1', '100', '101', 'Infinity', 'NaN', '1e999']) {
  assert.throws(() => shrinkageRequest(value, 'linear', '96'))
}
for (const kind of ['', 'unknown', 'Linear']) assert.throws(() => shrinkageRequest('1', kind, '96'))

const report = readWallReport({ minWall: 3, spacing: 0.5, resolvableBelow: 1, measurable: true,
  ridgeSamples: 15, resolution: 64, location: [0, 1, 2], caveat: 'A pass is not proof.', processMinimum: 2, certifies: true })
assert.match(wallVerdict(report).title, /No thin wall detected at sampled resolution/)
assert.match(wallVerdict({ ...report, processMinimum: 0.2, certifies: false }).title, /requested minimum is below/,
  'an unresolved threshold is inconclusive, not a thin-wall failure')
assert.match(wallVerdict({ ...report, minWall: 1.5, certifies: false }).title, /below your minimum/)
assert.match(wallVerdict({ ...report, minWall: 0.5, measurable: false, certifies: false }).title, /measurement is below/)
assert.match(wallVerdict({ ...report, minWall: null, measurable: false, certifies: false }).title, /no wall sample/)
assert.equal(readWallReport({ ...report, minWall: null, location: null, measurable: false, ridgeSamples: 0, certifies: false }).location, null,
  'an unmeasurable location remains unknown rather than an invented origin')
assert.equal(wallVerdict({ ...report, processMinimum: undefined, certifies: undefined }).title, 'Sampled wall thickness')
assert.match(wallVerdict({ ...report, certifies: false }).title, /Inconclusive/)
for (const bad of [{ ...report, minWall: Infinity }, { ...report, spacing: 0 }, { ...report, location: [0, NaN, 0] },
  { ...report, certifies: 'true' }, { ...report, processMinimum: -1 }]) assert.throws(() => readWallReport(bad))

const original = { projectId: 'abc', rootId: 'root', nodes: {}, status: 'connected', epoch: 1 }
assert.equal(sameFabricationDocument(original, { ...original }), true)
for (const next of [{ ...original, epoch: 2 }, { ...original, projectId: 'other' }, { ...original, rootId: 'other' },
  { ...original, nodes: {} }, { ...original, status: 'disconnected' }, { ...original, status: 'connecting' }]) {
  assert.equal(sameFabricationDocument(original, next), false, 'discard response after project, geometry, root or connection changes')
}
assert.equal(sameFabricationDocument({ ...original, projectId: null }, { ...original, projectId: null }), false)
console.log('Fabrication inputs, percent units, wall qualification and document freshness: passed')
