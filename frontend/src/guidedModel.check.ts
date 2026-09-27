/// <reference types="node" />
import assert from 'node:assert/strict'
import { dimensionEdit, recognizeGuidedSwimmer, validateGuidedSizes, wallThicknesses } from './guidedModel.ts'
import type { FeatureNodeData } from './types'

// The six authored nodes in softcad/api/seeds.py:swimmer, with stable fixture ids.
function starter() {
  const ordered: FeatureNodeData[] = [
    { id: 'outer', type: 'Box', name: 'Hull exterior (mm)', params: { size: [80, 44, 32], center: [0, 0, 0] }, inputs: [] },
    { id: 'air', type: 'Box', name: 'Sealed air cavity (mm)', params: { size: [68, 32, 20], center: [0, 0, 0] }, inputs: [] },
    { id: 'shell', type: 'Boolean', name: 'Hollow hull', params: { op: 'subtract' }, inputs: ['outer', 'air'] },
    { id: 'fin', type: 'Box', name: 'Tail fin (mm)', params: { size: [26, 32, 8], center: [-49, 0, -8] }, inputs: [] },
    { id: 'body', type: 'Boolean', name: 'Hull and tail', params: { op: 'union' }, inputs: ['shell', 'fin'] },
    { id: 'material', type: 'MaterialAssign', name: 'Ecoflex 00-30 (datasheet)', params: { preset: 'ecoflex_00_30' }, inputs: ['body'] },
  ]
  return { nodes: Object.fromEntries(ordered.map((node) => [node.id, node])), order: ordered.map((node) => node.id) }
}

const seed = starter()
const model = recognizeGuidedSwimmer(seed.nodes, seed.order, 'material').model
assert.ok(model, 'the shipped starter must expose guided editing')
assert.deepEqual(wallThicknesses(model), [6, 6, 6])
assert.deepEqual(dimensionEdit(model, 'hull', 0, '100').size, [100, 44, 32])
assert.deepEqual(dimensionEdit(model, 'cavity', 2, '24').size, [68, 32, 24])
assert.deepEqual(model.hullSize, [80, 44, 32], 'validation must not mutate the current model')

for (const raw of ['', ' ', '0', '-1', 'NaN', 'Infinity', '-Infinity', '1e999']) {
  assert.ok(dimensionEdit(model, 'hull', 0, raw).error, 'refuse invalid hull dimension ' + raw)
  assert.ok(dimensionEdit(model, 'cavity', 0, raw).error, 'refuse invalid cavity dimension ' + raw)
}
assert.ok(dimensionEdit(model, 'hull', 0, '68').error, 'hull cannot meet its cavity')
assert.ok(dimensionEdit(model, 'cavity', 1, '44').error, 'cavity cannot open through a side wall')
assert.ok(dimensionEdit(model, 'cavity', 2, '40').error, 'cavity cannot extend beyond the hull')
assert.match(dimensionEdit(model, 'hull', 0, '70').error ?? '', /disconnect/, 'refuse detached fin even with closed cavity')
assert.match(validateGuidedSizes([200, 100, 100], [180, 80, 80]) ?? '', /without touching/, 'a fin enclosed entirely in the air pocket is detached')
assert.equal(validateGuidedSizes([100, 80, 60], [68, 32, 20]), null, 'larger valid dimensions need no arbitrary upper limit')

const edited = starter()
edited.nodes.outer.params.size = [100, 60, 40]
edited.nodes.air.params.size = [80, 36, 24]
edited.nodes.material.params.preset = 'dragon_skin_10'
assert.ok(recognizeGuidedSwimmer(edited.nodes, edited.order, 'material').model, 'edited dimensions and material remain recognizable')

for (const change of [
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.air.params.center = [1, 0, 0] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.outer.params.center = [0, 0, 2] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.fin.params.center = [-50, 0, -8] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.fin.params.size = [28, 32, 8] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.shell.inputs.reverse() },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.shell.params.op = 'union' },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.body.inputs = ['outer', 'fin'] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.material.inputs = ['shell'] },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.outer.name = 'Another box' },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.air.type = 'Sphere' },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.outer.params.other = true },
  (fixture: ReturnType<typeof starter>) => { fixture.nodes.extra = { ...fixture.nodes.fin, id: 'extra' } },
  (fixture: ReturnType<typeof starter>) => { fixture.order[1] = fixture.order[0] },
]) {
  const fixture = starter()
  change(fixture)
  assert.equal(recognizeGuidedSwimmer(fixture.nodes, fixture.order, 'material').model, null,
    'advanced or unrelated geometry must not receive mislabeled guided edits')
}
assert.equal(recognizeGuidedSwimmer(seed.nodes, seed.order, 'body').model, null, 'the root must include the material')
assert.equal(recognizeGuidedSwimmer({}, [], null).model, null)
console.log('Guided model recognition, sealed geometry, tail attachment and dimension validation: passed')
