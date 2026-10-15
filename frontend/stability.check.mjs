import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { projectBusy, useDocStore } from './src/store.ts'
import * as swimmerAnalysis from './src/swimmerAnalysis.ts'

const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/SwimmerPanel.tsx', import.meta.url), 'utf8')
const state = { status: 'connected', order: ['body'], rootId: 'body', projectId: 'fixture',
  analysisRunning: false, solving: false, animating: false, analysisProgress: null, errorMessage: null }
function render(analysis, code = source, view = 'results') {
  const compiled = ts.transpileModule(code, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText
  const exports = {}
  const dependencies = id => id === '../store' ? { projectBusy, useDocStore: selector => selector({ ...state, analysis }) }
    : id === '../swimmerAnalysis' ? swimmerAnalysis
      : id.endsWith('.css') ? {} : require(id)
  new Function('require', 'exports', compiled)(dependencies, exports)
  return renderToStaticMarkup(React.createElement(exports.default, { view, creating: false,
    onCreateSwimmer: () => {}, onEditModel: () => {} }))
}

const gmQuantity = value => ({ name: 'metacentric height GM', value, unit: 'mm',
  basis: 'GM = KB + BM - KG in the fixture model.', trustworthy: true, uncertainty: 0.01,
  location: null, qualified: true, mark: '', rendered: `${value} ± 0.01` })
const report = (stability, value = stability?.gmMm ?? 2) => ({ type: 'analysis', kind: 'waterline',
  request_id: null, revision: 0, quantities: value == null ? [] : [gmQuantity(value)],
  series: [], overlays: [], envelope: { name: 'fixture', summary: 'Static model only',
    low: 0, high: 1, basis: 'fixture', caveats: [] },
  certifiable: true, notes: [], retained: ['waterline'], ...(stability ? { stability } : {}) })
const stability = {
  method: 'polyhedral_uniform', magnitudeQualified: true, gmMm: 2, sampledGmMm: 1.8,
  observedGmRangeMm: [1.5, 2.1], sampledSign: 'positive', physicalCapsizeValidated: false,
  equilibrium: 'aligned', modelWaterlineMm: 5.125,
  terms: { kbMm: -1, kgMm: 0, bmMm: 3, displacementMm3: 800,
    waterplaneAreaMm2: 200, iMinMm4: 2400 },
  legacyGuardPassed: true, assumptions: ['Uniform density, rigid shape.'],
  limitations: ['No waves or deformation in this model.'],
}

function checkNegative(code = source) {
  const html = render(report({ ...stability, gmMm: -2, sampledGmMm: -1.8,
    observedGmRangeMm: [-2.1, -1.5], sampledSign: 'negative' }), code)
  assert.match(html, /Signed metacentric height GM<\/dt><dd><span>-2<small> mm<\/small>/)
  assert.match(html, /Negative GM gives a destabilizing tendency for a small tilt at an equilibrium attitude/)
  assert.match(html, /Numerical model qualification<\/dt><dd>Qualified for supported rigid model/)
  assert.match(html, /Sampled GM readings are negative/)
  assert.doesNotMatch(html, /check could not finish|failed to solve|±/)
}
function checkUnqualified(code = source) {
  // Deliberately keep the old quantity's qualification true. New diagnostics
  // must control both the summary and the all-measurements row.
  const html = render(report({ ...stability, method: 'sampled_field', magnitudeQualified: false }), code)
  assert.match(html, /Signed metacentric height GM<\/dt><dd><span>\+2<small> mm<\/small>/)
  assert.match(html, /Numerical model qualification<\/dt><dd>Unverified numerical estimate/)
  assert.match(html, /Sampled GM readings are positive/)
  assert.match(html, /Agreement of sampled signs does not validate the GM magnitude/)
  assert.doesNotMatch(html, /Qualified for supported rigid model|±/)
  assert.match(html, /metacentric height GM<\/dt><dd><span class="swimmer-flow-mark">Unverified numerical estimate/)
}
function checkPhysicalLimit(code = source) {
  const html = render(report(stability), code)
  assert.match(html, /Physical capsize resistance<\/dt><dd>Not validated/)
  assert.match(html, /Positive GM does not establish finite-angle stability/)
  assert.match(html, /body may still capsize/)
  assert.match(html, /observed GM range is not a physical error bound or a total uncertainty/)
}
checkNegative()
checkUnqualified()
checkPhysicalLimit()

const positive = render(report(stability))
assert.match(positive, /Positive GM gives a restoring tendency for a small tilt at an equilibrium attitude/)
assert.match(positive, /Stability-model waterline<\/dt><dd>5\.125 mm/)
assert.match(positive, /sampled waterline, freeboard and draft above are separate estimates/)
assert.match(positive, /Observed sampled GM range<\/dt><dd>1\.5 to 2\.1 mm/)
assert.match(positive, /Stability method, assumptions and limits/)
assert.match(positive, /Sampled GM estimate: \+1\.8 mm/)
assert.match(positive, /Earlier sampling guard: passed/)
assert.match(positive, /Buoyancy coordinate KB<\/dt><dd>-1 mm/)
assert.match(positive, /coordinates along the selected up direction from a shared coordinate origin, not heights above a keel/)
assert.match(positive, /Smaller principal waterplane moment<\/dt><dd>2,400 mm⁴/)
assert.match(positive, /Uniform density, rigid shape/)
assert.match(positive, /No waves or deformation in this model/)
assert.doesNotMatch(positive, /±/)

for (const [sign, expected] of [['mixed_or_zero', /include mixed signs or zero/],
  ['unavailable', /Sampled-sign consistency is unavailable/]]) {
  const html = render(report({ ...stability, magnitudeQualified: false, sampledSign: sign }))
  assert.match(html, expected)
  assert.doesNotMatch(html, /Qualified for supported rigid model/)
}
assert.match(render(report({ ...stability, gmMm: 0 })), /GM is zero; this estimate does not establish a restoring tendency/)
assert.match(render(report({ ...stability, equilibrium: 'offset' })), /reported attitude is not a freely floating equilibrium/)
assert.match(render(report({ ...stability, equilibrium: 'unresolved' })), /Equilibrium at the reported attitude is unresolved/)
const missing = render(report({ ...stability, gmMm: null, sampledGmMm: null,
  observedGmRangeMm: null, sampledSign: 'unavailable', modelWaterlineMm: null,
  terms: Object.fromEntries(Object.keys(stability.terms).map(key => [key, null])) }, null))
assert.match(missing, /Signed metacentric height GM<\/dt><dd><span>Unavailable<\/span>/)
assert.match(missing, /Stability-model waterline<\/dt><dd>Unavailable/)
assert.match(missing, /Observed sampled GM range<\/dt><dd>Unavailable/)
assert.doesNotMatch(missing, /Qualified for supported rigid model|NaN|Infinity/)
const legacy = render(report(undefined, -3))
assert.match(legacy, /Signed metacentric height GM<\/dt><dd><span>-3<small> mm<\/small>/)
assert.match(legacy, /Stability diagnostics are unavailable/)
assert.match(legacy, /Unverified numerical estimate/)
assert.doesNotMatch(legacy, /Qualified for supported rigid model|±/)
assert.doesNotMatch(render(report({ ...stability, gmMm: NaN }, NaN)), /Qualified for supported rigid model|>NaN|>Infinity/)

// Qualification is limited to the model even if an unexpected server value
// claims physical validation; the UI has no physical validation workflow.
checkPhysicalLimit(source)
assert.match(render(report({ ...stability, physicalCapsizeValidated: true })), /Physical capsize resistance<\/dt><dd>Not validated/)

const full = render(report(stability), source, 'all')
for (const analysis of swimmerAnalysis.SWIMMER_ANALYSES) assert.match(full, new RegExp(`value="${analysis.kind}"`))
for (const accessible of [/Advanced settings/, /Edit the model/, /report\.html\?kind=waterline/,
  /report\.md\?kind=waterline/, /All measurements/]) assert.match(full, accessible)
assert.doesNotMatch(render({ ...report(stability), kind: 'mass_properties' }), /aria-label="Small-angle stability"/)

// Mutate the actual component in memory: sign-only qualification, erasing a
// negative sign, and physical safety reassurance each break rendered checks.
const signOnly = source.replace('stability?.magnitudeQualified === true', '(stability?.gmMm ?? 0) > 0')
assert.notEqual(signOnly, source)
assert.throws(() => checkUnqualified(signOnly), assert.AssertionError)
const eraseSign = source.replace('formatSigned(gm)', 'formatSigned(gm == null ? gm : Math.abs(gm))')
assert.notEqual(eraseSign, source)
assert.throws(() => checkNegative(eraseSign), assert.AssertionError)
const claimCapsize = source.replace('Physical capsize resistance</dt><dd>Not validated', 'Physical capsize resistance</dt><dd>Validated')
assert.notEqual(claimCapsize, source)
assert.throws(() => checkPhysicalLimit(claimCapsize), assert.AssertionError)

// Run the actual receive branch, including a stale job and a geometry edit.
class MockSocket {
  static OPEN = 1
  static last
  readyState = 1
  sent = []
  constructor() { MockSocket.last = this }
  send(raw) { this.sent.push(JSON.parse(raw)) }
  close() { this.readyState = 3 }
  receive(message) { this.onmessage?.({ data: JSON.stringify(message) }) }
}
globalThis.WebSocket = MockSocket
globalThis.window = { location: { protocol: 'http:', host: 'localhost:5173' } }
const store = () => useDocStore.getState()
store().connect('stability-fixture')
const socket = MockSocket.last
socket.onopen()
socket.receive({ type: 'document', revision: 0, name: 'Fixture', root: 'body', order: ['body'],
  nodes: [{ id: 'body', type: 'Box', name: 'Body', params: { size: [10, 10, 10] }, inputs: [] }], notes: {} })
socket.receive({ type: 'mesh', revision: 0, vertices: [0, 0, 0], faces: [], stiffness: [] })
store().runAnalysis('waterline', {})
const first = { ...report(stability), request_id: socket.sent.at(-1).request_id }
socket.receive(first)
assert.deepEqual(store().analysis.stability, stability)
assert.match(render(store().analysis), /Qualified for supported rigid model/)
store().runAnalysis('waterline', {})
const second = { ...report({ ...stability, magnitudeQualified: false }), request_id: socket.sent.at(-1).request_id }
assert.notEqual(second.request_id, first.request_id)
socket.receive(first)
assert.equal(store().analysis, null)
assert.equal(store().analysisRunning, true)
socket.receive(second)
assert.deepEqual(store().analysis.stability, second.stability)
assert.doesNotMatch(render(store().analysis), /Qualified for supported rigid model/)
store().setParam('body', 'size', [20, 10, 10], true)
assert.equal(store().analysis, null)
socket.receive(second)
assert.equal(store().analysis, null)
store().disconnect()
console.log('Stability signed GM, separate qualification, physical limits, controls and revision retention passed (including mutations)')
