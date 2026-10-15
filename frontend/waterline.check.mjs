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

const quantity = (name, value) => ({ name, value, unit: 'mm', basis: 'Fixture sampling only',
  trustworthy: true, uncertainty: 0.01, location: null, qualified: true, mark: '', rendered: `${value} ± 0.01` })
const report = (value, sampling) => ({ type: 'analysis', kind: 'waterline', request_id: null, revision: 0,
  quantities: [quantity('freeboard', value), quantity('draft', 20), quantity('waterline height', 5)],
  series: [], overlays: [], envelope: { name: 'fixture', summary: 'Sampling has limits', low: 0, high: 1, basis: 'fixture', caveats: [] },
  certifiable: true, notes: ['Review physical geometry before use.'], retained: ['waterline'], ...(sampling ? { sampling } : {}) })
const sampling = {
  kind: 'observed_grid_range', rangeIsPhysicalBound: false,
  freeboardMm: [-0.5, 0.1], draftMm: [19, 21], waterlineMm: [4.5, 5.2],
  gridChangeMm: { freeboard: 0.15, draft: 0.3, waterline: 0.4, top: 0.1, bottom: 0.2 },
  grids: [{ resolution: 64, cellMm: 1, floats: true, sampledBottomMm: -15, sampledTopMm: 4.8,
    waterlineMm: 5, rootBandMm: [4.9, 5.1], shellClear: true, extentSource: 'interior_centres' },
  { resolution: 96, cellMm: 0.6667, floats: false, sampledBottomMm: null, sampledTopMm: null,
    waterlineMm: null, rootBandMm: null, shellClear: false, extentSource: 'partial_cells' }],
  clearance: 'non_positive', limitations: ['Thin features may not be sampled.'],
}

function checkLegacyNegative(code = source) {
  const html = render(report(-0.2), code)
  assert.match(html, /No verified clearance above water/)
  assert.match(html, /Signed freeboard estimate/)
  assert.match(html, /<span>-0\.2 <small>mm<\/small><\/span>/)
  assert.doesNotMatch(html, /<dt>Above the water<\/dt>/)
  assert.doesNotMatch(html, /±/)
  assert.match(html, /Sampling diagnostics are unavailable/)
}
function checkRangeDisclaimer(code = source) {
  const html = render(report(-0.2, sampling), code)
  assert.match(html, /observed sampling range, not a physical error bound/)
  assert.match(html, /Freeboard range<\/dt><dd>-0\.5 to 0\.1 mm/)
  assert.match(html, /Grid changes and sampling details/)
  assert.match(html, /Freeboard grid change<\/dt><dd>0\.15 mm/)
  assert.match(html, /numerical root band: 4\.9 to 5\.1 mm/)
  assert.match(html, /Thin features may not be sampled/)
  assert.match(html, /No floating solution was sampled/)
  assert.doesNotMatch(html, /±|NaN|Infinity/)
}
checkLegacyNegative()
checkRangeDisclaimer()
assert.match(render(report(0)), /No verified clearance above water/)
assert.match(render(report(2)), /Above-water clearance remains unverified/)
assert.match(render(report(2)), /<span>\+2 <small>mm<\/small><\/span>/)
assert.match(render(report(2, { ...sampling, clearance: 'sampled_positive', freeboardMm: [1, 3] })), /cannot verify clearance/)
assert.match(render(report(2, { ...sampling, clearance: 'unresolved' })), /Sampling has not resolved the clearance/)
assert.match(render(report(-0.2, { ...sampling, clearance: 'sampled_positive' })), /No verified clearance above water/)
assert.match(render(report(2, { ...sampling, freeboardMm: null })), /Freeboard range<\/dt><dd>Unavailable/)
assert.doesNotMatch(render(report(NaN)), />NaN|>Infinity/)

// Existing paths stay discoverable: all six checks, advanced settings, editing
// and both report formats remain present in the actual component's output.
const full = render(report(-0.2, sampling), source, 'all')
for (const analysis of swimmerAnalysis.SWIMMER_ANALYSES) assert.match(full, new RegExp(`value="${analysis.kind}"`))
assert.match(full, /Advanced settings/)
assert.match(full, /Edit the model/)
assert.match(full, /report\.html\?kind=waterline/)
assert.match(full, /report\.md\?kind=waterline/)
const mass = { ...report(2), kind: 'mass_properties', quantities: [quantity('mass', 50)] }
assert.match(render(mass), /50 ± 0\.01/)
assert.doesNotMatch(render(mass), /clearance remains unverified|Waterline sampling evidence/)

// Both historical failures must break the actual rendered-output checks.
const withoutSignedGuard = source.replace('freeboard <= 0', 'freeboard > 0')
assert.notEqual(withoutSignedGuard, source)
assert.throws(() => checkLegacyNegative(withoutSignedGuard), assert.AssertionError)
const physicalBoundClaim = source.replace('observed sampling range, not a physical error bound', 'physical error bound')
assert.notEqual(physicalBoundClaim, source)
assert.throws(() => checkRangeDisclaimer(physicalBoundClaim), assert.AssertionError)

// Exercise the real receive branch. It retains every diagnostic field on the
// current analysis and rejects the same report after a geometry edit.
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
store().connect('waterline-fixture')
const socket = MockSocket.last
socket.onopen()
socket.receive({ type: 'document', revision: 0, name: 'Fixture', root: 'body', order: ['body'],
  nodes: [{ id: 'body', type: 'Box', name: 'Body', params: { size: [10, 10, 10] }, inputs: [] }], notes: {} })
socket.receive({ type: 'mesh', revision: 0, vertices: [0, 0, 0], faces: [], stiffness: [] })
store().runAnalysis('waterline', {})
const current = { ...report(-0.2, sampling), request_id: socket.sent.at(-1).request_id }
socket.receive(current)
assert.deepEqual(store().analysis.sampling, sampling)
assert.match(render(store().analysis), /No verified clearance above water/)
store().setParam('body', 'size', [20, 10, 10], true)
assert.equal(store().analysis, null)
socket.receive(current)
assert.equal(store().analysis, null)
store().disconnect()
console.log('Waterline signed clearance, observed ranges, controls and revision retention passed (including mutations)')
