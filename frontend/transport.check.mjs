import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { useDocStore } from './src/store.ts'
import * as meshScope from './src/meshScope.ts'

const require = createRequire(import.meta.url)
const source = readFileSync(new URL('./src/components/Transport.tsx', import.meta.url), 'utf8')
function render(state, code = source) {
  const compiled = ts.transpileModule(code, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText
  const exports = {}
  const dependencies = id => {
    if (id === '../store') return { useDocStore: selector => selector(state) }
    if (id === '../meshScope') return meshScope
    if (id === './MeshScopeNotice') {
      const child = {}
      const childSource = readFileSync(new URL('./src/components/MeshScopeNotice.tsx', import.meta.url), 'utf8')
      new Function('require', 'exports', ts.transpileModule(childSource, { compilerOptions: {
        jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
      } }).outputText)(dependencies, child)
      return child
    }
    return require(id)
  }
  new Function('require', 'exports', compiled)(dependencies, exports)
  return renderToStaticMarkup(React.createElement(exports.default))
}

const checks = verdicts => verdicts.map(converged => ({ converged, steps: 25, maxSteps: 25 }))
const frames = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
const material = {
  name: 'Fixture', youngsModulus: 69000, peak: 2, frames, displacement: [[0], [0.5], [1]],
  converged: true, frameSolves: checks([true, true, true]),
}
const comparison = { labels: ['0%', '50%', '100%'], materials: [material], notes: [], certifiable: true }
const state = { animating: false, animation: null, comparison, frameIndex: 1, playing: false }

function checkUnknownCause(code = source) {
  const html = render({ ...state, comparison: { ...comparison, certifiable: false, materials: [{ ...material, frameSolves: null }] } }, code)
  assert.match(html, /not certifiable — see notes/)
  assert.doesNotMatch(html, /untrusted fit/)
  assert.match(html, /<summary>Result notes<\/summary>/)
}
function checkWarningCue(code = source) {
  const html = render({ ...state, comparison: { ...comparison, notes: ['Outside the measured accuracy envelope.'] } }, code)
  assert.match(html, /class="transport-mode warn"/)
  assert.match(html, /softest — see notes/)
  assert.match(html, /<p>Outside the measured accuracy envelope\.<\/p>/)
}
checkUnknownCause()
checkWarningCue()
assert.match(render({ ...state, comparison: { ...comparison, certifiable: false,
  materials: [{ ...material, converged: false, frameSolves: checks([true, false, true]) }] } }), /1 unfinished frames/)
assert.match(render(state), /25\/25 steps/)
assert.match(render(state), /aria-label="Comparison frame"/)
assert.match(render(state), /title="Close comparison"/)

const animation = { ...material, mode: 'ramp', labels: ['0%', '50%', '100%'], notes: [], peakDisplacement: 2 }
const renderAnimation = changes => render({ ...state, comparison: null, animation: { ...animation, ...changes } })
assert.match(renderAnimation({ converged: false }), /unfinished frames/)
assert.match(renderAnimation({ converged: null, frameSolves: null }), /rest unchecked/)
assert.match(renderAnimation({}), /numerical rest reached/)
assert.match(renderAnimation({ mode: 'dynamic', converged: null }), /dynamic — timing not physical/)
assert.doesNotMatch(renderAnimation({}), /true static solution|true equilibria/)

// Reproduce both #64 display bugs in memory. Neither mutation touches files.
const inventedFitCause = source.replace("'not certifiable — see notes'", "'not certifiable — untrusted fit'")
assert.notEqual(inventedFitCause, source)
assert.throws(() => checkUnknownCause(inventedFitCause), assert.AssertionError)
const invisibleWarnings = source.replace('comparison.certifiable && comparison.notes.length === 0', 'comparison.certifiable')
assert.notEqual(invisibleWarnings, source)
assert.throws(() => checkWarningCue(invisibleWarnings), assert.AssertionError)

// Exercise the real receive branches, including an older/contradictory server
// claiming success without the complete per-frame evidence needed for it.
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
store().connect('qualification')
const socket = MockSocket.last
socket.onopen()
socket.receive({ type: 'document', revision: 0, name: 'Fixture', root: 'body', order: ['body'],
  nodes: [{ id: 'body', type: 'Box', name: 'Body', params: {}, inputs: [] }], notes: {} })
socket.receive({ type: 'mesh', revision: 0, vertices: [0, 0, 0], faces: [], stiffness: [] })
function receiveAnimation(changes) {
  store().requestAnimation('ramp', 2)
  socket.receive({ type: 'animation', revision: 0, request_id: socket.sent.at(-1).request_id,
    ...animation, faces: [], ...changes })
  return store().animation
}
assert.equal(receiveAnimation({ frameSolves: undefined }).converged, null)
assert.equal(receiveAnimation({ frameSolves: checks([true]) }).converged, null)
assert.equal(receiveAnimation({ frameSolves: checks([true, false, true]) }).converged, false)
assert.equal(receiveAnimation({ mode: 'dynamic' }).converged, null)
assert.equal(receiveAnimation({}).converged, true)
assert.deepEqual(store().animation.frameSolves, material.frameSolves)
for (const [frameSolves, expected] of [[undefined, false], [checks([true]), false],
  [checks([true, false, true]), false], [material.frameSolves, true]]) {
  store().requestComparison()
  socket.receive({ type: 'material_comparison', revision: 0, request_id: socket.sent.at(-1).request_id,
    ...comparison, faces: [], peakDisplacement: 2, materials: [{ ...material, frameSolves }] })
  assert.equal(store().comparison.certifiable, expected)
}
store().disconnect()
console.log('Playback qualification, visible notes and fail-closed store checks passed (including both #64 mutations)')
