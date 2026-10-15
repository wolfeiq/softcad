/** Real receive branches and rendered result panels; no numerical computation. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as liveStore from './src/store.ts'

const require = createRequire(import.meta.url)
const root = new URL('./src/', import.meta.url)
const source = file => readFileSync(new URL(file, root), 'utf8')
const storeSource = source('store.ts')
const noticeSource = source('components/MeshScopeNotice.tsx')
const compile = (text, dependencies) => {
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(text, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  return exports
}
function render(component, patch = {}, overrides = {}) {
  const state = { ...liveStore.useDocStore.getState(), projectId: 'scope', status: 'connected', order: [], nodes: {}, ...patch }
  const cache = new Map()
  function load(url) {
    if (cache.has(url.href)) return cache.get(url.href)
    const result = compile(overrides[url.href] ?? readFileSync(url, 'utf8'), id => {
      if (id.endsWith('.css')) return {}
      if (id === '../store') return { ...liveStore, useDocStore: Object.assign(selector => selector(state), { getState: () => state }) }
      if (!id.startsWith('.')) return require(id)
      const path = new URL(id, url)
      const target = [path, new URL(path.href + '.tsx'), new URL(path.href + '.ts')].find(item => existsSync(item))
      if (!target) throw new Error(`Missing test dependency ${id}`)
      return load(target)
    })
    cache.set(url.href, result)
    return result
  }
  const Component = load(new URL(`components/${component}.tsx`, root)).default
  const props = component === 'Toolbar' ? { embedded: true, projects: [], onNewProject() {}, onSwitchProject() {} }
    : component === 'MeshScopeNotice' ? { diagnostics: patch.diagnostics } : {}
  return renderToStaticMarkup(React.createElement(Component, props))
}

const retained = { schema_version: 1, policy: 'largest_face_connected_by_tet_count', component_count: 3,
  candidate_tet_count: 30, retained_tet_count: 12, discarded_tet_count: 18,
  candidate_volume_mm3: 60, retained_volume_mm3: 24, discarded_volume_mm3: 36,
  scope: 'retained_component', basis: 'Centroid-selected background tetrahedra before component filtering.' }
const connected = { ...retained, component_count: 1, candidate_tet_count: 12, discarded_tet_count: 0,
  candidate_volume_mm3: 24, discarded_volume_mm3: 0, scope: 'all_observed_tetrahedra' }
const diagnostics = (meshes = [retained], changes = {}) => ({ schema_version: 1, meshes,
  any_components_removed: meshes.some(mesh => mesh?.discarded_tet_count > 0), unknown_mesh_count: meshes.filter(mesh => !mesh).length, ...changes })
const frames = [[0, 0, 0], [1, 0, 0]]
const frameSolves = frames.map(() => ({ converged: true, steps: 5, maxSteps: 25 }))
const animation = { mode: 'ramp', faces: [], frames, displacement: [[0], [1]], labels: ['0%', '100%'],
  notes: [], peakDisplacement: 1, converged: true, frameSolves, meshDiagnostics: diagnostics() }
const material = { name: 'Fixture', youngsModulus: 100, peak: 1, frames, displacement: [[0], [1]], converged: true, frameSolves }
const comparison = { ...animation, materials: [material], certifiable: false }
const solve = { quality: 'accurate', vertices: [0, 0, 0], faces: [], displacement: [1], displacementNormalized: [1],
  maxDisplacement: 1, converged: true, steps: 5, notes: [], meshDiagnostics: diagnostics() }
const analysis = { kind: 'parameter_sweep', request_id: null, quantities: [{ name: 'exponent', value: 1.2, rendered: '1.2', mark: '?', unit: '', basis: 'Fixture basis', trustworthy: false }],
  series: [], overlays: [], envelope: { name: 'Fixture', summary: 'Accuracy unverified', caveats: [] }, certifiable: false,
  notes: ['An observed mesh lost components.'], retained: ['parameter_sweep'], meshDiagnostics: diagnostics(), revision_id: 'a'.repeat(32) }
let checks = 0
function check(name, fn) { fn(); checks++; console.log('ok   ', name) }

function visibleRemoval(overrides = {}) {
  const html = render('MeshScopeNotice', { diagnostics: diagnostics() }, overrides)
  const visible = html.split('<details>')[0]
  assert.match(visible, /Uses 1 of 3 observed mesh components; 2 discarded/)
  assert.match(visible, /automatically retained component, not the whole design/)
  assert.match(html, /Retained tetrahedra<\/dt><dd>12/)
  assert.match(html, /Discarded tetrahedra<\/dt><dd>18/)
  assert.match(html, /Retained mesh volume<\/dt><dd>24 mm³/)
  assert.match(html, /Discarded mesh volume<\/dt><dd>36 mm³/)
  assert.match(html, /in the rest configuration before and after component filtering, not the deformed playback/)
}
check('removal is visible outside details, with retained/discarded counts and geometric volumes', () => visibleRemoval())
check('multiple observations stay separate and unknown selection stays unknown', () => {
  const html = render('MeshScopeNotice', { diagnostics: diagnostics([retained, connected, null]) })
  assert.match(html, /Mesh observation 1/); assert.match(html, /Mesh observation 2/); assert.match(html, /Mesh observation 3/)
  assert.match(html, /must not be added together as a design total/)
  assert.match(html, /1 mesh observation\(s\) have unknown selection/)
})
function unknownNotice(overrides = {}) {
  for (const value of [undefined, null, diagnostics([]), diagnostics([null]), { schema_version: 1, meshes: [null, 'bad'] }]) {
    const html = render('MeshScopeNotice', { diagnostics: value }, overrides)
    assert.match(html.split('<details>')[0], /Component selection is not recorded/)
    assert.doesNotMatch(html, /No observed tetrahedra were discarded/)
  }
}
check('missing, empty and unreadable observations never become zero removal', () => unknownNotice())
check('connected observation does not imply complete geometry coverage', () => {
  const html = render('MeshScopeNotice', { diagnostics: diagnostics([connected]) })
  assert.match(html, /No observed tetrahedra were discarded/)
  assert.match(html, /do not prove complete coverage of the authored geometry or physical accuracy/)
})
check('Toolbar renders current and baseline scopes while retaining solve and source-view controls', () => {
  const html = render('Toolbar', { solve, baselineSolve: { ...solve, quality: 'tier2', meshDiagnostics: null }, showSolved: true })
  assert.match(html, /Tier 1 refined mesh scope/); assert.match(html, /Tier 2 baseline mesh scope/)
  assert.match(html, /Component selection is not recorded/)
  assert.match(html, /Same authored inputs; simulated mesh scope can differ/)
  assert.match(html, /Deformed/); assert.match(html, /Solve/); assert.match(html, /Fit/)
})
check('animation and comparison retain playback controls and separate numerical rest from mesh removal', () => {
  const html = render('Transport', { animation, comparison: null, frameIndex: 0 })
  assert.match(html, /numerical rest reached/); assert.match(html, /Uses 1 of 3/)
  assert.match(html, /aria-label="Animation frame"/); assert.match(html, /title="Close animation"/); assert.match(html, /title="Play"/)
  const compared = render('Transport', { comparison, animation: null, frameIndex: 0 })
  assert.match(compared, /Uses 1 of 3/); assert.match(compared, /aria-label="Comparison frame"/); assert.match(compared, /Close comparison/)
})
function qualifiedCause(overrides = {}) {
  const html = render('SweepPanel', { analysis }, overrides)
  assert.match(html, /does not meet the analysis qualification checks/)
  assert.doesNotMatch(html, /The trend does not clear this sweep/)
  assert.match(html, /Uses 1 of 3/); assert.match(html, /1\.2/)
  assert.match(html, /Export this report \(HTML\)/); assert.match(html, /report.md/)
}
check('sweep preserves values and report links without inventing a noise-only failure cause', () => qualifiedCause())
check('legacy structural analysis gets unknown scope, geometric analysis does not get invented mesh evidence', () => {
  assert.match(render('SweepPanel', { analysis: { ...analysis, meshDiagnostics: undefined } }), /Component selection is not recorded/)
  assert.doesNotMatch(render('SweepPanel', { analysis: { ...analysis, kind: 'mass_properties', meshDiagnostics: undefined } }), /Analysis meshes scope/)
})

class Socket {
  static OPEN = 1
  static last
  readyState = 1
  sent = []
  constructor() { Socket.last = this }
  send(raw) { this.sent.push(JSON.parse(raw)) }
  close() { this.readyState = 3 }
  receive(message) { this.onmessage?.({ data: JSON.stringify(message) }) }
}
globalThis.WebSocket = Socket
globalThis.window = { location: { protocol: 'http:', host: 'localhost:5173' } }
function session(code = storeSource) {
  const module = compile(code, id => id.startsWith('./') ? require(fileURLToPath(new URL(id, new URL('store.ts', root)))) : require(id))
  const state = () => module.useDocStore.getState()
  state().connect('scope')
  const socket = Socket.last
  socket.onopen()
  const document = { type: 'document', revision: 0, revision_id: 'a'.repeat(32), name: 'Scope', root: 'body', order: ['body'],
    nodes: [{ id: 'body', name: 'Body', type: 'Box', params: {}, inputs: [] }] }
  socket.receive(document)
  socket.receive({ type: 'mesh', revision: 0, vertices: [0, 0, 0], faces: [] })
  const receive = (type, payload, extra = {}) => socket.receive({ type, ...payload, revision: 0, revision_id: document.revision_id,
    request_id: socket.sent.at(-1).request_id, ...extra })
  return { state, socket, receive, document }
}
function hydration(code = storeSource) {
  const { state, receive } = session(code)
  state().requestSolve('accurate'); receive('solve', solve)
  assert.deepEqual(state().solve.meshDiagnostics, diagnostics())
  assert.equal(state().solve.converged, true)
  state().requestSolve('tier2'); receive('solve', { ...solve, quality: 'tier2', meshDiagnostics: undefined })
  assert.deepEqual(state().baselineSolve.meshDiagnostics, diagnostics())
  assert.equal(state().solve.meshDiagnostics, null)
  state().requestAnimation('ramp', 2); receive('animation', animation)
  assert.deepEqual(state().animation.meshDiagnostics, diagnostics()); assert.equal(state().animation.converged, true)
  state().runAnalysis('parameter_sweep', {}); receive('analysis', analysis)
  assert.deepEqual(state().analysis.meshDiagnostics, diagnostics())
  state().disconnect()
}
check('actual solve, baseline, animation and analysis receive branches preserve diagnostics and convergence', () => hydration())
function comparisonGate(code = storeSource) {
  const { state, receive } = session(code)
  for (const value of [diagnostics(), diagnostics([retained], { any_components_removed: false }), diagnostics([null], { any_components_removed: true })]) {
    state().requestComparison(); receive('material_comparison', { ...comparison, certifiable: true, meshDiagnostics: value })
    assert.equal(state().comparison.certifiable, false, 'known removal must suppress comparison qualification')
    assert.equal(state().comparison.materials[0].converged, true)
    assert.equal(state().comparison.meshDiagnostics.any_components_removed, true)
  }
  state().requestComparison(); receive('material_comparison', { ...comparison, certifiable: true, meshDiagnostics: diagnostics([connected]) })
  assert.equal(state().comparison.certifiable, true)
  state().disconnect()
}
check('known removal overrides contradictory comparison qualification without changing convergence', () => comparisonGate())
check('stale requests, changed input and old connections cannot install new scope evidence', () => {
  const { state, receive, socket, document } = session()
  state().requestSolve('accurate'); receive('solve', solve, { request_id: 'obsolete' }); assert.equal(state().solve, null)
  receive('solve', solve, { revision: 1 }); assert.equal(state().solve, null)
  receive('solve', solve); assert.ok(state().solve)
  socket.receive({ ...document, revision: 1, revision_id: 'b'.repeat(32) }); assert.equal(state().solve, null)
  state().connect('other'); socket.receive({ type: 'solve', ...solve, revision: 0, revision_id: document.revision_id }); assert.equal(state().solve, null)
  state().disconnect()
})

check('removing store hydration fails the actual received-scope regression', () => {
  const mutated = storeSource.replaceAll('readMeshDiagnostics(msg.meshDiagnostics)', 'null')
  assert.notEqual(mutated, storeSource); assert.throws(() => hydration(mutated), assert.AssertionError)
})
check('removing component qualification guard fails the contradictory-server regression', () => {
  const mutated = storeSource.replace('!componentsRemoved(msg.meshDiagnostics) && ', '')
  assert.notEqual(mutated, storeSource); assert.throws(() => comparisonGate(mutated), assert.AssertionError)
})
check('hiding known removal fails visible disclosure regression', () => {
  const mutated = noticeSource.replace('const removed = observed?.any_components_removed === true', 'const removed = false')
  assert.notEqual(mutated, noticeSource)
  assert.throws(() => visibleRemoval({ [new URL('components/MeshScopeNotice.tsx', root).href]: mutated }), assert.AssertionError)
})
check('treating missing metadata as complete fails unknown-scope regression', () => {
  const mutated = noticeSource.replace('const unknown = !meshes.length || !!observed?.unknown_mesh_count', 'const unknown = false')
  assert.notEqual(mutated, noticeSource)
  assert.throws(() => unknownNotice({ [new URL('components/MeshScopeNotice.tsx', root).href]: mutated }), assert.AssertionError)
})
console.log(`Mesh scope: ${checks} checks passed (including four detected mutations)`)
