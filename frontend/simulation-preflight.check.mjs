/** Authored-material advisory receive, freshness and real launch controls; no solves. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'
import * as preflight from './src/simulationPreflight.ts'

const require = createRequire(import.meta.url)
const src = new URL('./src/', import.meta.url)
const source = file => readFileSync(new URL(file, src), 'utf8')
const storeCode = source('store.ts'), noticeCode = source('components/SimulationPreflightNotice.tsx')
const toolbarCode = source('components/Toolbar.tsx'), parserCode = source('simulationPreflight.ts')
const compile = (code, dependencies = require) => {
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(code, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  return exports
}
const advisory = (revision = 'input-A', patch = {}) => ({ schema_version: 1, revision_id: revision, status: 'available',
  tier1_ceiling_pa: 1e6, high_stiffness_materials: [{ name: 'PLA candidate', youngs_modulus_pa: 3.5e9 }],
  declared_insert_count: 1, basis: 'Authored active-root palette, without geometry sampling.', reason: null, ...patch })
const node = { id: 'body', name: 'Body', type: 'Box', params: { size: [20, 20, 20] }, inputs: [] }
const initial = patch => ({ ...store.useDocStore.getState(), projectId: 'preflight', status: 'connected', revisionId: 'input-A',
  pendingEdits: 0, nodes: { body: node }, rootId: 'body', order: ['body'], projectJob: null, pendingJob: null,
  solving: false, animating: false, analysisRunning: false, simulationPreflight: advisory(), ...patch })

function toolbar(patch = {}, { notice = noticeCode, code = toolbarCode, parser = preflight, embedded = true } = {}) {
  let state = initial(patch), index = 0, tree
  const slots = []
  const hooks = { ...React, useEffect() {}, useMemo: fn => fn(), useState(value) {
    const at = index++; if (!(at in slots)) slots[at] = typeof value === 'function' ? value() : value
    return [slots[at], next => { slots[at] = typeof next === 'function' ? next(slots[at]) : next }]
  } }
  const useDocStore = Object.assign(selector => selector(state), { getState: () => state })
  const deps = id => {
    if (id === 'react') return hooks
    if (id.endsWith('.css')) return {}
    if (id === '../store') return { ...store, useDocStore }
    if (id === '../simulationPreflight') return parser
    if (id === '../api') return { listEnvelopes: async () => [] }
    if (id === './ShellAuthoring') return { ShellCreate: () => null }
    if (id === './PatternAuthoring') return { PatternCreate: () => null }
    if (id === './MeshScopeNotice') return { default: () => null }
    if (id === './SimulationPreflightNotice') return compile(notice, deps)
    return require(id)
  }
  const Component = compile(code, deps).default
  const host = {
    render() { index = 0; tree = Component({ embedded, projects: [], onNewProject() {}, onSwitchProject() {} }); return tree },
    html() { return renderToStaticMarkup(tree) },
    tree: () => tree,
    update(patch) { state = { ...state, ...patch }; host.render() },
  }
  host.render(); return host
}
const elements = tree => Array.isArray(tree) ? tree.flatMap(elements) : tree?.props ? [tree, ...elements(tree.props.children)] : []
const text = tree => Array.isArray(tree) ? tree.map(text).join('') : typeof tree === 'string' ? tree : tree?.props ? text(tree.props.children) : ''
const button = (host, includes) => {
  const found = elements(host.tree()).find(item => item.type === 'button' && text(item).includes(includes))
  assert.ok(found, includes); return found
}
const tier = (host, value) => {
  elements(host.tree()).find(item => item.type === 'select' && item.props.title === 'Solve tier').props.onChange({ target: { value } })
  host.render()
}
const visibleAdvisory = html => html.slice(html.indexOf('<strong>Before Solve and Animate')).split('<details>')[0]
let checks = 0
const check = (name, fn) => { fn(); checks++; console.log('ok   ', name) }

check('actual Toolbar shows current constituent candidates before launches in both workspace forms', () => {
  for (const embedded of [true, false]) {
    const html = toolbar({}, { embedded }).html()
    assert.match(visibleAdvisory(html), /PLA candidate: 3,500 MPa/)
    assert.match(html, /<details><summary>What this advisory checks<\/summary>/)
    assert.doesNotMatch(visibleAdvisory(html), /Material comparison uses|without geometry sampling|sampled soft-region maximum/)
    assert.match(html, /does not establish the sampled soft-region maximum/)
    assert.ok(html.indexOf('Before Solve and Animate') < html.indexOf('▶ Solve'))
    assert.ok(html.indexOf('Before Solve and Animate') < html.indexOf('⏵ Animate'))
    assert.match(html, /input-A/); assert.match(html, /without geometry sampling/)
  }
})
check('Tier 2 selection leaves the independent Tier 1 animation warning and all tier choices visible', () => {
  const host = toolbar()
  tier(host, 'tier2'); const html = host.html()
  assert.match(visibleAdvisory(html), /Tier 2; applicability not established here/)
  assert.match(visibleAdvisory(html), /Tier 1 for both modes, independent of the Solve tier/)
  assert.match(html, /does not establish Tier 2 applicability or physical accuracy/)
  assert.match(html, /Both animation modes use Tier 1, independently of the Solve tier selector/)
  for (const value of ['preview', 'accurate', 'tier2', 'tier2_p2']) assert.match(html, new RegExp(`value="${value}"`))
})
check('declared insert disclosure distinguishes static diagnostic masks from animation and rigid physics', () => {
  const html = toolbar().html()
  assert.match(visibleAdvisory(html), /Static Tier 1 masks inserts in its stiffness check/)
  assert.match(visibleAdvisory(html), /all-inclusion meshes are still checked/)
  assert.match(html, /does not make the solver rigid-body physics/)
  assert.match(visibleAdvisory(html), /Animation has no inclusion mask/)
  assert.match(html, /Material comparison uses its selected comparison materials/)
})
check('an empty candidate list is explicitly not a pass and unknown reasons remain visible', () => {
  const empty = toolbar({ simulationPreflight: advisory('input-A', { high_stiffness_materials: [], declared_insert_count: 0 }) }).html()
  assert.match(visibleAdvisory(empty), /No authored constituent above Tier 1/); assert.match(visibleAdvisory(empty), /not a pass or an accuracy check/)
  const unknown = toolbar({ simulationPreflight: advisory('input-A', { status: 'unknown', reason: 'No material is authored.', declared_insert_count: null }) }).html()
  assert.match(visibleAdvisory(unknown), /Material applicability is unknown/); assert.match(visibleAdvisory(unknown), /No material is authored/)
  assert.match(unknown, /Declared-insert information is unknown/); assert.doesNotMatch(unknown, /PLA candidate/)
})
function hiddenDetails(options = {}) {
  for (const patch of [{ pendingEdits: 1 }, { revisionId: 'input-B' }, { status: 'disconnected' }, { simulationPreflight: null }]) {
    const html = toolbar(patch, options).html()
    assert.doesNotMatch(html, /PLA candidate|3,500|Authored active-root palette/, 'stale candidate details must be hidden')
    assert.match(html, /Material applicability is unknown/)
  }
}
check('pending edits, changed input identities, disconnect and legacy omission hide old details', () => hiddenDetails())
function launches(options = {}) {
  const calls = [], host = toolbar({ requestSolve: quality => calls.push(['solve', quality]),
    requestAnimation: (mode, frames) => calls.push(['animate', mode, frames]), requestComparison: () => calls.push(['compare']) }, options)
  for (const quality of ['preview', 'accurate', 'tier2', 'tier2_p2']) {
    tier(host, quality)
    for (const label of ['▶ Solve', '⏵ Animate', 'Compare materials']) assert.equal(button(host, label).props.disabled, false)
    button(host, '▶ Solve').props.onClick(); button(host, '⏵ Animate').props.onClick(); button(host, 'Compare materials').props.onClick()
  }
  assert.deepEqual(calls, ['preview', 'accurate', 'tier2', 'tier2_p2'].flatMap(quality => [['solve', quality], ['animate', 'ramp', 10], ['compare']]))
  elements(host.tree()).find(item => item.type === 'select' && item.props.title?.startsWith('Dynamic shows')).props.onChange({ target: { value: 'dynamic' } })
  host.render(); button(host, '⏵ Animate').props.onClick(); assert.deepEqual(calls.at(-1), ['animate', 'dynamic', 32])
  host.update({ simulationPreflight: null }); assert.equal(button(host, '▶ Solve').props.disabled, false)
  host.update({ solving: true }); assert.equal(button(host, 'Solving').props.disabled, true)
}
check('all existing solve, animation and comparison handlers remain available without an advisory gate', () => launches())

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
function session({ code = storeCode, parser = preflight } = {}) {
  const module = compile(code, id => id === './simulationPreflight.ts' ? parser : id.startsWith('./') ? require(fileURLToPath(new URL(id, src))) : require(id))
  const state = () => module.useDocStore.getState()
  state().connect('preflight'); const socket = Socket.last; socket.onopen()
  const doc = (revision = 0, identity = 'input-A', payload = advisory(identity), extra = {}) => socket.receive({ type: 'document', revision,
    revision_id: identity, name: 'Preflight', root: 'body', order: ['body'], nodes: [node], simulation_preflight: payload,
    active_variant_id: 'main', variant_activation_id: 'activation-A', ...extra })
  const mesh = (revision = 0, identity = 'input-A', extra = {}) => socket.receive({ type: 'mesh', revision, revision_id: identity, vertices: [], faces: [], stiffness: [], ...extra })
  doc(); mesh(); return { state, socket, doc, mesh }
}
function hydration(options = {}) {
  const { state, doc } = session(options)
  assert.deepEqual(state().simulationPreflight, advisory(), 'document advisory must hydrate')
  doc(1, 'input-B', advisory('input-B', { high_stiffness_materials: [] }))
  assert.equal(state().simulationPreflight.revision_id, 'input-B')
  doc(0, 'input-A'); assert.equal(state().simulationPreflight.revision_id, 'input-B', 'old broadcast cannot restore old candidates')
  doc(2, 'input-C', null); assert.equal(state().simulationPreflight, null)
  doc(3, 'input-D', advisory('input-D')); state().disconnect(); assert.equal(state().simulationPreflight, null)
}
check('real document receive retains current evidence and clears legacy, old-broadcast and disconnect paths', () => hydration())
check('real optimistic edits clear old evidence and matching ACK restores only fresh input information', () => {
  const { state, socket, doc, mesh } = session()
  state().setParam('body', 'size', [30, 20, 20], true)
  assert.equal(state().simulationPreflight, null); assert.equal(state().pendingEdits, 1)
  const request_id = socket.sent.at(-1).request_id
  doc(1, 'input-B', advisory('input-B'), { request_id })
  assert.equal(state().simulationPreflight.revision_id, 'input-B')
  assert.doesNotMatch(toolbar(state()).html(), /PLA candidate/)
  mesh(1, 'input-B', { request_id }); assert.equal(state().pendingEdits, 0)
  assert.match(toolbar(state()).html(), /PLA candidate/)
  state().disconnect()
})
check('pending transactional replacements hide evidence and a refused write preserves the original advisory', () => {
  const { state, socket } = session()
  assert.equal(state().createVariant('Alternative', 'current', 'input-A'), true)
  assert.equal(state().pendingEdits, 1); assert.doesNotMatch(toolbar(state()).html(), /PLA candidate/)
  socket.receive({ type: 'error', request_id: socket.sent.at(-1).request_id, message: 'Save failed.' })
  assert.equal(state().pendingEdits, 0); assert.match(toolbar(state()).html(), /PLA candidate/)
  state().disconnect()
})
function rejectsMismatched(parser = preflight) {
  const { state, doc } = session({ parser })
  doc(1, 'input-B', advisory('input-A'))
  assert.equal(state().simulationPreflight, null, 'mismatched advisory identity must remain unknown')
  state().disconnect()
}
check('document payload rejects mismatched advisory identity', () => rejectsMismatched())
check('malformed and nonfinite evidence stays unknown instead of becoming an empty pass', () => {
  for (const payload of [null, {}, advisory('input-A', { status: 'pass' }), advisory('input-A', { tier1_ceiling_pa: Infinity }),
    advisory('input-A', { declared_insert_count: -1 }), advisory('input-A', { declared_insert_count: 1.5 }),
    advisory('input-A', { high_stiffness_materials: [null] }), advisory('input-A', { high_stiffness_materials: [{ name: 'bad', youngs_modulus_pa: NaN }] }),
    advisory('input-A', { high_stiffness_materials: [{ name: 'below', youngs_modulus_pa: 1 }] })]) {
    assert.equal(preflight.readSimulationPreflight(payload, 'input-A'), null)
  }
  const raw = advisory(), copy = preflight.readSimulationPreflight(raw, 'input-A')
  raw.high_stiffness_materials[0].name = 'mutated'; assert.equal(copy.high_stiffness_materials[0].name, 'PLA candidate')
})
check('removing advisory hydration is detected', () => {
  const changed = storeCode.replace('simulationPreflight: readSimulationPreflight(msg.simulation_preflight, msg.revision_id)', 'simulationPreflight: null')
  assert.notEqual(changed, storeCode); assert.throws(() => hydration({ code: changed }), /document advisory must hydrate/)
})
check('removing input identity validation is detected', () => {
  const changed = parserCode.replace('value.revision_id !== revisionId ||', '')
  assert.notEqual(changed, parserCode); assert.throws(() => rejectsMismatched(compile(changed)), /mismatched advisory identity/)
})
check('showing candidate details during pending edits is detected', () => {
  const changed = noticeCode.replace("status === 'connected' && pendingEdits === 0", "status === 'connected'")
  assert.notEqual(changed, noticeCode); assert.throws(() => hiddenDetails({ notice: changed }), /stale candidate details must be hidden/)
})
check('coupling animation requests to selected solve quality is detected', () => {
  const changed = toolbarCode.replace("requestAnimation(animateMode, animateMode === 'ramp' ? 10 : 32)", "requestAnimation(quality, animateMode === 'ramp' ? 10 : 32)")
  assert.notEqual(changed, toolbarCode); assert.throws(() => launches({ code: changed }), assert.AssertionError)
})
console.log(`Simulation preflight: ${checks} checks passed (including four detected mutations)`)
