/** Actual authoring/selector components and store dispatch; no geometry solve. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'
import * as patterns from './src/patternInputs.ts'
const require = createRequire(import.meta.url)
const src = fileURLToPath(new URL('./src/', import.meta.url))
const sphere = { id: 'sphere', type: 'Sphere', name: 'Source sphere', params: { radius: 4 }, inputs: [] }
const other = { ...sphere, id: 'other', name: 'Other source' }
const linear = { id: 'linear', type: 'LinearPattern', name: 'Row', params: { direction: [1,0,0], spacing: 20, count: 3 }, inputs: ['sphere'] }
const circular = { id: 'circular', type: 'CircularPattern', name: 'Ring', params: { center: [0,0,0], axis: 'z', count: 4 }, inputs: ['linear'] }
const support = { id: 'support', type: 'FixedSupport', name: 'Support', params: { selector_kind: 'provenance', selector_params: { node_id: 'sphere' } }, inputs: ['circular'] }
const nestedPath = [{ pattern_id: 'circular', index: 1 }, { pattern_id: 'linear', index: 1 }]
const fixtureNodes = [sphere, other, linear, circular, support]
const snapshot = (patch = {}) => ({ ...store.useDocStore.getState(), projectId: 'fixture', status: 'connected', revisionId: 'input-A',
  documentEpoch: 1, variantActivationId: 'activation-A', activeVariantId: 'main', pendingEdits: 0, projectJob: null, pendingJob: null,
  nodes: Object.fromEntries(fixtureNodes.map(node => [node.id, node])), order: fixtureNodes.map(node => node.id), rootId: support.id,
  selectedNodeId: sphere.id, nodeNotes: {}, addNode() {}, setParam() {}, setProvenancePickMode() {}, ...patch })

function loader(state, { hooks, mutation = {}, latest = () => state } = {}) {
  const cache = new Map()
  function load(path) {
    if (path.endsWith('.css')) return {}
    if (path === resolve(src, 'store.ts')) return { ...store, useDocStore: Object.assign(selector => selector(typeof state === 'function' ? state() : state), { getState: latest }) }
    if (cache.has(path)) return cache.get(path)
    let source = readFileSync(path, 'utf8')
    const change = mutation[path.slice(src.length).replaceAll('\\', '/')]
    if (change) { const changed = change(source); assert.notEqual(changed, source, 'mutation anchor exists'); source = changed }
    const exports = {}; cache.set(path, exports)
    const deps = id => {
      if (id === 'react' && hooks) return hooks
      if (!id.startsWith('.')) return require(id)
      const base = resolve(dirname(path), id)
      const file = [base, base + '.ts', base + '.tsx'].find(existsSync)
      assert.ok(file, id); return load(file)
    }
    new Function('require', 'exports', ts.transpileModule(source, { compilerOptions: { jsx: ts.JsxEmit.ReactJSX,
      module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText)(deps, exports)
    return exports
  }
  return load
}
function harness(component, state = snapshot(), props = {}, mutation) {
  const slots = []; let at = 0, tree
  const host = { state, latest: null, props, tree: () => tree }
  const hooks = { useState(initial) { const i = at++; if (!(i in slots)) slots[i] = typeof initial === 'function' ? initial() : initial
    return [slots[i], value => { slots[i] = typeof value === 'function' ? value(slots[i]) : value }] } }
  const load = loader(() => host.state, { hooks, mutation, latest: () => host.latest ?? host.state })
  const path = component === 'ProvenanceControls' ? 'ProvenanceControls' : 'PatternAuthoring'
  const exports = load(resolve(src, `components/${path}.tsx`))
  host.render = () => { at = 0; tree = exports[component === 'ProvenanceControls' ? 'default' : component](host.props); return tree }
  host.render(); return host
}
function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements)
  if (!tree?.props) return []
  if (typeof tree.type === 'function') return elements(tree.type(tree.props))
  return [tree, ...elements(tree.props.children)]
}
function text(tree) {
  if (Array.isArray(tree)) return tree.map(text).join('')
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree)
  if (typeof tree?.type === 'function') return text(tree.type(tree.props))
  return tree?.props ? text(tree.props.children) : ''
}
function find(host, type, label) {
  const item = elements(host.tree()).find(item => item.type === type && (type === 'button' ? text(item) === label : item.props['aria-label'] === label))
  assert.ok(item, `missing ${type} ${label}`); return item
}
const button = (host, label) => find(host, 'button', label)
function change(host, label, value, type = 'input') { find(host, type, label).props.onChange({ target: { value } }); host.render() }
function render(component, state, mutation) {
  const load = loader(state, { mutation })
  return renderToStaticMarkup(React.createElement(load(resolve(src, `components/${component}.tsx`)).default,
    component === 'Toolbar' ? { embedded: true, projects: [], onNewProject() {}, onSwitchProject() {} } : {}))
}
let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('Toolbar retains existing tools and exposes both patterns and their placement/resource limitations', () => {
  const html = render('Toolbar', snapshot())
  for (const label of ['+ Add centered shell', 'Materials &amp; loads', 'Solve', 'Linear pattern', 'Circular pattern', 'Pattern input feature', '64 expanded leaf evaluations', 'Negative spacing', 'zero spacing']) assert.ok(html.includes(label), label)
  const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  change(host, 'Pattern type', 'CircularPattern', 'select')
  assert.match(text(host.tree()), /Position the source away from the axis/)
  assert.match(text(host.tree()), /Patterns do not automatically qualify a physical result/)
  button(host, '+ Add circular pattern').props.onClick()
  assert.deepEqual(writes, [['CircularPattern', { count: 4, center: [0,0,0], axis: 'z' }, ['sphere']]])
})

await check('linear creation preserves explicit input, normalized direction intent, zero and negative spacing', () => {
  for (const spacing of ['0', '-12.5']) {
    const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }))
    change(host, 'Pattern input feature', 'other', 'select')
    change(host, 'Direction x', '2'); change(host, 'Direction y', '-1'); change(host, 'Spacing (mm)', spacing)
    button(host, '+ Add linear pattern').props.onClick()
    assert.deepEqual(writes, [['LinearPattern', { count: 3, direction: [2,-1,0], spacing: Number(spacing) }, ['other']]])
  }
})

function invalidInputs(mutation) {
  for (const [label, value] of [['Copy count (includes original)', '0'], ['Copy count (includes original)', '1.5'], ['Copy count (includes original)', '1000000000'],
    ['Spacing (mm)', ''], ['Spacing (mm)', 'NaN'], ['Spacing (mm)', 'Infinity'], ['Spacing (mm)', '1e-40'], ['Spacing (mm)', '3e38'], ['Direction x', '0']]) {
    const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }), {}, mutation)
    change(host, label, value); button(host, '+ Add linear pattern').props.onClick()
    assert.deepEqual(writes, [], `invalid ${label}=${value} reached optimistic store`)
  }
}
await check('invalid counts, zero direction, blank/nonfinite/unrepresentable values and overflowing offsets never mutate', () => invalidInputs())
await check('circular numeric center and explicit axis edits are validated before creation', () => {
  const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  change(host, 'Pattern type', 'CircularPattern', 'select'); change(host, 'Rotation center (mm) y', '1e40')
  button(host, '+ Add circular pattern').props.onClick(); assert.deepEqual(writes, [])
  change(host, 'Rotation center (mm) y', '-8'); change(host, 'Rotation axis', 'x', 'select')
  button(host, '+ Add circular pattern').props.onClick()
  assert.deepEqual(writes[0][1], { count: 4, center: [0,-8,0], axis: 'x' })
})
await check('source ancestry rejects metadata but ordinary supports remain available after the pattern', () => {
  for (const type of ['FixedSupport', 'AppliedLoad', 'AppliedPressure', 'Gravity', 'ObstacleContact', 'SelfContact', 'RigidInclusion']) {
    const blocked = { ...support, type }
    const writes = []; const host = harness('PatternCreate', snapshot({ selectedNodeId: support.id, nodes: { ...snapshot().nodes, support: blocked }, addNode: (...args) => writes.push(args) }))
    button(host, '+ Add linear pattern').props.onClick(); assert.deepEqual(writes, [])
    assert.match(text(host.tree()), /Pattern the geometry first/)
  }
  const html = render('Toolbar', snapshot()); assert.match(html, /Fixed support|Fixed Support|FixedSupport/)
})

function nestedBudget(mutation) {
  const writes = []; const host = harness('PatternParameter', snapshot({ selectedNodeId: 'linear' }), { node: linear, name: 'count', setParam: (...args) => writes.push(args) }, mutation)
  change(host, 'Copy count (includes original)', '17'); button(host, 'Apply count').props.onClick()
  assert.deepEqual(writes, [], 'inner count must account for downstream circular multiplier')
  assert.match(text(host.tree()), /64 expanded leaf evaluations/)
  change(host, 'Copy count (includes original)', '16'); button(host, 'Apply count').props.onClick()
  assert.deepEqual(writes, [['count', 16, true]])
}
await check('editing an inner count checks downstream multiplication and accepts the 64-unit boundary', () => nestedBudget())
await check('combined/reused sources count each evaluation edge, while unrelated nonpattern graphs are unaffected', () => {
  const union = { id: 'union', type: 'Union', name: '', params: {}, inputs: ['sphere','sphere'] }
  const graph = { sphere, union, pattern: { ...linear, id: 'pattern', inputs: ['union'], params: { ...linear.params, count: 33 } } }
  assert.match(patterns.patternGraphIssue(graph), /64 expanded/)
  assert.equal(patterns.patternGraphIssue({ sphere, union: { ...union, inputs: Array(100).fill('sphere') } }), null)
})
await check('an inner edit cannot push a downstream ordinary union above the total pattern budget', () => {
  const row = { ...linear, params: { ...linear.params, count: 32 } }
  const ring = { ...circular, inputs: ['sphere'], params: { ...circular.params, count: 32 } }
  const union = { id: 'union', type: 'Union', name: 'Both patterns', params: {}, inputs: ['linear', 'circular'] }
  const writes = []
  const host = harness('PatternParameter', snapshot({ selectedNodeId: 'linear', rootId: 'union', nodes: { sphere, linear: row, circular: ring, union } }),
    { node: row, name: 'count', setParam: (...args) => writes.push(args) })
  change(host, 'Copy count (includes original)', '33'); button(host, 'Apply count').props.onClick()
  assert.deepEqual(writes, [], 'ordinary composite root must enforce combined pattern work')
  assert.match(text(host.tree()), /64 expanded leaf evaluations/)
})

function staleClick(mutation) {
  const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }), {}, mutation)
  host.latest = { ...host.state, documentEpoch: 2 }
  button(host, '+ Add linear pattern').props.onClick()
  assert.deepEqual(writes, [], 'late click must read current input epoch')
}
await check('creation and edit drafts remain visible but cannot overwrite revised or switched inputs', () => {
  staleClick()
  const writes = []; const host = harness('PatternCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  change(host, 'Spacing (mm)', '7')
  host.state = { ...host.state, revisionId: 'new', variantActivationId: 'new', documentEpoch: 2 }; host.render()
  assert.equal(find(host, 'input', 'Spacing (mm)').props.value, '7')
  assert.equal(button(host, '+ Add linear pattern').props.disabled, true)
  button(host, '+ Add linear pattern').props.onClick(); assert.deepEqual(writes, [])
  button(host, 'Reload pattern inputs').props.onClick(); host.render()
  assert.equal(find(host, 'input', 'Spacing (mm)').props.value, '20')
  const param = harness('PatternParameter', snapshot({ selectedNodeId: 'linear' }), { node: linear, name: 'direction', setParam: (...args) => writes.push(args) })
  change(param, 'Direction y', '2'); param.latest = { ...param.state, selectedNodeId: 'other' }
  button(param, 'Apply direction').props.onClick(); assert.deepEqual(writes, [])
  param.latest = null; param.state = { ...param.state, documentEpoch: 2 }; param.render()
  assert.equal(button(param, 'Apply direction').props.disabled, true)
})
await check('pattern parameter forms are reachable and apply one complete parameter at a time', () => {
  for (const node of [linear, circular]) {
    const html = render('ParamPanel', snapshot({ selectedNodeId: node.id }))
    assert.match(html, /Pattern parameters/); assert.match(html, /Apply count/); assert.doesNotMatch(html, /no editable params/)
  }
  const writes = []; const host = harness('PatternParameter', snapshot({ selectedNodeId: 'linear' }), { node: linear, name: 'direction', setParam: (...args) => writes.push(args) })
  change(host, 'Direction y', '-3'); button(host, 'Apply direction').props.onClick()
  assert.deepEqual(writes, [['direction', [1,-3,0], true]])
})
await check('shared work, pending edits and disconnection block pattern mutations', () => {
  for (const patch of [{ status: 'disconnected' }, { pendingEdits: 1 }, { projectJob: { id: 'job', state: 'running' } }]) {
    const writes = []; const host = harness('PatternCreate', snapshot({ ...patch, addNode: (...args) => writes.push(args) }))
    assert.equal(button(host, '+ Add linear pattern').props.disabled, true); button(host, '+ Add linear pattern').props.onClick(); assert.deepEqual(writes, [])
  }
})

function selector(path, patch = {}) {
  const node = { ...support, params: { ...support.params, selector_params: { node_id: 'sphere', ...(path === undefined ? {} : { occurrence_path: path }) } } }
  const writes = [], modes = []
  const state = snapshot({ selectedNodeId: 'support', ...patch, setProvenancePickMode: (...args) => modes.push(args) })
  const host = harness('ProvenanceControls', state, { node, leaves: [sphere, other], setParam: (...args) => writes.push(args) })
  return { host, writes, modes, node }
}
await check('all-copy mode stays omitted, and arming one occurrence never invents or writes a path', () => {
  const { host, writes, modes } = selector()
  assert.equal(find(host, 'select', 'Feature copy selection').props.value, 'source')
  change(host, 'Feature copy selection', 'occurrence', 'select')
  assert.deepEqual(modes, [['support', 'occurrence']]); assert.deepEqual(writes, [])
  host.state = { ...host.state, provenancePickMode: { nodeId: 'support', mode: 'occurrence' } }; host.render()
  assert.match(text(host.tree()), /No individual occurrence is saved yet/)
  assert.equal(find(host, 'select', 'Source feature').props.disabled, true)
})
await check('explicit empty paths remain individual unpatterned selections, and nested labels use human names/one-based indices', () => {
  const plain = selector([]); assert.equal(find(plain.host, 'select', 'Feature copy selection').props.value, 'occurrence')
  assert.match(text(plain.host.tree()), /unpatterned source only/)
  const nested = selector(nestedPath); assert.match(text(nested.host.tree()), /Ring: copy 2 → Row: copy 2/)
  assert.doesNotMatch(text(nested.host.tree()), /saved path is retained/)
})
await check('malformed saved path entries render an unreadable-path warning with repair controls instead of crashing', () => {
  for (const path of [[null], ['broken'], [3], [{ pattern_id: 'linear', index: '1' }]]) {
    const { node } = selector(path)
    const html = render('ParamPanel', snapshot({ selectedNodeId: 'support', nodes: { ...snapshot().nodes, support: node } }))
    assert.match(html, /Saved occurrence: unreadable path/)
    assert.match(html, /saved occurrence path is invalid/)
    assert.match(html, /Pick a replacement occurrence/)
    assert.match(html, /Use all copies instead/)
  }
})
await check('removed-count paths stay visible with repair actions; explicit all-copy choice removes the path', () => {
  const { host, writes } = selector(nestedPath, { nodes: { ...snapshot().nodes, linear: { ...linear, params: { ...linear.params, count: 1 } } } })
  assert.match(text(host.tree()), /saved copy no longer exists/); assert.match(text(host.tree()), /saved path is retained/)
  assert.match(text(host.tree()), /Row: copy 2/); assert.deepEqual(writes, [])
  button(host, 'Use all copies instead').props.onClick()
  assert.deepEqual(writes, [['selector_params', { node_id: 'sphere' }, true]])
  const all = selector(); change(all.host, 'Source feature', 'other', 'select')
  assert.deepEqual(all.writes, [['selector_params', { node_id: 'other' }, true]])
})
await check('full paths must reach the active leaf and nested order is significant', () => {
  const nodes = snapshot().nodes
  assert.equal(patterns.occurrencePathIssue(nodes, 'support', 'sphere', nestedPath), null)
  for (const path of [[], nestedPath.slice(1), [...nestedPath].reverse(), [{ pattern_id: 'circular', index: -1 }], null]) assert.ok(patterns.occurrencePathIssue(nodes, 'support', 'sphere', path))
  assert.equal(patterns.occurrencePathIssue(nodes, 'sphere', 'sphere', []), null)
})

class Socket {
  static OPEN = 1; static last; readyState = 1; sent = []
  constructor() { Socket.last = this }
  send(value) { this.sent.push(JSON.parse(value)) }
  close() { this.readyState = 3 }
  receive(value) { this.onmessage({ data: JSON.stringify(value) }) }
}
globalThis.WebSocket = Socket
globalThis.window = { location: { protocol: 'http:', host: 'fixture' } }
const doc = (nodes = fixtureNodes, revision = 0, identity = 'input-A', request_id, root = 'support') => ({ type: 'document', nodes,
  revision, revision_id: identity, variant_activation_id: 'activation-A', name: 'Patterns', order: nodes.map(node => node.id), root, request_id })
const mesh = (revision = 0, identity = 'input-A', request_id) => ({ type: 'mesh', revision, revision_id: identity, request_id, vertices: [], faces: [], stiffness: [] })
function connect(instance = store.useDocStore, nodes, root) {
  instance.getState().connect('fixture'); const socket = Socket.last; socket.onopen()
  socket.receive(doc(nodes, 0, 'input-A', undefined, root)); socket.receive(mesh()); instance.getState().selectNode('support'); return socket
}
const tick = () => new Promise(resolve => setTimeout(resolve, 0))
const hit = (patch = {}) => ({ node_id: 'sphere', name: 'Source sphere', inside: true, revision_id: 'input-A', occurrence_path: nestedPath, ...patch })
async function picked(mode, response, instance = store.useDocStore, nodes, root) {
  const socket = connect(instance, nodes, root); let request
  globalThis.fetch = async (url, init) => { request = { url, body: JSON.parse(init.body) }; return { ok: true, json: async () => response } }
  instance.getState().setProvenancePickMode('support', mode); instance.getState().pickFeatureInto('support', [0,0,0]); await tick()
  return { socket, request }
}
await check('actual pick request is revision-pinned; all-copy mode omits path while occurrence mode persists the complete path', async () => {
  const all = await picked('source', hit()); assert.equal(all.request.body.expected_revision_id, 'input-A')
  assert.deepEqual(all.socket.sent.at(-1).value, { node_id: 'sphere' })
  const one = await picked('occurrence', hit()); assert.deepEqual(one.socket.sent.at(-1).value, { node_id: 'sphere', occurrence_path: nestedPath })
  assert.equal(one.socket.sent.at(-1).expected_variant_activation_id, 'activation-A')
})
async function emptyPath(instance = store.useDocStore) {
  const plainSupport = { ...support, inputs: ['sphere'] }
  const { socket } = await picked('occurrence', hit({ occurrence_path: [] }), instance, [sphere, plainSupport])
  assert.deepEqual(socket.sent.at(-1)?.value, { node_id: 'sphere', occurrence_path: [] }, 'empty path must stay an individual unpatterned occurrence')
}
await check('actual store preserves explicit empty occurrence paths without collapsing them to all copies', () => emptyPath())
async function wrongIdentity(instance = store.useDocStore) {
  for (const revision_id of ['other', undefined]) {
    const { socket } = await picked('source', hit({ revision_id }), instance)
    assert.equal(socket.sent.length, 0, 'mismatched or absent modern pick identity must not mutate')
    assert.match(instance.getState().errorMessage, /revision/)
  }
}
await check('mismatched/missing modern identities, absent/invalid occurrence paths and missed surfaces fail closed', async () => {
  await wrongIdentity()
  for (const patch of [{ occurrence_path: undefined }, { occurrence_path: [] }, { occurrence_path: [...nestedPath].reverse() }, { inside: false }]) {
    const { socket } = await picked('occurrence', hit(patch)); assert.equal(socket.sent.length, 0)
  }
})
async function latePick(change, instance = store.useDocStore) {
  const socket = connect(instance); let resolveResponse
  globalThis.fetch = () => new Promise(resolve => { resolveResponse = resolve })
  instance.getState().setProvenancePickMode('support', 'occurrence'); instance.getState().pickFeatureInto('support', [0,0,0])
  change(instance, socket); const before = socket.sent.length
  resolveResponse({ ok: true, json: async () => hit() }); await tick()
  assert.equal(socket.sent.length, before, 'late pick changed a newer selection or design')
}
await check('pending picks cannot cross project, revision, selected-target or pick-mode changes (including away and back)', async () => {
  for (const change of [s => s.getState().connect('other'), (s, ws) => ws.receive(doc(fixtureNodes, 1, 'remote')),
    s => { s.getState().selectNode('other'); s.getState().selectNode('support') },
    s => { s.getState().setProvenancePickMode('support', 'source'); s.getState().setProvenancePickMode('support', 'occurrence') }]) await latePick(change)
})
await check('normal node transport and document reload retain pattern parameters and saved occurrence paths', () => {
  const socket = connect(); const state = () => store.useDocStore.getState()
  state().addNode('LinearPattern', { count: 3, direction: [0,1,0], spacing: -12 }, ['sphere'])
  const message = socket.sent.at(-1)
  assert.equal(message.node_type, 'LinearPattern'); assert.deepEqual(message.input_ids, ['sphere']); assert.equal(message.set_root, true)
  const saved = { ...support, params: { ...support.params, selector_params: { node_id: 'sphere', occurrence_path: nestedPath } } }
  const nodes = [sphere, { ...linear, params: message.params }, circular, saved]
  socket.receive(doc(nodes, 1, 'saved', message.request_id)); socket.receive(mesh(1, 'saved', message.request_id))
  state().disconnect(); connect(store.useDocStore, nodes)
  assert.deepEqual(state().nodes.linear.params, message.params)
  assert.deepEqual(state().nodes.support.params.selector_params.occurrence_path, nestedPath)
  assert.equal(state().provenancePickMode, null)
})

function replace(from, to) { return input => { assert.ok(input.includes(from), from); return input.replace(from, to) } }
function mutatedStore(from, to) {
  const source = readFileSync(resolve(src, 'store.ts'), 'utf8'); const exports = {}
  new Function('require', 'exports', ts.transpileModule(replace(from,to)(source), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText)
    (id => id.startsWith('.') ? require(resolve(src, id)) : require(id), exports)
  return exports.useDocStore
}
await check('removing numeric range validation is detected before optimistic writes', () => {
  assert.throws(() => invalidInputs({ 'patternInputs.ts': replace('(value === 0 || (Math.abs(value) >= FLOAT_MIN && Math.abs(value) <= FLOAT_MAX))', 'true') }), /invalid Spacing \(mm\)=1e-40/)
})
await check('ignoring nested work is detected by the inner-count component regression', () => {
  assert.throws(() => nestedBudget({ 'patternInputs.ts': replace('Number(node.params.count) * source', 'Number(node.params.count)') }), /inner count must account/)
})
await check('removing the live epoch guard is detected by the stale handler regression', () => {
  assert.throws(() => staleClick({ 'components/PatternAuthoring.tsx': replace('draft.epoch !== current.epoch ||', '') }), /late click must read/)
})
await check('collapsing an empty occurrence path to source-wide is detected by real transport', async () => {
  const instance = mutatedStore("...(mode === 'occurrence' ? { occurrence_path: hit.occurrence_path } : {})", "...(mode === 'occurrence' && hit.occurrence_path?.length ? { occurrence_path: hit.occurrence_path } : {})")
  await assert.rejects(() => emptyPath(instance), /empty path must stay/)
})
await check('removing revision binding is detected by wrong-input transport regression', async () => {
  const instance = mutatedStore('revisionId && hit.revision_id !== revisionId', 'false')
  await assert.rejects(() => wrongIdentity(instance), /modern pick identity/)
})
store.useDocStore.getState().disconnect()
console.log(`Pattern authoring and occurrence selection: ${checks} checks passed (including five detected mutations)`)
