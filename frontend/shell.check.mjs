/** Real shell authoring handlers, rendered tools/selectors, and normal WebSocket node transport. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'

const require = createRequire(import.meta.url)
const src = fileURLToPath(new URL('./src/', import.meta.url))
const source = readFileSync(resolve(src, 'components/ShellAuthoring.tsx'), 'utf8')
const sphere = { id: 'source-A', type: 'Sphere', name: 'Source sphere A', params: { radius: 10 }, inputs: [] }
const unrelated = { id: 'inactive-B', type: 'Sphere', name: 'Inactive larger B', params: { radius: 20 }, inputs: [] }
const shell = { id: 'shell', type: 'Shell', name: 'Shell around A', params: { thickness: 2 }, inputs: [sphere.id] }
const support = { id: 'support', type: 'FixedSupport', name: 'Support', params: { selector_kind: 'provenance', selector_params: { node_id: sphere.id } }, inputs: [shell.id] }
const snapshot = (patch = {}) => ({ ...store.useDocStore.getState(), projectId: 'fixture', projectName: 'Fixture', status: 'connected',
  revisionId: 'input-A', variantActivationId: 'activation-A', activeVariantId: 'main', documentEpoch: 1,
  nodes: { [sphere.id]: sphere, [unrelated.id]: unrelated, [shell.id]: shell, [support.id]: support },
  order: [sphere.id, unrelated.id, shell.id, support.id], rootId: support.id, selectedNodeId: sphere.id,
  pendingEdits: 0, projectJob: null, pendingJob: null, solving: false, animating: false, analysisRunning: false,
  nodeNotes: {}, addNode() {}, setParam() {}, ...patch })

function harness(component, state = snapshot(), props = {}, mutation) {
  const slots = []
  let index = 0, tree
  const host = { state, latest: null, props, tree: () => tree }
  const react = { useState(initial) {
    const at = index++
    if (!(at in slots)) slots[at] = typeof initial === 'function' ? initial() : initial
    return [slots[at], value => { slots[at] = typeof value === 'function' ? value(slots[at]) : value }]
  } }
  const useDocStore = Object.assign(selector => selector(host.state), { getState: () => host.latest ?? host.state })
  const dependencies = id => id === 'react' ? react : id === '../store' ? { ...store, useDocStore }
    : id.endsWith('.css') ? {} : require(id)
  const input = mutation ? mutation(source) : source
  if (mutation) assert.notEqual(input, source, 'shell mutation must change the actual source')
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(input, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  host.render = () => { index = 0; tree = exports[component](host.props); return tree }
  host.render()
  return host
}

function render(component, state, mutation) {
  const cache = new Map()
  function load(path) {
    if (path.endsWith('.css')) return {}
    if (path === resolve(src, 'store.ts')) return { ...store, useDocStore: Object.assign(selector => selector(state), { getState: () => state }) }
    if (cache.has(path)) return cache.get(path)
    let input = readFileSync(path, 'utf8')
    if (mutation && path.endsWith(component + '.tsx')) {
      const changed = mutation(input)
      assert.notEqual(changed, input, 'rendered mutation must change the actual component')
      input = changed
    }
    const exports = {}
    cache.set(path, exports)
    const dependencies = id => {
      if (!id.startsWith('.')) return require(id)
      const base = resolve(dirname(path), id)
      const resolved = [base, base + '.ts', base + '.tsx'].find(candidate => existsSync(candidate))
      assert.ok(resolved, `unknown component dependency: ${id}`)
      return load(resolved)
    }
    new Function('require', 'exports', ts.transpileModule(input, { compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
    } }).outputText)(dependencies, exports)
    return exports
  }
  return renderToStaticMarkup(React.createElement(load(resolve(src, 'components', component + '.tsx')).default,
    component === 'Toolbar' ? { embedded: true, projects: [], onNewProject() {}, onSwitchProject() {} } : {}))
}

function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements)
  return tree && typeof tree === 'object' && tree.props ? [tree, ...elements(tree.props.children)] : []
}
function text(tree) {
  if (Array.isArray(tree)) return tree.map(text).join('')
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree)
  return tree?.props ? text(tree.props.children) : ''
}
function find(tree, type, predicate = () => true) {
  const found = elements(tree).find(item => item.type === type && predicate(item))
  assert.ok(found, `missing ${type}`)
  return found
}
const button = (host, label) => find(host.tree(), 'button', item => text(item) === label)
function input(host) { return find(host.tree(), 'input', item => item.props.type === 'number') }
function edit(host, value) { input(host).props.onChange({ target: { value } }); host.render() }
let checks = 0
function check(name, run) { run(); checks++; console.log('ok    ' + name) }

check('actual Toolbar preserves shape and solve controls and exposes the centered shell with its limits', () => {
  const html = render('Toolbar', snapshot())
  for (const type of ['Box', 'Sphere', 'Cylinder', 'Cone', 'Torus', 'SketchExtrude', 'Revolve', 'Loft', 'Sweep']) assert.ok(html.includes(`value="${type}"`), type)
  for (const label of ['Shape tools', 'Materials &amp; loads', 'Solve', 'Compare materials', '+ Add centered shell', 'Shell input feature']) assert.ok(html.includes(label), label)
  assert.match(html, /half the thickness inward and half outward/)
  assert.match(html, /only where the input field measures signed distance/)
  assert.match(html, /Large thickness can erase the cavity/)
  assert.match(html, /coarse preview may miss a thin band/)
  assert.doesNotMatch(html, /abs\(field\)/)
})

check('creation uses exactly the explicit input and accepts positive sizes without an arbitrary CAD cap', () => {
  const writes = []
  const host = harness('ShellCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  assert.equal(find(host.tree(), 'select').props.value, sphere.id)
  assert.equal(input(host).props.value, '2')
  find(host.tree(), 'select').props.onChange({ target: { value: unrelated.id } }); host.render()
  edit(host, '1200')
  button(host, '+ Add centered shell').props.onClick()
  assert.deepEqual(writes, [['Shell', { thickness: 1200 }, [unrelated.id]]])
  const rootFallback = harness('ShellCreate', snapshot({ selectedNodeId: null }))
  assert.equal(find(rootFallback.tree(), 'select').props.value, support.id)
  const lastFallback = harness('ShellCreate', snapshot({ selectedNodeId: null, rootId: null }))
  assert.equal(find(lastFallback.tree(), 'select').props.value, support.id)
  const empty = harness('ShellCreate', snapshot({ nodes: {}, order: [], selectedNodeId: null, rootId: null }))
  assert.equal(button(empty, '+ Add centered shell').props.disabled, true)
})

function invalidCreation(mutation) {
  const writes = []
  const saved = { kind: 'waterline' }
  const host = harness('ShellCreate', snapshot({ analysis: saved, addNode: (...args) => writes.push(args) }), {}, mutation)
  for (const value of ['', ' ', '0', '-1', 'NaN', 'Infinity', '1e-40', '1e40']) {
    edit(host, value)
    button(host, '+ Add centered shell').props.onClick()
    assert.deepEqual(writes, [], `invalid shell thickness ${value} reached the optimistic store`)
    assert.equal(host.state.analysis, saved)
  }
}
check('blank, non-positive, non-finite and unrepresentable thickness never reaches the optimistic store', () => invalidCreation())

check('normal float32 half-band limits are accepted and the numeric range is explained outside them', () => {
  const writes = []
  const host = harness('ShellCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  for (const value of [2 * 2 ** -126, 2 * (2 - 2 ** -23) * 2 ** 127]) {
    edit(host, String(value)); button(host, '+ Add centered shell').props.onClick(); host.render()
  }
  assert.equal(writes.length, 2)
  edit(host, '1e40')
  assert.match(text(host.tree()), /supported numeric range/)
})

function staleCreation(mutation) {
  const writes = []
  const host = harness('ShellCreate', snapshot({ addNode: (...args) => writes.push(args) }), {}, mutation)
  const add = button(host, '+ Add centered shell')
  host.latest = { ...host.state, documentEpoch: 2 }
  add.props.onClick()
  assert.deepEqual(writes, [], 'stale Shell creation ignored the live document epoch')
}
check('creation rereads the live document before adding and explicit drafts require reload after variant switches', () => {
  staleCreation()
  const writes = []
  const host = harness('ShellCreate', snapshot({ addNode: (...args) => writes.push(args) }))
  find(host.tree(), 'select').props.onChange({ target: { value: sphere.id } }); host.render()
  edit(host, '3')
  host.state = { ...host.state, variantActivationId: 'activation-B', revisionId: 'input-B', documentEpoch: 2 }
  host.render()
  assert.equal(input(host).props.value, '3')
  assert.equal(button(host, '+ Add centered shell').props.disabled, true)
  button(host, '+ Add centered shell').props.onClick()
  assert.deepEqual(writes, [])
  assert.match(text(host.tree()), /active variant changed/)
  button(host, 'Reload shell inputs').props.onClick(); host.render()
  assert.equal(input(host).props.value, '2')
  assert.equal(button(host, '+ Add centered shell').props.disabled, false)
})

check('Shell parameters are reachable, keep invalid text local and commit an explicit valid value once', () => {
  const html = render('ParamPanel', snapshot({ selectedNodeId: shell.id }))
  assert.match(html, /Shell parameters/)
  assert.match(html, /Apply shell thickness/)
  assert.match(html, /Input feature: <span>Source sphere A · Sphere<\/span>/)
  assert.doesNotMatch(html, /no editable params for Shell/)
  const writes = []
  const host = harness('ShellParams', snapshot({ selectedNodeId: shell.id }), { node: shell, setParam: (...args) => writes.push(args) })
  for (const value of ['', '0', '-4', 'NaN', 'Infinity', '1e-40', '1e40']) {
    edit(host, value)
    button(host, 'Apply shell thickness').props.onClick()
    input(host).props.onKeyDown({ key: 'Enter', preventDefault() {} })
    assert.deepEqual(writes, [])
    assert.equal(shell.params.thickness, 2)
  }
  edit(host, '4.25')
  assert.deepEqual(writes, [])
  button(host, 'Apply shell thickness').props.onClick()
  assert.deepEqual(writes, [['thickness', 4.25, true]])
})

check('stale parameter drafts cannot overwrite remote edits or a different selected node', () => {
  const writes = []
  const host = harness('ShellParams', snapshot({ selectedNodeId: shell.id }), { node: shell, setParam: (...args) => writes.push(args) })
  edit(host, '6')
  const apply = button(host, 'Apply shell thickness')
  for (const patch of [{ documentEpoch: 2 }, { projectId: 'other' }, { selectedNodeId: sphere.id }]) {
    host.latest = { ...host.state, ...patch }; apply.props.onClick()
  }
  host.latest = null
  host.state = { ...host.state, revisionId: 'remote', documentEpoch: 2 }
  host.props = { ...host.props, node: { ...shell, params: { thickness: 7 } } }; host.render()
  assert.equal(input(host).props.value, '6')
  assert.equal(button(host, 'Apply shell thickness').props.disabled, true)
  assert.match(text(host.tree()), /design changed while you were editing/)
  button(host, 'Reload saved thickness').props.onClick(); host.render()
  assert.equal(input(host).props.value, '7')
  assert.deepEqual(writes, [])
})

check('pending edits, disconnection and shared calculations block both shell mutations', () => {
  const writes = []
  for (const patch of [{ status: 'disconnected' }, { pendingEdits: 1 }, { projectJob: { id: 'other', state: 'running' } }]) {
    const state = snapshot({ ...patch, selectedNodeId: shell.id, addNode: (...args) => writes.push(args) })
    const create = harness('ShellCreate', state)
    assert.equal(button(create, '+ Add centered shell').props.disabled, true)
    button(create, '+ Add centered shell').props.onClick()
    const params = harness('ShellParams', state, { node: shell, setParam: (...args) => writes.push(args) })
    edit(params, '3')
    assert.equal(button(params, 'Apply shell thickness').props.disabled, true)
    button(params, 'Apply shell thickness').props.onClick()
  }
  assert.deepEqual(writes, [])
})

function provenance(mutation) {
  const html = render('ParamPanel', snapshot({ selectedNodeId: support.id }), mutation)
  assert.match(html, /<option value="source-A" selected="">Source sphere A<\/option>/)
  assert.doesNotMatch(html, /<option value="inactive-B"/, 'inactive overlapping geometry remained selectable for active provenance')
  assert.doesNotMatch(html, /<option value="shell"/)
}
check('provenance selectors expose only active source leaves and retain unavailable saved IDs with an actionable warning', () => {
  provenance()
  const old = { ...support, params: { selector_kind: 'provenance', selector_params: { node_id: unrelated.id } } }
  const html = render('ParamPanel', snapshot({ selectedNodeId: support.id, nodes: { ...snapshot().nodes, [support.id]: old } }))
  assert.match(html, /Unavailable source \(inactive-B\)/)
  assert.match(html, /saved selector has not been replaced/)
})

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
const doc = (revision, id, nodes, root, request_id) => ({ type: 'document', revision, revision_id: id, active_variant_id: 'main',
  variant_activation_id: 'activation-A', name: 'Shell fixture', nodes, order: nodes.map(node => node.id), root, request_id })
const mesh = (revision, id, request_id) => ({ type: 'mesh', revision, revision_id: id, request_id, vertices: [0, 0, 0], faces: [], stiffness: [] })
check('actual store uses normal add/set-param transport and reloads Shell without special schema state', () => {
  const state = () => store.useDocStore.getState()
  state().connect('shell-fixture')
  const socket = MockSocket.last
  socket.onopen()
  socket.receive(doc(0, 'original', [sphere], sphere.id))
  socket.receive(mesh(0, 'original'))
  const create = harness('ShellCreate', state())
  edit(create, '2.5')
  button(create, '+ Add centered shell').props.onClick()
  const added = socket.sent.at(-1)
  assert.equal(added.type, 'add_node')
  assert.equal(added.node_type, 'Shell')
  assert.deepEqual(added.params, { thickness: 2.5 })
  assert.deepEqual(added.input_ids, [sphere.id])
  assert.equal(added.set_root, true)
  assert.equal(added.expected_variant_activation_id, 'activation-A')
  const savedShell = { ...shell, params: { thickness: 2.5 } }
  socket.receive(doc(1, 'with-shell', [sphere, savedShell], shell.id, added.request_id))
  socket.receive(mesh(1, 'with-shell', added.request_id))
  state().selectNode(shell.id)
  const params = harness('ShellParams', state(), { node: state().nodes[shell.id], setParam: (key, value, commit) => state().setParam(shell.id, key, value, commit) })
  edit(params, '3.5'); button(params, 'Apply shell thickness').props.onClick()
  const changed = socket.sent.at(-1)
  assert.equal(changed.type, 'set_param')
  assert.equal(changed.node_id, shell.id)
  assert.equal(changed.key, 'thickness')
  assert.equal(changed.value, 3.5)
  assert.equal(changed.commit, true)
  assert.equal(changed.expected_variant_activation_id, 'activation-A')
  state().disconnect(); state().connect('shell-fixture')
  MockSocket.last.onopen()
  MockSocket.last.receive(doc(0, 'reloaded', [sphere, { ...savedShell, params: { thickness: 3.5 } }], shell.id))
  MockSocket.last.receive(mesh(0, 'reloaded'))
  assert.equal(state().nodes[shell.id].params.thickness, 3.5)
  assert.deepEqual(state().nodes[shell.id].inputs, [sphere.id])
  assert.equal(state().rootId, shell.id)
  state().disconnect()
})

function mutation(from, to) {
  assert.ok(source.includes(from), 'shell mutation anchor must exist')
  return input => input.replace(from, to)
}
check('removing finite validation admits NaN and fails the invalid-input regression', () => {
  assert.throws(() => invalidCreation(mutation('!Number.isFinite(value)', 'false')), /invalid shell thickness NaN/)
})
check('removing the float32 range guard fails the optimistic-write regression', () => {
  assert.throws(() => invalidCreation(mutation('half < 2 ** -126 || half > (2 - 2 ** -23) * 2 ** 127', 'false')), /invalid shell thickness 1e-40/)
})
check('removing the live epoch guard fails the stale creation regression', () => {
  assert.throws(() => staleCreation(mutation('latest.documentEpoch !== epoch ||', '')), /stale Shell creation/)
})
check('offering inactive provenance leaves fails the rendered selector regression', () => {
  const mutate = input => input.replace('n && reachable.has(n.id) && !bcTypes.has(n.type)', 'n && !bcTypes.has(n.type)')
  assert.throws(() => provenance(mutate), /inactive overlapping geometry/)
})

console.log(`Shell authoring: ${checks} checks passed (including four detected mutations)`)
