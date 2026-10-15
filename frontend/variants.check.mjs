/** Real store/API tests for variant transitions, activation barriers and stale work. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import * as tierDelta from './src/tierDelta.ts'
import { useDocStore } from './src/store.ts'
import { listVariants, compareVariants, variantSourceUrl } from './src/api.ts'
const require = createRequire(import.meta.url)
class Socket {
  static OPEN = 1
  static instances = []
  readyState = 1
  sent = []
  constructor() { Socket.instances.push(this) }
  send(value) { this.sent.push(JSON.parse(value)) }
  close() { this.readyState = 3 }
  receive(value) { this.onmessage({ data: JSON.stringify(value) }) }
  last(type) { return this.sent.findLast(value => value.type === type) }
}
globalThis.WebSocket = Socket
globalThis.window = { location: { protocol: 'http:', host: 'fixture' } }
const doc = (revision = 0, identity = 'input-a', variant = 'variant-a', activation = 'activation-a', request_id) => ({
  type: 'document', revision, revision_id: identity, active_variant_id: variant, variant_activation_id: activation,
  request_id, name: 'project', nodes: [{ id: 'body', name: variant, type: 'Box', params: { size: [1,2,3] }, inputs: [] }],
  order: ['body'], root: 'body',
})
const mesh = (revision = 0, identity = 'input-a', request_id) => ({ type: 'mesh', revision, revision_id: identity,
  request_id, vertices: [], faces: [], stiffness: [] })
function connect(store = useDocStore) {
  store.getState().connect('project-a')
  const socket = Socket.instances.at(-1)
  socket.onopen(); socket.receive(doc()); socket.receive(mesh())
  return socket
}
let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }
function activationTags(store = useDocStore) {
  const socket = connect(store)
  store.getState().setParam('body', 'size', [2,3,4], false)
  store.getState().setParam('body', 'size', [3,4,5], true)
  assert.equal(socket.sent.length, 2, 'same-variant slider edits stay pipelined')
  for (const message of socket.sent) assert.equal(message.expected_variant_activation_id, 'activation-a', 'every queued edit identifies its activation')
  socket.receive(doc(1, 'input-preview', 'variant-a', 'activation-a', socket.sent[0].request_id))
  socket.receive(mesh(1, 'input-preview', socket.sent[0].request_id))
  socket.receive(doc(2, 'input-commit', 'variant-a', 'activation-a', socket.sent[1].request_id))
  socket.receive(mesh(2, 'input-commit', socket.sent[1].request_id))
  socket.receive(doc(3, 'input-b', 'variant-b', 'activation-b'))
  store.getState().undo()
  assert.equal(socket.last('undo').expected_variant_activation_id, 'activation-b')
  socket.receive(doc(4, 'input-return', 'variant-a', 'activation-return'))
  store.getState().redo()
  assert.equal(socket.last('redo').expected_variant_activation_id, 'activation-return', 'returning to A must use its new activation')
}
await check('queued edits carry activation identity and returning to a variant does not revive the old token', () => activationTags())
function staleGuard(store = useDocStore) {
  const socket = connect(store)
  assert.equal(store.getState().createVariant('New', 'current', 'stale'), false)
  assert.equal(store.getState().switchVariant('variant-b', 'stale', 'head-b'), false)
  assert.equal(socket.sent.length, 0, 'stale current inputs must not submit variant transitions')
}
await check('create and switch reject stale current inputs before sending', () => staleGuard())
function transition(kind, store = useDocStore) {
  const socket = connect(store)
  store.getState().runAnalysis('waterline', {})
  const calculation = socket.last('run_analysis')
  socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [], revision: 0, revision_id: 'input-a', request_id: calculation.request_id })
  const prior = store.getState().analysis
  assert.ok(prior)
  const accepted = kind === 'create_variant' ? store.getState().createVariant('New branch', 'checkpoint-one', 'input-a')
    : store.getState().switchVariant('variant-b', 'input-a', 'head-b')
  assert.equal(accepted, true)
  const message = socket.last(kind)
  assert.equal(message.expected_variant_activation_id, 'activation-a')
  assert.equal(message.expected_revision_id, 'input-a')
  if (kind === 'create_variant') { assert.equal(message.name, 'New branch'); assert.equal(message.source, 'checkpoint-one') }
  else { assert.equal(message.variant_id, 'variant-b'); assert.equal(message.expected_target_revision_id, 'head-b') }
  assert.equal(store.getState().analysis, prior, 'results survive until transition is accepted')
  const count = socket.sent.length
  store.getState().setParam('body', 'size', [9,9,9])
  store.getState().undo(); store.getState().redo(); store.getState().setRootNode('body')
  store.getState().addNode('Box', {}, [], 'Late')
  assert.equal(socket.sent.length, count, 'edits cannot overtake a pending variant replacement')
  assert.equal(store.getState().activeVariantId, 'variant-a')
  socket.receive(doc(1, 'input-b', 'variant-b', 'activation-b', message.request_id))
  assert.equal(store.getState().analysis, null, 'accepted replacement invalidates prior results')
  assert.equal(store.getState().activeVariantId, 'variant-b')
  assert.equal(store.getState().pendingEdits, 1)
  socket.receive(mesh(1, 'input-b', message.request_id))
  assert.equal(store.getState().pendingEdits, 0)
  assert.equal(store.getState().errorMessage, null)
  socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [], revision: 0, revision_id: 'input-a', request_id: calculation.request_id })
  assert.equal(store.getState().analysis, null)
  store.getState().setParam('body', 'size', [4,4,4])
  assert.equal(socket.last('set_param').expected_variant_activation_id, 'activation-b')
}
await check('create from checkpoint retains old results until ACK, then applies new variant and releases editing', () => transition('create_variant'))
await check('switch carries reviewed target head and prevents edits overtaking its ACK', () => transition('switch_variant'))
await check('refused create/switch preserve the current variant, inputs and calculation', () => {
  for (const kind of ['create_variant', 'switch_variant']) {
    const socket = connect()
    useDocStore.getState().runAnalysis('waterline', {})
    socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [], revision: 0, revision_id: 'input-a', request_id: socket.last('run_analysis').request_id })
    const prior = useDocStore.getState()
    if (kind === 'create_variant') prior.createVariant('New', 'current', 'input-a')
    else prior.switchVariant('variant-b', 'input-a', 'head-b')
    socket.receive({ type: 'error', request_id: socket.last(kind).request_id, message: 'Disk write refused' })
    assert.equal(useDocStore.getState().analysis, prior.analysis)
    assert.equal(useDocStore.getState().nodes, prior.nodes)
    assert.equal(useDocStore.getState().revisionId, 'input-a')
    assert.equal(useDocStore.getState().activeVariantId, 'variant-a')
    assert.equal(useDocStore.getState().pendingEdits, 0)
    assert.match(useDocStore.getState().errorMessage, /Disk write refused/)
  }
})
await check('pending, busy, disconnected and same-target transitions are refused; reconnect resets variant metadata', () => {
  connect()
  useDocStore.getState().setParam('body', 'size', [1,1,1])
  assert.equal(useDocStore.getState().createVariant('New', 'current', 'input-a'), false)
  connect()
  useDocStore.getState().runAnalysis('waterline', {})
  assert.equal(useDocStore.getState().switchVariant('variant-b', 'input-a', 'head-b'), false)
  connect()
  assert.equal(useDocStore.getState().switchVariant('variant-a', 'input-a', 'input-a'), false)
  useDocStore.getState().disconnect()
  assert.equal(useDocStore.getState().createVariant('New', 'current', 'input-a'), false)
  assert.equal(useDocStore.getState().activeVariantId, null)
  assert.equal(useDocStore.getState().variantActivationId, null)
})
await check('variant reads encode identifiers and source download pins the reviewed head', async () => {
  const requests = []
  globalThis.fetch = async url => { requests.push(url); return new Response(JSON.stringify({ variants: [] })) }
  await listVariants('p/a')
  await compareVariants('p/a', 'v&1', 'current')
  assert.equal(requests[0], '/projects/p%2Fa/variants')
  assert.equal(requests[1], '/projects/p%2Fa/variants/compare?base=v%261&target=current')
  assert.equal(variantSourceUrl('p/a', 'v/1', 'head&1'), '/projects/p%2Fa/variants/v%2F1/source?expected_target_revision_id=head%261')
  globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Stale variant head' }), { status: 409 })
  await assert.rejects(listVariants('p'), /Stale variant head/)
})
const source = readFileSync(new URL('./src/store.ts', import.meta.url), 'utf8')
function mutated(from, to) {
  assert.ok(source.includes(from), 'mutation anchor must exist')
  const exports = {}
  new Function('require','exports',ts.transpileModule(source.replaceAll(from,to), { compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(name => name === './api.ts' ? { wsUrl: () => 'ws://fixture', pickFeature() {} }
    : name === './tierDelta.ts' ? tierDelta : name.startsWith('./') ? require('./src/' + name.slice(2)) : require(name), exports)
  return exports.useDocStore
}
for (const [from, to, regression] of [
  ["{ expected_variant_activation_id: get().variantActivationId }", '{}', activationTags],
  [' || state.revisionId !== expectedRevisionId', '', staleGuard],
  ['if (replacementBlocksEdit()) return', '', store => transition('switch_variant', store)],
]) {
  const store = mutated(from, to)
  assert.throws(() => regression(store), assert.AssertionError)
  store.getState().disconnect()
}
useDocStore.getState().disconnect()
console.log(`Variant transport: ${checks} checks passed; three mutations detected`)
