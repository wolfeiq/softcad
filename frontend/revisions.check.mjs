/** Actual store and API boundaries for named document revisions. No solves. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import * as tierDelta from './src/tierDelta.ts'
import { useDocStore } from './src/store.ts'
import { compareRevisions, listRevisions, revisionSourceUrl, saveRevision } from './src/api.ts'

const require = createRequire(import.meta.url)
class Socket {
  static OPEN = 1
  static instances = []
  readyState = 1
  sent = []
  constructor() { Socket.instances.push(this) }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() { this.readyState = 3 }
  receive(value) { this.onmessage({ data: JSON.stringify(value) }) }
  last(type) { return this.sent.findLast(message => message.type === type) }
}
globalThis.WebSocket = Socket
globalThis.window = { location: { protocol: 'http:', host: 'fixture' } }
const doc = (identity = 'input-a', revision = 0, request_id, name = 'Original body') => ({
  type: 'document', name: 'project', root: 'body', order: ['body'],
  nodes: [{ id: 'body', type: 'Box', name, inputs: [], params: { size: [10, 5, 3] } }],
  revision, revision_id: identity, request_id,
})
const mesh = (identity = 'input-a', revision = 0, request_id) => ({
  type: 'mesh', vertices: [], faces: [], stiffness: [], revision, revision_id: identity, request_id,
})
function connect(store = useDocStore) {
  store.getState().connect('project-a')
  const socket = Socket.instances.at(-1)
  socket.onopen()
  socket.receive(doc())
  socket.receive(mesh())
  return socket
}
let checks = 0
async function check(name, fn) { await fn(); checks++; console.log('ok    ' + name) }

function staleGuard(store = useDocStore) {
  const socket = connect(store)
  assert.equal(store.getState().restoreRevision('snapshot-1', 'old-input'), false)
  assert.equal(socket.last('restore_revision'), undefined)
  assert.equal(store.getState().pendingEdits, 0)
}
await check('stale restore cannot submit against another current input', () => staleGuard())

function restoresAndInvalidates(store = useDocStore) {
  const socket = connect(store)
  store.getState().runAnalysis('waterline', {})
  const request = socket.last('run_analysis')
  socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [],
    revision: 0, revision_id: 'input-a', request_id: request.request_id })
  assert.ok(store.getState().analysis)
  assert.equal(store.getState().restoreRevision('snapshot-1', 'input-a'), true)
  assert.ok(store.getState().analysis, 'retain current results until the server accepts restore')
  const restore = socket.last('restore_revision')
  assert.equal(restore.revision_id, 'snapshot-1')
  assert.equal(restore.expected_revision_id, 'input-a')
  assert.equal(store.getState().pendingEdits, 1)
  assert.equal(store.getState().nodes.body.name, 'Original body', 'do not invent restored state before ACK')
  socket.receive(doc('input-b', 1, restore.request_id, 'Restored body'))
  assert.equal(store.getState().analysis, null)
  assert.equal(store.getState().pendingEdits, 1, 'wait for complete geometry acknowledgement')
  socket.receive(mesh('input-b', 1, restore.request_id))
  assert.equal(store.getState().pendingEdits, 0)
  assert.equal(store.getState().revisionId, 'input-b')
  assert.equal(store.getState().nodes.body.name, 'Restored body')
  socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [],
    revision: 0, revision_id: 'input-a', request_id: request.request_id })
  assert.equal(store.getState().analysis, null, 'old results cannot reappear after restore')
}
await check('restore sends snapshot and expected input IDs, clears results, and awaits document/mesh', () => restoresAndInvalidates())

await check('pending edits, running work and disconnect each prevent restoring', () => {
  let socket = connect()
  useDocStore.getState().setParam('body', 'size', [20, 5, 3])
  assert.equal(useDocStore.getState().restoreRevision('snapshot-1', 'input-a'), false)
  assert.equal(socket.last('restore_revision'), undefined)
  socket = connect()
  useDocStore.getState().runAnalysis('waterline', {})
  assert.equal(useDocStore.getState().restoreRevision('snapshot-1', 'input-a'), false)
  assert.equal(socket.last('restore_revision'), undefined)
  useDocStore.getState().disconnect()
  assert.equal(useDocStore.getState().restoreRevision('snapshot-1', 'input-a'), false)
})

await check('server restore failure releases pending edits and keeps current document', () => {
  const socket = connect()
  useDocStore.getState().runAnalysis('waterline', {})
  socket.receive({ type: 'analysis', kind: 'waterline', quantities: [], notes: [],
    revision: 0, revision_id: 'input-a', request_id: socket.last('run_analysis').request_id })
  const analysis = useDocStore.getState().analysis
  useDocStore.getState().restoreRevision('snapshot-1', 'input-a')
  const request = socket.last('restore_revision')
  socket.receive({ type: 'error', request_id: request.request_id, message: 'Could not save the restore' })
  assert.equal(useDocStore.getState().pendingEdits, 0)
  assert.equal(useDocStore.getState().revisionId, 'input-a')
  assert.equal(useDocStore.getState().nodes.body.name, 'Original body')
  assert.equal(useDocStore.getState().analysis, analysis, 'failed persistence must retain current results')
  assert.match(useDocStore.getState().errorMessage, /Could not save/)
})

function editingBarrier(store = useDocStore) {
  const socket = connect(store)
  store.getState().restoreRevision('snapshot-1', 'input-a')
  const restore = socket.last('restore_revision')
  const before = store.getState().nodes
  store.getState().setParam('body', 'size', [999, 5, 3], true)
  store.getState().setRootNode('body')
  store.getState().addNode('Box', {}, [], 'Late body')
  store.getState().undo()
  store.getState().redo()
  assert.equal(store.getState().nodes, before)
  assert.deepEqual(socket.sent.map(item => item.type), ['restore_revision'])
  const restored = doc('input-b', 1, restore.request_id)
  restored.nodes = [{ id: 'replacement', type: 'Box', name: 'Replacement', inputs: [], params: {} }]
  restored.order = ['replacement']; restored.root = 'replacement'
  socket.receive(restored)
  socket.receive(mesh('input-b', 1, restore.request_id))
  assert.deepEqual(Object.keys(store.getState().nodes), ['replacement'])
  assert.equal(store.getState().errorMessage, null, 'blocked edit warning must not misreport successful restore as a failure')
  store.getState().setParam('replacement', 'size', [2, 2, 2], true)
  assert.equal(socket.last('set_param').node_id, 'replacement', 'editing resumes after restore settles')
}
await check('edits cannot overtake restoration and suppress its document acknowledgement', () => editingBarrier())

await check('checkpoint API preserves current identity/results and sends explicit identity', async () => {
  connect()
  const requests = []
  globalThis.fetch = async (url, init) => {
    requests.push([url, init])
    return new Response(JSON.stringify({ id: 'checkpoint-1', name: 'Before shaping', source_revision_id: 'input-a' }))
  }
  const before = useDocStore.getState()
  const saved = await saveRevision('project-a', 'Before shaping', 'input-a')
  assert.equal(saved.id, 'checkpoint-1')
  assert.deepEqual(JSON.parse(requests[0][1].body), { name: 'Before shaping', expected_revision_id: 'input-a' })
  assert.equal(useDocStore.getState(), before, 'saving checkpoint does not mutate editor state')
  await listRevisions('project-a')
  await compareRevisions('project-a', 'checkpoint-1', 'current')
  assert.equal(requests[1][0], '/projects/project-a/revisions')
  assert.equal(requests[2][0], '/projects/project-a/revisions/compare?base=checkpoint-1&target=current')
  assert.equal(revisionSourceUrl('project-a', 'checkpoint-1'), '/projects/project-a/revisions/checkpoint-1/source')
})

await check('API surfaces server refusal rather than claiming successful save', async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'Design changed; refresh.' }), { status: 409 })
  await assert.rejects(saveRevision('project-a', 'Snapshot', 'input-a'), /Design changed; refresh/)
})

const source = readFileSync(new URL('./src/store.ts', import.meta.url), 'utf8')
const changed = source.replaceAll(' || state.revisionId !== expectedRevisionId', '')
assert.notEqual(changed, source)
const exports = {}
new Function('require', 'exports', ts.transpileModule(changed, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
} }).outputText)(name => name === './api.ts' ? { wsUrl: () => 'ws://fixture', pickFeature() {} }
  : name === './tierDelta.ts' ? tierDelta : name.startsWith('./') ? require('./src/' + name.slice(2)) : require(name), exports)
assert.throws(() => staleGuard(exports.useDocStore), assert.AssertionError)
exports.useDocStore.getState().disconnect()
const barrierMutation = source.replaceAll('if (replacementBlocksEdit()) return', '')
assert.notEqual(barrierMutation, source)
const barrierExports = {}
new Function('require', 'exports', ts.transpileModule(barrierMutation, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
} }).outputText)(name => name === './api.ts' ? { wsUrl: () => 'ws://fixture', pickFeature() {} }
  : name === './tierDelta.ts' ? tierDelta : name.startsWith('./') ? require('./src/' + name.slice(2)) : require(name), barrierExports)
assert.throws(() => editingBarrier(barrierExports.useDocStore), assert.AssertionError)
barrierExports.useDocStore.getState().disconnect()
const earlyInvalidation = source.replace('      // Keep valid current results', '      invalidate()\n      // Keep valid current results')
assert.notEqual(earlyInvalidation, source)
const earlyExports = {}
new Function('require', 'exports', ts.transpileModule(earlyInvalidation, { compilerOptions: {
  module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
} }).outputText)(name => name === './api.ts' ? { wsUrl: () => 'ws://fixture', pickFeature() {} }
  : name === './tierDelta.ts' ? tierDelta : name.startsWith('./') ? require('./src/' + name.slice(2)) : require(name), earlyExports)
assert.throws(() => restoresAndInvalidates(earlyExports.useDocStore), assert.AssertionError)
earlyExports.useDocStore.getState().disconnect()
useDocStore.getState().disconnect()
console.log(`Named revision transport: ${checks} checks passed; three mutations detected`)
