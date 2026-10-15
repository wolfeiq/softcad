/** Real store round trips and revision guards, without numerical work. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'
import * as tierDelta from './src/tierDelta.ts'
import { useDocStore } from './src/store.ts'

const require = createRequire(import.meta.url)
class Socket {
  static OPEN = 1
  static instances = []
  readyState = 1
  sent = []
  constructor(url) { this.url = url; Socket.instances.push(this) }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() { this.readyState = 3 }
  receive(value) { this.onmessage({ data: JSON.stringify(value) }) }
  last(type) { return this.sent.findLast(message => message.type === type) }
}
globalThis.WebSocket = Socket
globalThis.window = { location: { protocol: 'http:', host: 'fixture' } }
const brief = {
  schema_version: 1, morphology: 'swimmer', environment: 'submerged', fabrication: 'cast',
  targets: { swim_speed: { value: 12, unit: 'mm/s' } }, tether: false, tether_length_m: null,
  water: 'sea', depth_m: 4, current_m_s: [0.1, 0, 0], mission_duration_s: 600, notes: 'Test requirements',
}
const nodes = [{ id: 'body', type: 'Box', name: 'body', params: { size: [10, 5, 3] }, inputs: [] }]
const document = (id = 'revision-a', revision = 0, request_id, data = brief) => ({
  type: 'document', name: 'design', nodes, order: ['body'], root: 'body', brief: data,
  schema_version: 1, revision, revision_id: id, request_id,
})
const mesh = (id = 'revision-a', revision = 0, request_id) => ({
  type: 'mesh', vertices: [1, 2, 3], faces: [], stiffness: [], revision, revision_id: id, request_id,
})
const response = (id = 'revision-a') => new Response('fixture', { headers: {
  'X-Job-ID': 'job-a', 'X-Project-Revision': '0', ...(id ? { 'X-Design-Revision': id } : {}),
} })
function connect(store = useDocStore, id = 'revision-a') {
  store.getState().connect('project-a')
  const socket = Socket.instances.at(-1)
  socket.onopen()
  socket.receive(document(id))
  socket.receive(mesh(id))
  return socket
}
function report(socket, id) {
  socket.receive({ type: 'analysis', kind: 'waterline', revision: 0, revision_id: id,
    request_id: socket.last('run_analysis').request_id, quantities: [], notes: [] })
}
let checks = 0
function check(label, fn) { fn(); checks++; console.log('ok    ' + label) }
const state = () => useDocStore.getState()

check('document hydrates authored brief separately from unchanged geometry', () => {
  connect()
  assert.deepEqual(state().brief, brief)
  assert.deepEqual(state().nodes.body, nodes[0])
  assert.equal(state().revisionId, 'revision-a')
  assert.equal(state().analysis, null)
})

check('saving a brief is a revision-checked committed mutation with acknowledgement', () => {
  const socket = connect()
  const edited = { ...brief, depth_m: 6 }
  state().setBrief(edited)
  const command = socket.last('set_brief')
  assert.deepEqual(command.brief, edited)
  assert.equal(command.expected_revision_id, 'revision-a')
  assert.equal(state().pendingEdits, 1)
  assert.deepEqual(state().brief, brief, 'unacknowledged input is not presented as saved')
  state().runAnalysis('waterline', {})
  assert.equal(socket.last('run_analysis'), undefined, 'must not submit analysis during pending edits')
  socket.receive(document('revision-b', 1, command.request_id, edited))
  socket.receive(mesh('revision-b', 1, command.request_id))
  assert.equal(state().pendingEdits, 0)
  assert.equal(state().revisionId, 'revision-b')
  assert.deepEqual(state().brief, edited)
  assert.deepEqual(state().nodes.body, nodes[0])
  state().undo()
  const undo = socket.last('undo')
  socket.receive(document('revision-c', 2, undo.request_id))
  socket.receive(mesh('revision-c', 2, undo.request_id))
  assert.equal(state().revisionId, 'revision-c')
  assert.deepEqual(state().brief, brief)
})

function assertResultIdentity(store = useDocStore) {
  const socket = connect(store)
  store.getState().runAnalysis('waterline', {})
  assert.equal(socket.last('run_analysis').expected_revision_id, 'revision-a')
  report(socket, 'wrong-revision')
  assert.equal(store.getState().analysis, null)
  report(socket, undefined)
  assert.equal(store.getState().analysis, null, 'modern result without identity is rejected')
  report(socket, 'revision-a')
  assert.equal(store.getState().analysis.revision_id, 'revision-a')
}
check('analysis results require durable identity even when numeric revision matches', () => assertResultIdentity())

function assertHttpIdentity(store = useDocStore) {
  connect(store)
  const job = store.getState().beginHttpJob('stl')
  assert.equal(job.headers['X-Design-Revision'], 'revision-a')
  assert.throws(() => job.accept(response('wrong-revision')), /does not match/)
  assert.throws(() => job.accept(response(null)), /does not match/)
  job.accept(response())
  job.finish()
}
check('HTTP input and response preserve durable revision identity', () => assertHttpIdentity())

check('remote identity change invalidates downloads even with equal numeric revisions', () => {
  const socket = connect()
  const job = state().beginHttpJob('stl')
  const before = state().documentEpoch
  socket.receive(document('revision-b'))
  assert.ok(state().documentEpoch > before)
  assert.equal(job.isCurrent(), false)
  assert.equal(job.signal.aborted, true)
  assert.equal(state().revisionId, 'revision-b')
})

check('mesh identity prevents old geometry being paired with the saved brief', () => {
  const socket = connect()
  socket.receive({ ...mesh('wrong-revision'), vertices: [99, 99, 99] })
  assert.deepEqual([...state().mesh.vertices], [1, 2, 3])
})

check('reconnect clears old results and rejects late messages from the previous connection', () => {
  const old = connect()
  state().runAnalysis('waterline', {})
  report(old, 'revision-a')
  assert.ok(state().analysis)
  connect(useDocStore, 'revision-b')
  report(old, 'revision-a')
  assert.equal(state().analysis, null)
  assert.equal(state().revisionId, 'revision-b')
})

check('legacy documents retain geometry but never invent a saved design brief', () => {
  const socket = connect()
  state().disconnect()
  state().connect('legacy')
  const legacy = Socket.instances.at(-1)
  legacy.onopen()
  const { brief: _omitted, revision_id: _missing, ...oldDocument } = document()
  legacy.receive(oldDocument)
  assert.equal(state().brief, null)
  assert.equal(state().revisionId, null)
  assert.deepEqual(state().nodes.body, nodes[0])
  state().setBrief(brief)
  assert.equal(legacy.last('set_brief'), undefined)
  assert.equal(socket.readyState, 3)
})

const source = readFileSync(new URL('./src/store.ts', import.meta.url), 'utf8')
function mutationStore(from, to) {
  const changed = source.replace(from, to)
  assert.notEqual(changed, source, 'mutation must modify real code')
  const exports = {}
  const dependencies = name => name === './api.ts' ? { wsUrl: id => 'ws://fixture/' + id, pickFeature() {} }
    : name === './tierDelta.ts' ? tierDelta : name.startsWith('./') ? require('./src/' + name.slice(2)) : require(name)
  new Function('require', 'exports', ts.transpileModule(changed, { compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  return exports.useDocStore
}
for (const [label, from, to, verify] of [
  ['result identity guard', "        if (get().revisionId !== null && msg.revision_id !== get().revisionId) return", '', assertResultIdentity],
  ['HTTP identity guard', "|| (expectedRevisionId !== null && response.headers.get('X-Design-Revision') !== expectedRevisionId)", '', assertHttpIdentity],
]) {
  const store = mutationStore(from, to)
  assert.throws(() => verify(store), assert.AssertionError, 'must detect removing ' + label)
  store.getState().disconnect()
}
state().disconnect()
console.log(`Design brief transport: ${checks} checks passed; two identity mutations detected`)
