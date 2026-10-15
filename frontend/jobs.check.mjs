/** Real store, HTTP helpers and rendered controls; no numerical workers. */
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setImmediate as nextTick } from 'node:timers/promises'
import ts from 'typescript'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import * as store from './src/store.ts'
import * as requests from './src/projectRequests.ts'
import * as fabricationInputs from './src/fabricationInputs.ts'
import * as moldRecipe from './src/moldRecipe.ts'
import * as fabricationSettings from './src/fabricationSettings.ts'

const { projectResponse, downloadProjectBlob } = requests
const require = createRequire(import.meta.url)

const { useDocStore, projectBusy } = store
const state = () => useDocStore.getState()
class MockSocket {
  static OPEN = 1
  static instances = []
  readyState = 1
  sent = []
  constructor(url) { this.url = url; MockSocket.instances.push(this) }
  send(raw) { this.sent.push(JSON.parse(raw)) }
  close() { this.readyState = 3 }
  receive(message) { this.onmessage?.({ data: JSON.stringify(message) }) }
  last(type) { return this.sent.findLast(message => message.type === type) }
}
globalThis.WebSocket = MockSocket
globalThis.window = { location: { protocol: 'http:', host: 'localhost:5173' } }
const documentMessage = (revision = 0, extra = {}) => ({ type: 'document', name: 'Jobs fixture',
  revision, root: 'body', order: ['body'], nodes: [{ id: 'body', type: 'Box', name: 'Body',
    params: { size: [10, 10, 10] }, inputs: [] }], ...extra })
const meshMessage = (revision = 0, request_id) => ({ type: 'mesh', revision, request_id,
  vertices: [0, 0, 0], faces: [], stiffness: [1] })
const serverJob = (request_id = 'other-client', state = 'running', id = 'server-job') =>
  ({ id, request_id, kind: 'minimum_wall', state, revision: 0 })
function connect(job = null, generation = 0) {
  state().connect('fixture')
  const ws = MockSocket.instances.at(-1)
  assert.match(ws.url, /\/ws\/fixture\?jobs=1$/)
  ws.onopen()
  ws.receive(documentMessage(0, { job, generation }))
  ws.receive(meshMessage())
  return ws
}
function jobState(ws, job, generation) { ws.receive({ type: 'job_state', job, generation, revision: 0 }) }
function response(revision = 0, id = 'server-job') {
  return new Response('fixture', { headers: { 'X-Project-Revision': String(revision), 'X-Job-ID': id } })
}
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done }); return { promise, resolve } }

let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('initial and foreign jobs lock both transports; cancellation remains busy until drain', () => {
  const ws = connect(serverJob(), 1)
  assert.equal(projectBusy(state()), true)
  assert.throws(() => state().beginHttpJob('stl'), /already running/)
  for (const start of [() => state().requestSolve('accurate'), () => state().requestAnimation('ramp', 2),
    () => state().requestComparison(), () => state().runBuoyancy()]) start()
  assert.equal(ws.sent.length, 0)
  state().cancelProjectJob()
  assert.equal(ws.last('cancel').job_id, 'server-job')
  assert.equal(state().projectJob.state, 'cancelling')
  jobState(ws, serverJob(), 1)
  assert.equal(state().projectJob.state, 'cancelling', 'same-generation running message cannot undo local cancellation')
  jobState(ws, serverJob('other-client', 'cancelling'), 2)
  assert.equal(projectBusy(state()), true)
  jobState(ws, null, 3)
  assert.equal(projectBusy(state()), false)
  jobState(ws, serverJob(), 1)
  assert.equal(projectBusy(state()), false, 'stale busy broadcast cannot revive an old job')
})

await check('HTTP admission is immediate, response identity is checked, and idle before headers keeps the download token', () => {
  const ws = connect()
  const job = state().beginHttpJob('stl')
  assert.equal(projectBusy(state()), true)
  assert.throws(() => state().beginHttpJob('wall'), /already running/)
  state().requestSolve('accurate')
  assert.equal(ws.last('solve'), undefined)
  jobState(ws, serverJob(job.requestId), 1)
  assert.throws(() => job.accept(response(1)), /does not match/)
  assert.throws(() => job.accept(response(0, 'wrong-job')), /does not match/)
  assert.throws(() => job.accept(new Response('untagged')), /does not match/)
  jobState(ws, null, 2)
  assert.equal(job.isCurrent(), true)
  job.accept(response())
  job.finish()
  assert.equal(projectBusy(state()), false)
})

await check('cancel before HTTP admission uses request ID, aborts promptly, and stale finally cannot release a newer job', () => {
  const ws = connect()
  const old = state().beginHttpJob('wall')
  old.cancel()
  assert.equal(ws.last('cancel').request_id, old.requestId)
  assert.equal(old.signal.aborted, true)
  old.finish()
  assert.equal(projectBusy(state()), true)
  ws.receive({ type: 'cancelled', request_id: old.requestId, kind: null, was_running: false })
  assert.equal(projectBusy(state()), false)
  const next = state().beginHttpJob('stl')
  old.finish()
  assert.equal(state().pendingJob.requestId, next.requestId)
  next.finish()
})

for (const transport of ['http', 'ws']) await check(`foreign cancellation drains our ${transport} job; late ack cannot revive it`, () => {
  const ws = connect()
  const http = transport === 'http' ? state().beginHttpJob('wall') : null
  if (!http) state().runBuoyancy()
  const id = http?.requestId ?? ws.last('run_analysis').request_id
  jobState(ws, serverJob(id), 1)
  jobState(ws, serverJob(id, 'cancelling'), 2)
  if (http) assert.equal(http.signal.aborted, true)
  assert.equal(projectBusy(state()), true)
  jobState(ws, null, 3)
  ws.receive({ type: 'cancelled', request_id: id, job_id: 'server-job', kind: 'wall', was_running: true })
  assert.equal(projectBusy(state()), false)
  assert.equal(state().analysisRunning, false)
  http?.finish()
})

for (const transport of ['http', 'ws']) await check(`idle overtaking cancellation cannot strand our ${transport} reservation`, () => {
  const ws = connect()
  const http = transport === 'http' ? state().beginHttpJob('wall') : null
  if (!http) state().runBuoyancy()
  const id = http?.requestId ?? ws.last('run_analysis').request_id
  jobState(ws, serverJob(id), 1)
  jobState(ws, null, 3)
  jobState(ws, serverJob(id, 'cancelling'), 2)
  ws.receive({ type: 'cancelled', request_id: id, job_id: 'server-job', kind: 'wall', was_running: true,
    job: null, generation: 3, revision: 0 })
  assert.equal(projectBusy(state()), false)
  assert.equal(state().analysisRunning, false)
  if (http) { assert.equal(http.signal.aborted, true); http.finish() }
  const next = state().beginHttpJob('stl')
  ws.receive({ type: 'cancelled', request_id: id, job_id: 'server-job', kind: 'wall', was_running: true,
    job: serverJob(id, 'cancelling'), generation: 2, revision: 0 })
  assert.equal(state().pendingJob.requestId, next.requestId)
  next.finish()
})

await check('optimistic edits block HTTP until their mesh acknowledgement; undo invalidates before new nodes arrive', () => {
  const ws = connect()
  state().setParam('body', 'size', [20, 10, 10], true)
  const edit = ws.last('set_param')
  assert.throws(() => state().beginHttpJob('wall'), /model update/)
  ws.receive(documentMessage(1, { request_id: edit.request_id }))
  assert.throws(() => state().beginHttpJob('wall'), /model update/)
  ws.receive(meshMessage(1, edit.request_id))
  const job = state().beginHttpJob('wall')
  const nodes = state().nodes
  state().undo()
  assert.equal(state().nodes, nodes, 'undo has not received replacement nodes yet')
  assert.equal(job.isCurrent(), false)
  assert.equal(job.signal.aborted, true)
  job.finish()
})

await check('a delayed document preserves a foreign job already admitted for that revision; explicit global cancel still works', () => {
  const ws = connect()
  const currentJob = { ...serverJob('another-viewer', 'running', 'new-job'), revision: 1 }
  jobState(ws, currentJob, 1)
  ws.receive(documentMessage(1, { job: currentJob, generation: 1 }))
  assert.equal(ws.last('cancel'), undefined, 'receiving the newer document is not a request to cancel its job')
  assert.equal(state().projectJob.id, 'new-job')
  assert.equal(state().projectJob.state, 'running')
  assert.equal(projectBusy(state()), true)
  state().cancelProjectJob()
  assert.equal(ws.last('cancel').job_id, 'new-job')
  assert.equal(state().projectJob.state, 'cancelling')
})

for (const cleanup of ['component cleanup', 'remote edit']) await check(`${cleanup} cancels only the old HTTP request, preserving a newer foreign job`, () => {
  const ws = connect()
  const old = state().beginHttpJob('stl')
  jobState(ws, serverJob(old.requestId), 1)
  jobState(ws, null, 2)
  const newer = { ...serverJob('another-viewer', 'running', 'new-job'), revision: cleanup === 'remote edit' ? 1 : 0 }
  jobState(ws, newer, 3)
  if (cleanup === 'component cleanup') old.cancel()
  else ws.receive(documentMessage(1, { job: newer, generation: 3 }))
  assert.equal(ws.last('cancel').request_id, old.requestId)
  assert.equal(ws.sent.some(message => message.type === 'cancel' && message.job_id === 'new-job'), false)
  assert.equal(old.signal.aborted, true)
  assert.equal(state().projectJob.id, 'new-job')
  assert.equal(state().projectJob.state, 'running')
  ws.receive({ type: 'cancelled', request_id: old.requestId, job_id: null, kind: null, was_running: false,
    job: newer, generation: 3, revision: newer.revision })
  old.finish()
  assert.equal(state().pendingJob, null)
  assert.equal(projectBusy(state()), true, 'foreign job remains visible and blocks new admission')
})

await check('both cancellation-ownership regressions fail when global cleanup is restored in memory', () => {
  const source = readFileSync(new URL('./src/store.ts', import.meta.url), 'utf8')
  const storeRequire = createRequire(new URL('./src/store.ts', import.meta.url))
  for (const [from, to, probe] of [
    ['for (const id of ownIds) if (id) cancelOwnRequest(id)', 'if (get().projectJob) cancelProjectJob()', (mutant, ws) => {
      const newer = { ...serverJob('another-viewer', 'running', 'new-job'), revision: 1 }
      jobState(ws, newer, 1)
      ws.receive(documentMessage(1, { job: newer, generation: 1 }))
      assert.equal(ws.last('cancel'), undefined, 'delayed document must preserve the valid new job')
    }],
    ['cancel: () => { if (activeHttp?.context === context) cancelOwnRequest(id) }',
      'cancel: () => { if (activeHttp?.context === context) cancelProjectJob() }', (mutant, ws) => {
        const old = mutant.beginHttpJob('stl')
        jobState(ws, serverJob(old.requestId), 1)
        jobState(ws, null, 2)
        jobState(ws, serverJob('another-viewer', 'running', 'new-job'), 3)
        old.cancel()
        assert.equal(ws.sent.some(message => message.job_id === 'new-job'), false, 'old export cleanup must target only its own request')
      }],
  ]) {
    const mutated = source.replace(from, to)
    assert.notEqual(mutated, source)
    const exports = {}
    new Function('require', 'exports', ts.transpileModule(mutated, { compilerOptions: {
      module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
    } }).outputText)(storeRequire, exports)
    const mutant = exports.useDocStore.getState()
    mutant.connect('fixture')
    const ws = MockSocket.instances.at(-1)
    ws.onopen()
    ws.receive(documentMessage(0, { job: null, generation: 0 }))
    ws.receive(meshMessage())
    try { assert.throws(() => probe(exports.useDocStore.getState(), ws), assert.AssertionError) }
    finally { exports.useDocStore.getState().disconnect() }
  }
})

const originalFetch = globalThis.fetch
const originalDocument = globalThis.document
const originalCreate = URL.createObjectURL
const originalRevoke = URL.revokeObjectURL
const originalTimeout = globalThis.setTimeout
let clicks = []
globalThis.document = { createElement: () => { const link = { click() { clicks.push(this.download) } }; return link } }
URL.createObjectURL = () => 'blob:fixture'
URL.revokeObjectURL = () => {}
globalThis.setTimeout = callback => { callback(); return 0 }
try {
  await check('eight export operations send identity headers and preserve GET/POST and downloads', async () => {
    for (const operation of ['stl', 'obj', 'usd', 'undercuts', 'mold', 'volume', 'wall', 'shrinkage']) {
      const ws = connect()
      const job = state().beginHttpJob(operation)
      const body = ['stl', 'obj', 'usd'].includes(operation) ? undefined : { resolution: 8 }
      globalThis.fetch = async (path, options) => {
        assert.equal(path, `/export/fixture/${operation}`)
        assert.equal(options.method, body ? 'POST' : 'GET')
        assert.equal(options.headers['X-Request-ID'], job.requestId)
        assert.equal(options.headers['X-Project-Revision'], '0')
        assert.equal(options.signal, job.signal)
        jobState(ws, serverJob(job.requestId), 1)
        jobState(ws, null, 2)
        return response()
      }
      const result = await projectResponse(job, operation, body)
      await downloadProjectBlob(job, result, operation + '.fixture')
      assert.equal(clicks.at(-1), operation + '.fixture')
      job.finish()
    }
  })

  await check('actual export button/form handlers dispatch every preserved operation through shared admission', async () => {
    function handlerTree(component, inputOverrides = {}) {
      const source = readFileSync(new URL(`./src/components/${component}.tsx`, import.meta.url), 'utf8')
      const exports = {}
      let index = 0
      const fakeReact = { useEffect() {}, useRef: initial => ({ current: initial }),
        useState: initial => { const slot = index++; return [slot in inputOverrides ? inputOverrides[slot] : initial, () => {}] } }
      const dependencies = id => id === 'react' ? fakeReact
        : id === '../store' ? { ...store, useDocStore: Object.assign(selector => selector(state()), { getState: state }) }
          : id === '../projectRequests' ? requests : id === '../fabricationInputs' ? fabricationInputs
            : id === '../moldRecipe' ? moldRecipe : id === '../fabricationSettings' ? fabricationSettings
              : ['./FabricationChecks', './MoldDraftCheck', './MoldRecipeEditor', './NominalObjExport', './DlpCalibrationEditor'].includes(id) ? { default: () => null } : id.endsWith('.css') ? {} : require(id)
      new Function('require', 'exports', ts.transpileModule(source, { compilerOptions: {
        jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
      } }).outputText)(dependencies, exports)
      return exports.default({})
    }
    const text = tree => typeof tree === 'string' ? tree : Array.isArray(tree) ? tree.map(text).join('')
      : tree?.props ? text(tree.props.children) : ''
    function find(tree, type, label) {
      if (tree?.type === type && text(tree).includes(label)) return tree
      const children = Array.isArray(tree) ? tree : tree?.props?.children
      if (children) for (const child of Array.isArray(children) ? children : [children]) {
        const found = find(child, type, label)
        if (found) return found
      }
      return null
    }
    for (const [operation, component, element, label] of [
      ['stl', 'ExportPanel', 'button', 'Download part STL'],
      ['obj', 'NominalObjExport', 'button', 'Download nominal OBJ'],
      ['usd', 'ExportPanel', 'button', 'Download USD'],
      ['undercuts', 'MoldRecipeEditor', 'button', 'Check undercuts'],
      ['mold-recipe', 'MoldRecipeEditor', 'button', 'Download mold halves'],
      ['volume', 'ExportPanel', 'button', 'Multi-material slices'],
      ['wall', 'FabricationChecks', 'form', 'Check wall thickness'],
      ['shrinkage', 'FabricationChecks', 'form', 'Download shrinkage-compensated part STL'],
    ]) {
      const ws = connect()
      if (component === 'MoldRecipeEditor') {
        ws.receive(documentMessage(0, { revision_id: 'mold-input', fabrication_settings:
          fabricationSettings.withMoldRecipe(null, moldRecipe.buildMoldRecipe(moldRecipe.moldFields())) }))
        ws.receive(meshMessage())
      }
      const calls = []
      globalThis.fetch = async (path, options) => {
        calls.push(path)
        assert.equal(projectBusy(state()), true, 'the handler reserves before fetch')
        assert.equal(options.headers['X-Request-ID'], state().pendingJob.requestId)
        assert.equal(options.headers['X-Project-Revision'], '0')
        const headers = { 'X-Project-Revision': '0', 'X-Job-ID': 'server-job',
          ...(state().revisionId ? { 'X-Design-Revision': state().revisionId } : {}),
          'X-Scale-Factor': '1.020408', 'X-Linear-Shrinkage': '0.02', 'X-Shrinkage-Kind': 'linear' }
        const payload = operation === 'wall' ? { minWall: 3, spacing: 0.5, resolvableBelow: 1,
          measurable: true, ridgeSamples: 15, resolution: 64, location: [0, 1, 2], caveat: 'Fixture only.' }
          : { fraction: 0, worstDepth: 0, isMoldable: true, summary: 'Fixture only.', pointCount: 1 }
        return new Response(JSON.stringify(payload), { headers })
      }
      const handler = find(handlerTree(component, component === 'FabricationChecks' ? { 2: '2', 3: 'linear' } : {}), element, label)
      assert.ok(handler, `${component}: ${label}`)
      const before = clicks.length
      if (element === 'form') handler.props.onSubmit({ preventDefault() {} })
      else await handler.props.onClick()
      await nextTick()
      assert.deepEqual(calls, [`/export/fixture/${operation}`])
      assert.equal(projectBusy(state()), false)
      assert.equal(clicks.length, before + (['wall', 'undercuts'].includes(operation) ? 0 : 1))
    }
  })

  async function staleBlob(download = downloadProjectBlob, transition = 'undo') {
    const ws = connect()
    const job = state().beginHttpJob('stl')
    jobState(ws, serverJob(job.requestId), 1)
    jobState(ws, null, 2)
    const body = deferred()
    const before = clicks.length
    const pending = download(job, { blob: () => body.promise }, 'stale.stl')
    if (transition === 'undo') { state().undo(); state().redo() }
    else if (transition === 'foreign edit') ws.receive(documentMessage(1))
    else state().connect('other-project')
    body.resolve(new Blob(['stale']))
    await assert.rejects(pending, error => error.name === 'AbortError')
    assert.equal(clicks.length, before)
    job.finish()
  }
  for (const transition of ['undo', 'foreign edit', 'project switch']) {
    await check('late blob is discarded after ' + transition, () => staleBlob(downloadProjectBlob, transition))
  }
  await check('an HTTP refusal releases only its own reservation', async () => {
    connect()
    const job = state().beginHttpJob('mold')
    globalThis.fetch = async () => new Response(JSON.stringify({ detail: 'busy in another viewer' }), { status: 409 })
    await assert.rejects(projectResponse(job, 'mold', {}), /busy in another viewer/)
    job.finish()
    assert.equal(projectBusy(state()), false)
  })

  const source = readFileSync(new URL('./src/projectRequests.ts', import.meta.url), 'utf8')
  const mutated = source.replace('  requireCurrentJob(job)\n', '  // mutation: accept stale blobs\n')
  assert.notEqual(mutated, source)
  const exports = {}
  new Function('exports', ts.transpileModule(mutated, { compilerOptions: { module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2022 } }).outputText)(exports)
  await assert.rejects(staleBlob(exports.downloadProjectBlob), assert.AssertionError,
    'removing final identity check must break stale-download regression')
  checks++
  console.log('ok    stale-download mutation is detected')
} finally {
  globalThis.fetch = originalFetch
  globalThis.document = originalDocument
  URL.createObjectURL = originalCreate
  URL.revokeObjectURL = originalRevoke
  globalThis.setTimeout = originalTimeout
}

const src = fileURLToPath(new URL('./src/', import.meta.url))
function render(component, snapshot, props = {}, mutation) {
  const cache = new Map()
  function load(path) {
    if (path.endsWith('.css')) return {}
    if (path.endsWith('/store.ts') || path.endsWith('\\store.ts')) return {
      ...store, useDocStore: Object.assign(selector => selector(snapshot), { getState: () => snapshot }),
    }
    if (cache.has(path)) return cache.get(path)
    let source = readFileSync(path, 'utf8')
    if (mutation && path.endsWith(component + '.tsx')) source = mutation(source)
    const exports = {}
    cache.set(path, exports)
    const dependencies = id => {
      if (!id.startsWith('.')) return require(id)
      const base = resolve(dirname(path), id)
      const resolved = [base, base + '.ts', base + '.tsx'].find(candidate => existsSync(candidate))
      if (!resolved) throw new Error('Unknown import: ' + id)
      return load(resolved)
    }
    new Function('require', 'exports', ts.transpileModule(source, { compilerOptions: {
      jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
    } }).outputText)(dependencies, exports)
    return exports
  }
  return renderToStaticMarkup(React.createElement(load(resolve(src, 'components', component + '.tsx')).default, props))
}

await check('all job controls remain visible and disable for another viewer; the global banner exposes cancellation', () => {
  connect()
  const snapshot = { ...state(), projectJob: serverJob(), jobGeneration: 1 }
  const banner = render('ProjectJobStatus', snapshot)
  assert.match(banner, /Wall thickness check in progress/)
  assert.match(banner, /Started in another viewer/)
  assert.match(banner, /Cancel project job/)
  const own = state().beginHttpJob('wall')
  const ownFinished = render('ProjectJobStatus', { ...snapshot, pendingJob: null, projectJob: serverJob(own.requestId) })
  assert.doesNotMatch(ownFinished, /Started in another viewer/)
  own.finish()
  const cancelling = render('ProjectJobStatus', { ...snapshot, projectJob: serverJob('other-client', 'cancelling') })
  assert.match(cancelling, /Cancelling; waiting for calculation to stop/)
  assert.match(cancelling, /button[^>]*disabled/)
  const exports = render('ExportPanel', snapshot)
  for (const label of ['Download part STL', 'Download nominal OBJ', 'Download USD', 'Check undercuts', 'Download mold halves',
    'Multi-material slices', 'Check wall thickness', 'Download shrinkage-compensated part STL']) assert.ok(exports.includes(label), label)
  for (const button of exports.matchAll(/<button([^>]*)>/g)) assert.match(button[1], /disabled/)
  const swimmerProps = { view: 'setup', creating: false, onCreateSwimmer() {} }
  const swimmer = render('SwimmerPanel', snapshot, swimmerProps)
  assert.match(swimmer, /<fieldset[^>]*disabled/)
  assert.equal((swimmer.match(/<option value="(?:buoyancy|waterline|mass_properties|ballast_trim|level_trim|cavity_load)"/g) ?? []).length, 6)
  assert.match(render('RodPanel', snapshot), /<fieldset[^>]*disabled/)
  const sweep = render('SweepPanel', snapshot)
  for (const button of sweep.matchAll(/<button([^>]*)>/g)) assert.match(button[1], /disabled/)
  const toolbar = render('Toolbar', snapshot, { embedded: true, projects: [], onNewProject() {}, onSwitchProject() {} })
  assert.match(toolbar, /<button[^>]*disabled[^>]*>[^<]*▶ Solve/)
  assert.match(toolbar, /<button[^>]*disabled[^>]*>[^<]*Compare materials/)
  assert.match(render('GuidedModelPanel', snapshot, { creating: false, onCreateSwimmer() {}, onContinue() {}, onAdvanced() {} }), /A calculation is running/)
  const mutation = source => source.replace('const busy = computing || creating', 'const busy = creating')
  assert.throws(() => assert.match(render('SwimmerPanel', snapshot, swimmerProps, mutation), /<fieldset[^>]*disabled/),
    assert.AssertionError, 'removing shared busy state must break the component regression')
})

state().disconnect()
console.log(`Shared project jobs: ${checks} checks passed (including four detected mutations)`)
