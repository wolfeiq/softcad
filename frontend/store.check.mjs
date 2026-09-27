/** Exercise the real Zustand store and real Vite routes, without a browser or
 * simulation worker. Run with npm run check. */
import assert from 'node:assert/strict'
import { createServer as createHttpServer } from 'node:http'
import { once } from 'node:events'
import { createServer as createViteServer, loadConfigFromFile } from 'vite'
import { useDocStore } from './src/store.ts'

class MockSocket {
  static OPEN = 1
  static instances = []
  readyState = 1
  sent = []
  constructor(url) {
    this.url = url
    MockSocket.instances.push(this)
  }
  send(raw) { this.sent.push(JSON.parse(raw)) }
  close() { this.readyState = 3 }
  receive(message) { this.onmessage?.({ data: JSON.stringify(message) }) }
  last(type) { return this.sent.findLast((message) => message.type === type) }
}

globalThis.WebSocket = MockSocket
globalThis.window = { location: { protocol: 'http:', host: 'localhost:5173' } }

const state = () => useDocStore.getState()
const document = (revision = 0, request_id, value = 10) => ({
  type: 'document', revision, request_id, name: 'Fixture', root: 'body', order: ['body'],
  nodes: [{ id: 'body', type: 'Box', name: 'Body', params: { size: value }, inputs: [] }],
  notes: { body: ['fixture warning'] },
})
const mesh = (revision = 0, request_id) => ({
  type: 'mesh', revision, request_id, vertices: [0, 0, 0], faces: [], stiffness: [],
})
function connect(id = 'project-a') {
  state().connect(id)
  const ws = MockSocket.instances.at(-1)
  ws.onopen()
  ws.receive(document())
  ws.receive(mesh())
  return ws
}
function report(id, revision = 0) {
  return {
    type: 'analysis', request_id: id, revision, kind: 'buoyancy', quantities: [],
    series: [], overlays: [], envelope: { name: 'test', summary: '', low: 0, high: 1, basis: '', caveats: [] },
    certifiable: false, notes: ['test report'], retained: ['buoyancy'],
  }
}
function finishAnalysis(ws, revision = 0) {
  ws.receive(report(ws.last('run_analysis').request_id, revision))
}
function assertNoResults() {
  for (const key of ['solve', 'baselineSolve', 'animation', 'comparison', 'analysis', 'analysisProgress', 'animationProgress']) {
    assert.equal(state()[key], null, key + ' must be cleared')
  }
  for (const key of ['solving', 'animating', 'analysisRunning', 'playing']) {
    assert.equal(state()[key], false, key + ' must be idle')
  }
  assert.equal(state().frameIndex, 0)
}
let checks = 0
async function check(name, action) {
  await action()
  checks++
  console.log('ok    ' + name)
}

await check('project switch resets every result, playback, document and selection; old socket callbacks cannot touch the new project', () => {
  const old = connect()
  state().requestAnimation('ramp', 2)
  old.receive({ type: 'animation', request_id: old.last('animate').request_id, revision: 0,
    mode: 'ramp', faces: [], frames: [[0, 0, 0]], displacement: [[0]], labels: ['frame'], peakDisplacement: 1 })
  assert.ok(state().animation)
  state().runBuoyancy()
  finishAnalysis(old)
  state().requestComparison()
  old.receive({ type: 'material_comparison', request_id: old.last('compare_materials').request_id, revision: 0,
    faces: [], labels: [], materials: [], peakDisplacement: 1, certifiable: false, notes: [] })
  assert.ok(state().comparison)
  assert.ok(state().analysis)
  state().setFrame(7)
  state().connect('project-b')
  const current = MockSocket.instances.at(-1)
  assertNoResults()
  assert.deepEqual(state().nodes, {})
  assert.deepEqual(state().nodeNotes, {})
  assert.equal(state().selectedNodeId, null)
  assert.equal(state().mesh, null)
  current.onopen()
  current.receive(document())
  current.receive(mesh())
  const before = state()
  old.onclose()
  old.onerror()
  old.onopen()
  old.receive(document(9))
  old.receive(report('obsolete', 9))
  assert.equal(state(), before)
  assert.equal(state().projectId, 'project-b')
  assert.equal(state().status, 'connected')
})

for (const [name, edit] of [
  ['parameter edit', () => state().setParam('body', 'size', 20, true)],
  ['node addition', () => state().addNode('Box', {}, [])],
  ['root change', () => state().setRootNode('body')],
  ['undo', () => state().undo()],
  ['redo', () => state().redo()],
]) {
  await check(name + ' clears completed analysis/export links and rejects a late in-flight report', () => {
    const ws = connect()
    state().runBuoyancy()
    finishAnalysis(ws)
    assert.deepEqual(state().analysis.retained, ['buoyancy'])
    edit()
    assertNoResults()
    state().runBuoyancy()
    const oldId = ws.last('run_analysis').request_id
    edit()
    assertNoResults()
    assert.equal(ws.last('cancel').request_id, oldId)
    ws.receive({ type: 'analysis_progress', request_id: oldId, revision: 0, done: 1, total: 2 })
    ws.receive(report(oldId))
    assertNoResults()
  })
}

await check('a repeated analysis gets a new id, ignores old errors and cancellation, and clears busy on its own refusal', () => {
  const ws = connect()
  state().runStrainMargin()
  const first = ws.last('run_analysis').request_id
  state().cancelAnalysis()
  state().runStrainMargin()
  const second = ws.last('run_analysis').request_id
  assert.notEqual(first, second)
  ws.receive({ type: 'error', request_id: first, message: 'obsolete error' })
  ws.receive({ type: 'cancelled', request_id: first, revision: 0, kind: 'run_analysis', was_running: true })
  ws.receive(report(first))
  assert.equal(state().analysisRunning, true)
  assert.equal(state().errorMessage, null)
  ws.receive({ type: 'error', request_id: second, message: 'Solve this design first.' })
  assert.equal(state().analysisRunning, false)
  assert.equal(state().analysisProgress, null)
  assert.equal(state().errorMessage, 'Solve this design first.')
})

await check('an own edit acknowledgement keeps a calculation started after the edit alive', () => {
  const ws = connect()
  state().setParam('body', 'size', 20, true)
  const editId = ws.last('set_param').request_id
  state().runAnalysis('waterline', { water: 'fresh' })
  const analysisId = ws.last('run_analysis').request_id
  ws.receive(document(1, editId, 20))
  ws.receive(mesh(1, editId))
  assert.equal(state().analysisRunning, true)
  ws.receive(report(analysisId, 1))
  assert.equal(state().analysis.request_id, analysisId)
  assert.equal(state().analysisRunning, false)
})

await check('edits broadcast by another client invalidate current results and in-flight jobs', () => {
  const ws = connect()
  state().runBuoyancy()
  finishAnalysis(ws)
  ws.receive(document(1, 'another-client:1', 20))
  assertNoResults()
  state().runBuoyancy()
  const id = ws.last('run_analysis').request_id
  ws.receive(document(2, 'another-client:2', 30))
  ws.receive(mesh(2, 'another-client:2'))
  ws.receive(report(id, 1))
  assertNoResults()
  ws.receive(document(1, 'another-client:1', 20))
  assert.equal(state().nodes.body.params.size, 30)
})

await check('multiple slider edits do not roll back optimistic values when older acknowledgements arrive', () => {
  const ws = connect()
  state().setParam('body', 'size', 20, false)
  const first = ws.last('set_param').request_id
  state().setParam('body', 'size', 30, true)
  const second = ws.last('set_param').request_id
  ws.receive(document(1, first, 20))
  ws.receive(mesh(1, first))
  assert.equal(state().nodes.body.params.size, 30)
  ws.receive(document(2, second, 30))
  ws.receive(mesh(2, second))
  assert.equal(state().nodes.body.params.size, 30)
})

await check('late solve and animation results cannot repopulate edited state', () => {
  const ws = connect()
  state().requestSolve('preview')
  const solveId = ws.last('solve').request_id
  state().setParam('body', 'size', 20, true)
  ws.receive({ type: 'solve', request_id: solveId, revision: 0, vertices: [], faces: [],
    displacementNormalized: [], maxDisplacement: 1, converged: true, steps: 1, quality: 'preview' })
  assertNoResults()
  state().requestAnimation('ramp', 2)
  const animationId = ws.last('animate').request_id
  state().undo()
  ws.receive({ type: 'animation_started', request_id: animationId, revision: 0, mode: 'ramp', frames: 2 })
  ws.receive({ type: 'animation', request_id: animationId, revision: 0,
    mode: 'ramp', faces: [], frames: [], displacement: [], labels: [], peakDisplacement: 0 })
  assertNoResults()
})

await check('busy job refusal preserves the active job, and cancellation clears solve progress', () => {
  const ws = connect()
  state().requestSolve('preview')
  state().runAnalysis('mass_properties', {})
  assert.equal(ws.last('run_analysis'), undefined)
  assert.equal(state().analysisRunning, false)
  assert.equal(state().solving, true)
  ws.receive({ type: 'cancelled', request_id: ws.last('solve').request_id,
    revision: 1, kind: 'solve', was_running: true })
  assert.equal(state().solving, false)
})

await check('disconnect clears the entire project and disconnected requests never leave busy indicators', () => {
  const ws = connect()
  state().runBuoyancy()
  finishAnalysis(ws)
  state().requestComparison()
  state().disconnect()
  assertNoResults()
  assert.equal(state().projectId, null)
  assert.deepEqual(state().nodes, {})
  assert.equal(state().mesh, null)
  state().requestSolve('preview')
  state().requestAnimation('ramp', 2)
  state().requestComparison()
  state().runBuoyancy()
  assertNoResults()
  assert.match(state().errorMessage, /Connect/)
})

await check('unexpected socket closure clears calculations and preserves the server refusal', () => {
  const ws = connect()
  state().runBuoyancy()
  ws.receive({ type: 'error', request_id: ws.last('run_analysis').request_id, message: 'Project unavailable.' })
  ws.onclose()
  assertNoResults()
  assert.equal(state().projectId, null)
  assert.equal(state().errorMessage, 'Project unavailable.')
})

await check('an asynchronous feature pick from a previous project cannot edit a same-named node in the next one', async () => {
  connect()
  const originalFetch = globalThis.fetch
  let complete
  globalThis.fetch = () => new Promise((resolve) => { complete = resolve })
  try {
    state().pickFeatureInto('body', [0, 0, 0])
    const next = connect('project-b')
    complete({ ok: true, json: async () => ({ inside: true, node_id: 'old-feature' }) })
    await new Promise((resolve) => setTimeout(resolve, 0))
    assert.equal(next.last('set_param'), undefined)
  } finally {
    globalThis.fetch = originalFetch
  }
})

await check('a missed feature pick leaves the selector and report unchanged, while a hit edits the selector', async () => {
  const ws = connect()
  state().runBuoyancy()
  finishAnalysis(ws)
  const previousReport = state().analysis
  const previousParams = state().nodes.body.params
  const originalFetch = globalThis.fetch
  let inside = false
  globalThis.fetch = async () => ({ ok: true,
    json: async () => ({ inside, node_id: 'nearest-feature' }) })
  try {
    state().pickFeatureInto('body', [0, 0, 60])
    await new Promise((resolve) => setTimeout(resolve, 0))
    assert.equal(ws.last('set_param'), undefined)
    assert.equal(state().nodes.body.params, previousParams)
    assert.equal(state().analysis, previousReport)

    inside = true
    state().pickFeatureInto('body', [0, 0, 0])
    await new Promise((resolve) => setTimeout(resolve, 0))
    assert.equal(ws.last('set_param').key, 'selector_params')
    assert.deepEqual(ws.last('set_param').value, { node_id: 'nearest-feature' })
    assert.deepEqual(state().nodes.body.params.selector_params, { node_id: 'nearest-feature' })
    assert.equal(state().analysis, null)
  } finally {
    globalThis.fetch = originalFetch
    state().disconnect()
  }
})

await check('generic analysis forwards the kind and params, and legacy adapters preserve explicit zero', () => {
  const ws = connect()
  state().runAnalysis('cavity_load', { depth_m: 0, water: 'sea' })
  assert.equal(ws.last('run_analysis').kind, 'cavity_load')
  assert.deepEqual(ws.last('run_analysis').params, { depth_m: 0, water: 'sea' })
  state().cancelAnalysis()
  state().runStrainMargin(0)
  assert.deepEqual(ws.last('run_analysis').params, { elongation_at_break: 0 })
  state().disconnect()
})

await check('the actual Vite dev server proxies Describe and accuracy envelopes to JSON API routes', async () => {
  const backend = createHttpServer((req, res) => {
    res.setHeader('content-type', 'application/json')
    res.end(JSON.stringify({ route: req.url }))
  })
  backend.listen(0, '127.0.0.1')
  await once(backend, 'listening')
  let vite
  try {
    const target = 'http://127.0.0.1:' + backend.address().port
    const loaded = await loadConfigFromFile({ command: 'serve', mode: 'test' }, './vite.config.ts')
    assert.ok(loaded)
    const proxy = Object.fromEntries(Object.entries(loaded.config.server.proxy).map(([route, options]) =>
      [route, typeof options === 'string' ? target : { ...options, target }]))
    vite = await createViteServer({ ...loaded.config, configFile: false, logLevel: 'silent',
      server: { ...loaded.config.server, host: '127.0.0.1', port: 0, strictPort: false, proxy, hmr: false } })
    await vite.listen()
    const base = 'http://127.0.0.1:' + vite.httpServer.address().port
    for (const path of ['/describe/options', '/describe', '/describe/project', '/envelopes']) {
      const response = await fetch(base + path, { method: path === '/describe' || path === '/describe/project' ? 'POST' : 'GET' })
      assert.equal(response.status, 200, path)
      assert.match(response.headers.get('content-type'), /application\/json/, path)
      assert.deepEqual(await response.json(), { route: path })
    }
  } finally {
    await vite?.close()
    backend.closeAllConnections()
    await new Promise((resolve, reject) => backend.close((error) => error ? reject(error) : resolve()))
  }
})

console.log('\n' + checks + ' store and route checks passed')
