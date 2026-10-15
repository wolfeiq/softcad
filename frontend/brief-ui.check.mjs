/** Actual UI handlers with persistent hook state; no browser or numerical work. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { setImmediate as nextTick } from 'node:timers/promises'
import ts from 'typescript'
import { projectBusy } from './src/store.ts'
import * as swimmerAnalysis from './src/swimmerAnalysis.ts'

const require = createRequire(import.meta.url)
const options = {
  morphologies: [{ key: 'finger' }, { key: 'swimmer' }],
  environments: [{ key: 'air', modelled: true }, { key: 'water', modelled: false, note: 'Static checks only.' }],
  fabrication: [{ key: 'undecided' }], targets: [{ key: 'speed', unit: 'mm/s' }],
}
const brief = (patch = {}) => ({ schema_version: 1, morphology: 'swimmer', environment: 'water',
  fabrication: 'undecided', targets: {}, tether: false, tether_length_m: null, water: 'sea',
  depth_m: 2.5, current_m_s: null, mission_duration_s: null, notes: 'Saved note', ...patch })
const snapshot = (patch = {}) => ({ projectId: 'fixture', projectName: 'Fixture', revisionId: 'revision-A',
  documentEpoch: 1, status: 'connected', pendingEdits: 0, brief: brief(), projectJob: null,
  pendingJob: null, solving: false, animating: false, analysisRunning: false, analysisProgress: null,
  analysis: null, errorMessage: null, order: ['body'], rootId: 'body', nodes: {}, mesh: {},
  setBrief() {}, runAnalysis() {}, cancelAnalysis() {}, connect() {}, disconnect() {},
  undo() {}, redo() {}, fitView() {}, ...patch })

function sourceFor(component) {
  return readFileSync(new URL(component === 'App' ? './src/App.tsx' : `./src/components/${component}.tsx`, import.meta.url), 'utf8')
}

function replaceSource(component, from, to) {
  const original = sourceFor(component)
  const changed = original.replace(from, to)
  // Check applicability before assert.rejects: a stale mutation pattern must
  // fail the check, not count as detecting the intended behavioral defect.
  assert.notEqual(changed, original, 'mutation must alter the actual component')
  return () => changed
}

function harness(component, state = snapshot(), api = {}, props = {}, mutation) {
  const slots = []
  let index = 0
  let effects = []
  let tree
  const host = { state, latest: null, tree: () => tree }
  const same = (a, b) => a && b && a.length === b.length && a.every((value, i) => Object.is(value, b[i]))
  const react = {
    useState(initial) {
      const at = index++
      if (!(at in slots)) slots[at] = { value: typeof initial === 'function' ? initial() : initial }
      return [slots[at].value, value => { slots[at].value = typeof value === 'function' ? value(slots[at].value) : value }]
    },
    useRef(initial) {
      const at = index++
      if (!(at in slots)) slots[at] = { current: initial }
      return slots[at]
    },
    useEffect(effect, dependencies) {
      const at = index++
      if (!slots[at] || !same(slots[at].dependencies, dependencies)) {
        const previous = slots[at]
        slots[at] = { dependencies }
        effects.push(() => { previous?.cleanup?.(); slots[at].cleanup = effect() })
      }
    },
  }
  const useDocStore = Object.assign(selector => selector(host.state), { getState: () => host.latest ?? host.state })
  const dependencies = id => id === 'react' ? react
    : ['../store', './store'].includes(id) ? { projectBusy, useDocStore }
      : ['../api', './api'].includes(id) ? { describeOptions: async () => options, ...api }
        : ['../swimmerAnalysis', './swimmerAnalysis'].includes(id) ? swimmerAnalysis
          : id.endsWith('.css') ? {}
            // App integration is inspected at its own tree; its children have
            // their independent real-handler checks below, not a WebGL runtime.
            : id.startsWith('./components/') ? { default: () => null }
              : require(id)
  let source = sourceFor(component)
  if (mutation) {
    const changed = mutation(source)
    assert.notEqual(changed, source, 'mutation must alter the actual component')
    source = changed
  }
  const exports = {}
  new Function('require', 'exports', ts.transpileModule(source, { compilerOptions: {
    jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022,
  } }).outputText)(dependencies, exports)
  host.render = () => {
    index = 0
    effects = []
    tree = exports.default(props)
    for (const effect of effects) effect()
    return tree
  }
  host.settle = async () => {
    // All mocked network operations settle immediately; bound rerenders so a
    // broken effect cannot make the check hang indefinitely.
    for (let i = 0; i < 3; i++) { await nextTick(); host.render() }
    return tree
  }
  host.close = () => { for (const slot of slots) slot?.cleanup?.() }
  host.render()
  return host
}

function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements)
  if (!tree || typeof tree !== 'object' || !tree.props) return []
  return [tree, ...elements(tree.props.children)]
}
function text(tree) {
  if (Array.isArray(tree)) return tree.map(text).join('')
  if (typeof tree === 'string' || typeof tree === 'number') return String(tree)
  return tree?.props ? text(tree.props.children) : ''
}
function find(tree, type, predicate = () => true) {
  const found = elements(tree).find(element => element.type === type && predicate(element))
  assert.ok(found, `missing ${type}`)
  return found
}
const button = (host, label) => find(host.tree(), 'button', element => text(element) === label)
function control(host, label, type) {
  const row = find(host.tree(), 'label', element => {
    const children = Array.isArray(element.props.children) ? element.props.children : [element.props.children]
    return children.some(child => child?.type === 'span' && text(child) === label)
  })
  return find(row, type)
}
function change(host, label, type, value) {
  control(host, label, type).props.onChange({ target: { value } })
  host.render()
}

let checks = 0
async function check(name, run) { await run(); checks++; console.log('ok    ' + name) }

await check('dirty brief survives a remote revision but cannot overwrite it; reload uses the new saved brief', async () => {
  const writes = []
  const host = harness('DesignBriefPanel', snapshot({ setBrief: value => writes.push(value) }))
  try {
    await host.settle()
    change(host, 'Design notes', 'textarea', 'My unsaved text')
    assert.equal(button(host, 'Apply brief to this design').props.disabled, false)
    host.state = { ...host.state, revisionId: 'revision-B', documentEpoch: 2, brief: brief({ notes: 'Other viewer saved this' }) }
    host.render()
    assert.equal(control(host, 'Design notes', 'textarea').props.value, 'My unsaved text')
    assert.match(text(host.tree()), /design changed while you were editing/)
    const save = button(host, 'Apply brief to this design')
    assert.equal(save.props.disabled, true)
    save.props.onClick()
    assert.deepEqual(writes, [])
    button(host, 'Reload saved brief').props.onClick()
    host.render()
    assert.equal(control(host, 'Design notes', 'textarea').props.value, 'Other viewer saved this')
    assert.equal(button(host, 'Apply brief to this design').props.disabled, true)
  } finally { host.close() }
})

async function staleClick(mutation) {
  const writes = []
  const host = harness('DesignBriefPanel', snapshot({ setBrief: value => writes.push(value) }), {}, {}, mutation)
  try {
    await host.settle()
    change(host, 'Design notes', 'textarea', 'Pending save')
    const renderedSave = button(host, 'Apply brief to this design')
    assert.equal(renderedSave.props.disabled, false)
    // The store changes before React rerenders: the captured handler must
    // consult getState, not just its now-stale render-time booleans.
    host.latest = { ...host.state, revisionId: 'revision-B', documentEpoch: 2 }
    renderedSave.props.onClick()
    assert.equal(writes.length, 0, 'stale rendered Save overwrote a newer design revision')
  } finally { host.close() }
}
await check('brief save rereads current identity when the design changes between render and click', () => staleClick())

async function acknowledgedDraft(mutation) {
  const writes = []
  const host = harness('DesignBriefPanel', snapshot({ setBrief: value => writes.push(value) }), {}, {}, mutation)
  try {
    await host.settle()
    change(host, 'Design notes', 'textarea', 'Accepted note')
    button(host, 'Apply brief to this design').props.onClick()
    assert.equal(writes.length, 1)
    assert.equal(writes[0].tether, false, 'an explicitly untethered brief must not become unknown/true')
    host.state = { ...host.state, brief: writes[0], revisionId: 'revision-B', documentEpoch: 2 }
    await host.settle()
    host.state = { ...host.state, brief: brief({ notes: 'Later remote note' }), revisionId: 'revision-C', documentEpoch: 3 }
    host.render()
    assert.equal(control(host, 'Design notes', 'textarea').props.value, 'Later remote note', 'acknowledged draft resurfaced after a later remote save')
    assert.doesNotMatch(text(host.tree()), /Unsaved edits|design changed while you were editing/)
  } finally { host.close() }
}
await check('acknowledging a saved brief removes the old draft before later remote changes', () => acknowledgedDraft())

await check('Describe sends explicit false tether and zero targets to both assessment and creation', async () => {
  const assessed = [], created = [], opened = []
  const host = harness('DescribePanel', snapshot(), {
    describe: async body => { assessed.push(body); return { answerable: 0, stated: 1, targets: [], seed: 'swimmer', startingPoint: 'Fixture', fabricationNote: 'Fixture' } },
    createFromIntent: async body => { created.push(body); return { id: 'new-project', name: 'Fixture' } },
  }, { onCreated: id => opened.push(id) })
  try {
    await host.settle()
    change(host, 'tether', 'select', 'false')
    change(host, 'speed (mm/s)', 'input', '0')
    await button(host, 'What can this tool tell me?').props.onClick()
    host.render()
    assert.equal(assessed[0].tether, false)
    assert.deepEqual(assessed[0].targets, { speed: 0 })
    await button(host, 'Start from swimmer').props.onClick()
    assert.equal(created[0].tether, false)
    assert.deepEqual(created[0].targets, { speed: 0 })
    assert.deepEqual(opened, ['new-project'])
  } finally { host.close() }
})

async function swimmerDefaults(mutation) {
  const runs = []
  const host = harness('SwimmerPanel', snapshot({ runAnalysis: (kind, params) => runs.push({ kind, params }) }), {},
    { view: 'setup', creating: false, onCreateSwimmer() {} }, mutation)
  try {
    change(host, 'What do you want to find out?', 'select', 'cavity_load')
    assert.equal(control(host, 'Water', 'select').props.value, 'sea')
    assert.equal(control(host, 'Depth below the surface (m)', 'input').props.value, '2.5')
    button(host, 'Check pressure at depth').props.onClick()
    assert.deepEqual(runs.at(-1), { kind: 'cavity_load', params: { resolutions: [64, 96], water: 'sea', depth_m: 2.5 } })
    change(host, 'Water', 'select', 'fresh')
    change(host, 'Depth below the surface (m)', 'input', '7.25')
    host.state = { ...host.state, brief: brief({ water: 'sea', depth_m: 11 }) }
    host.render()
    button(host, 'Check pressure at depth').props.onClick()
    assert.equal(runs.at(-1).params.water, 'fresh')
    assert.equal(runs.at(-1).params.depth_m, 7.25)
    assert.match(text(host.tree()), /Per-run overrides are active/)
    assert.equal(host.state.brief.depth_m, 11, 'per-run inputs must not overwrite the saved requirement')
    button(host, 'Reset water and depth to brief').props.onClick()
    host.render()
    button(host, 'Check pressure at depth').props.onClick()
    assert.equal(runs.at(-1).params.water, 'sea')
    assert.equal(runs.at(-1).params.depth_m, 11)
    assert.equal(button(host, 'Reset water and depth to brief').props.disabled, true)
    host.state = { ...host.state, brief: brief({ water: null, depth_m: null }) }
    host.render()
    assert.equal(control(host, 'Depth below the surface (m)', 'input').props.value, '')
    const before = runs.length
    button(host, 'Check pressure at depth').props.onClick()
    assert.equal(runs.length, before, 'unknown depth must not silently become zero')
  } finally { host.close() }
}
await check('swimmer runs use saved water/depth, preserve explicit overrides, and reset to current saved conditions', () => swimmerDefaults())

await check('App exposes unavailable project recovery without trying to open or replace its source', async () => {
  const previous = globalThis.localStorage
  const remembered = new Map([['softcad.lastProject', 'broken']])
  globalThis.localStorage = { getItem: key => remembered.get(key) ?? null, setItem: (key, value) => remembered.set(key, value) }
  const connected = [], creates = []
  let host
  try {
    host = harness('App', snapshot({ projectId: null, status: 'disconnected', connect: id => connected.push(id) }), {
      listProjects: async () => [{ id: 'broken', name: 'Preserved source', load_error: 'Unsupported schema 99', recovery_url: '/projects/broken/source' },
        { id: 'good', name: 'Usable project' }],
      createProject: async (...args) => { creates.push(args); throw new Error('must not replace unavailable project') },
    })
    await host.settle()
    const recovery = find(host.tree(), 'a', element => text(element) === 'Download original project source')
    assert.equal(recovery.props.href, '/projects/broken/source')
    assert.equal(recovery.props.download, true)
    assert.match(text(host.tree()), /Unsupported schema 99|saved source has been preserved/)
    assert.deepEqual(connected, [])
    assert.deepEqual(creates, [])
    find(host.tree(), 'select', element => element.props['aria-label'] === 'Project').props.onChange({ target: { value: 'good' } })
    assert.deepEqual(connected, ['good'])
  } finally { host?.close(); globalThis.localStorage = previous }
})

await check('removing the latest-state save guard breaks the click-race regression', async () => {
  const mutation = replaceSource('DesignBriefPanel',
    /if \(!editing \|\| unavailable \|\| changedElsewhere \|\| latest\.projectId[\s\S]*?projectBusy\(latest\)\)/,
    'if (!editing || unavailable || changedElsewhere)')
  await assert.rejects(staleClick(mutation), assert.AssertionError)
})
await check('removing saved water defaults breaks actual swimmer request routing', async () => {
  const mutation = replaceSource('SwimmerPanel',
    "water: overrides.water ?? brief?.water ?? 'fresh'", "water: overrides.water ?? 'fresh'")
  await assert.rejects(swimmerDefaults(mutation), assert.AssertionError)
})
await check('retaining an acknowledged draft breaks the later-remote-edit regression', async () => {
  const mutation = replaceSource('DesignBriefPanel',
    "if (saved) { setDraft(null); setNotice('Brief saved.') }", "if (saved) { setNotice('Brief saved.') }")
  await assert.rejects(acknowledgedDraft(mutation), assert.AssertionError)
})

async function blankProjectFlow({ failCreate = false, failRefresh = false, mutation } = {}) {
  const created = [], connected = []
  let finish, reject
  let listCalls = 0
  const host = harness('App', snapshot({ connect: id => connected.push(id) }), {
    listProjects: async () => {
      if (++listCalls > 1 && failRefresh) throw new Error('list unavailable')
      return [{ id: 'fixture', name: 'Existing project' }]
    },
    createProject: (name, seed) => {
      created.push({ name, seed })
      return new Promise((resolve, fail) => { finish = resolve; reject = fail })
    },
  }, {}, mutation)
  try {
    await host.settle()
    button(host, 'New blank design').props.onClick()
    host.render()
    const name = () => find(host.tree(), 'input', e => e.props.id === 'new-project-name')
    name().props.onChange({ target: { value: '  Named blank  ' } })
    host.render()
    const submit = () => find(host.tree(), 'form', e => e.props['aria-label'] === 'Create a blank design').props.onSubmit({ preventDefault() {} })
    submit(); submit() // Both calls precede React's next render.
    assert.equal(created.length, 1, 'a double submit created two projects')
    assert.deepEqual(created[0], { name: 'Named blank', seed: undefined })
    host.render()
    assert.equal(name().props.disabled, true)
    assert.equal(button(host, 'Cancel').props.disabled, true)
    if (failCreate) {
      reject(new Error('creation unavailable'))
      await host.settle()
      assert.match(text(host.tree()), /creation unavailable/)
      assert.equal(name().props.value, '  Named blank  ')
      assert.equal(connected.includes('created'), false)
      submit()
      assert.equal(created.length, 2, 'failed creation must be retryable')
    }
    finish({ id: 'created', name: 'Named blank' })
    await host.settle()
    assert.equal(elements(host.tree()).some(e => e.type === 'form' && e.props['aria-label'] === 'Create a blank design'), false)
    assert.equal(connected.at(-1), 'created')
    assert.ok(elements(host.tree()).some(e => e.type === 'option' && e.props.value === 'created'), 'created project disappeared from switcher')
    if (failRefresh) {
      assert.match(text(host.tree()), /Created Named blank.*project list could not refresh/)
      assert.doesNotMatch(text(host.tree()), /Could not load or create/)
      assert.equal(created.length, failCreate ? 2 : 1)
    }
  } finally { host.close() }
}
await check('blank creation submits a trimmed name once and retains the created project after refresh', () => blankProjectFlow())
await check('blank creation failure retains the name and supports retry', () => blankProjectFlow({ failCreate: true }))
await check('a failed list refresh cannot hide a successfully created project', () => blankProjectFlow({ failRefresh: true }))
await check('blank form cancellation and Escape create nothing; swimmer creation remains available', async () => {
  const creates = []
  const host = harness('App', snapshot(), {
    listProjects: async () => [{ id: 'fixture', name: 'swimmer hull' }],
    createProject: async (name, seed) => { creates.push({ name, seed }); return { id: 'created', name } },
  })
  try {
    await host.settle()
    button(host, 'New blank design').props.onClick(); host.render()
    button(host, 'Cancel').props.onClick(); host.render()
    assert.equal(elements(host.tree()).some(e => e.type === 'form'), false)
    button(host, 'New blank design').props.onClick(); host.render()
    find(host.tree(), 'form').props.onKeyDown({ key: 'Escape', preventDefault() {} }); host.render()
    assert.equal(elements(host.tree()).some(e => e.type === 'form'), false)
    assert.deepEqual(creates, [])
    await button(host, '+ New swimmer').props.onClick()
    assert.deepEqual(creates, [{ name: 'swimmer hull 2', seed: 'swimmer' }])
  } finally { host.close() }
})
await check('blank names keep the existing untitled fallback', async () => {
  const creates = []
  const host = harness('App', snapshot(), {
    listProjects: async () => [{ id: 'fixture', name: 'Existing' }],
    createProject: async (name, seed) => { creates.push({ name, seed }); return { id: 'created', name } },
  })
  try {
    await host.settle()
    button(host, 'New blank design').props.onClick(); host.render()
    find(host.tree(), 'input', e => e.props.id === 'new-project-name').props.onChange({ target: { value: '  ' } }); host.render()
    find(host.tree(), 'form').props.onSubmit({ preventDefault() {} })
    await host.settle()
    assert.deepEqual(creates, [{ name: 'untitled', seed: undefined }])
  } finally { host.close() }
})
await check('removing synchronous create admission breaks double-submit protection', async () => {
  const mutation = replaceSource('App', /if \(creationInFlight.current\) return\r?\n    creationInFlight.current = true/, 'if (creating) return\n    creationInFlight.current = true')
  await assert.rejects(blankProjectFlow({ mutation }), assert.AssertionError)
})
await check('discarding the local created summary breaks refresh-failure recovery', async () => {
  const mutation = replaceSource('App', 'setProjects((current) => [...current.filter((item) => item.id !== project.id), project])', 'setProjects((current) => current)')
  await assert.rejects(blankProjectFlow({ failRefresh: true, mutation }), assert.AssertionError)
})

console.log(`Design brief UI: ${checks} checks passed (including five detected mutations)`)
